#!/usr/bin/python3
"""Verify an installed, running kitchen demo in an isolated simulation ROS domain."""
import argparse
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from ocs2_msgs.msg import LocalEsdf, MpcFlattenedController
from std_msgs.msg import Header
from visualization_msgs.msg import InteractiveMarkerFeedback as Feedback
from visualization_msgs.srv import GetInteractiveMarkers


def main(observe):
    rclpy.init()
    node = rclpy.create_node("check_kitchen_drag")
    ns = "/mobile_manipulator/kitchen_obstacle"
    client = node.create_client(GetInteractiveMarkers, ns + "/get_interactive_markers")
    publish = node.create_publisher(Feedback, ns + "/feedback", 5)
    maps, applied, feedback = {}, set(), []
    policy_times = []

    def stamp(t):
        return (t.sec, t.nanosec)

    def distances(m, xy):
        data = np.frombuffer(m.distances, np.float32).reshape(m.size)
        pts = [
            (*xy, 0.42),
            (-1.49, -0.72, 1.4),
            (0.37, -1.25, 0.47),
            (0.36, -1.53, 1.54),
            (-0.755, -1.46, 0.77),
            (0, 0, 0.42),
        ]
        origin = [m.origin.x, m.origin.y, m.origin.z]
        indices = np.rint((np.array(pts) - origin) / m.resolution).astype(int)
        return data[tuple(indices.T)]

    def spin_until(check, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.04)
            if check():
                return
        raise RuntimeError("Timed out waiting for " + str(check))

    def pose():
        future = client.call_async(GetInteractiveMarkers.Request())
        spin_until(future.done)
        (marker,) = future.result().markers
        assert marker.name == "kitchen_cart" and len(marker.controls) == 3
        p = marker.pose.position
        assert abs(p.z - 0.68) < 1.0e-6
        return np.array([p.x, p.y])

    def move(xy, event):
        msg = Feedback(
            header=Header(frame_id="world", stamp=node.get_clock().now().to_msg()),
            client_id="kitchen_regression",
            marker_name="kitchen_cart",
            control_name="slide_on_floor",
            event_type=event,
            pose=Pose(),
        )
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = *map(float, xy), 0.68
        msg.pose.orientation.w = 1.0
        publish.publish(msg)

    try:
        spin_until(client.service_is_ready)
        start = pose()
        target = None if observe else start + [0, 0.8 if start[1] < 0.2 else -0.8]

        def received(m):
            maps[stamp(m.header.stamp)] = (
                distances(m, start),
                bool(m.moving_obstacles),
                None if target is None else distances(m, target)[0],
            )

        node.create_subscription(LocalEsdf, "/mobile_manipulator/esdf", received, 2)
        node.create_subscription(
            Header, "/mobile_manipulator/esdf_applied", lambda h: applied.add(stamp(h.stamp)), 10
        )
        node.create_subscription(
            MpcFlattenedController,
            "/mobile_manipulator_mpc_policy",
            lambda m: policy_times.append(m.init_observation.time),
            1,
        )
        node.create_subscription(Feedback, ns + "/feedback", lambda m: feedback.append(m.event_type), 10)
        spin_until(lambda: maps.keys() & applied and policy_times and publish.get_subscription_count())
        first = maps[max(maps.keys() & applied)][0]
        assert first[0] < 0 and max(first[1:5]) < 0 and first[-1] > 0.1, first
        print("Ready to drag. Start xy:", start, flush=True)
        if observe:
            spin_until(lambda: Feedback.MOUSE_UP in feedback, 90)
            target = pose()
        else:
            for xy in np.linspace(start, target, 18):
                move(xy, Feedback.POSE_UPDATE)
                end = time.monotonic() + 0.16
                spin_until(lambda: time.monotonic() >= end)
            move(target, Feedback.MOUSE_UP)
        assert np.linalg.norm(target - start) > 0.50
        assert np.linalg.norm(pose() - target) < 0.01

        def goal_applied():
            for key in maps.keys() & applied:
                values, moving, new = maps[key]
                if new is not None and new < 0 and values[0] > 0.1 and not moving:
                    return True
            return False

        spin_until(goal_applied)
        used = sorted(maps.keys() & applied)
        assert any(maps[k][1] for k in used), "MPC missed every moving-cart update"
        assert all(np.array_equal(first[1:5], maps[k][0][1:5]) for k in used), "static kitchen changed"
        last, _, new = maps[used[-1]]
        assert last[0] > 0.1 and new < 0 and policy_times[-1] > policy_times[0]
        print(
            "End xy:", target, "Applied maps:", len(used), "with moving cart:", sum(maps[k][1] for k in used)
        )
        print("Old/new cart center ESDF (m):", last[0], new, "fridge/oven/hood/sink (m):", last[1:5])
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observe-drag", action="store_true", help="Wait for an actual RViz drag of >0.5 m")
    main(parser.parse_args().observe_drag)
