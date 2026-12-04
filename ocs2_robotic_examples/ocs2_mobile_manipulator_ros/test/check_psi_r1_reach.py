"""Exercise the right-palm RViz menu on a freshly launched PSI R1 kitchen simulation."""

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from ocs2_msgs.msg import MpcFlattenedController, MpcObservation, MpcTargetTrajectories
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import InteractiveMarkerFeedback as Feedback
from visualization_msgs.srv import GetInteractiveMarkers


def check(output):
    rclpy.init()
    n = rclpy.create_node("check_psi_r1_kitchen")
    buf = Buffer()
    listener = TransformListener(buf, n)
    ns = "/mobile_manipulator/goal_marker"
    cart = n.create_client(
        GetInteractiveMarkers, "/mobile_manipulator/kitchen_obstacle/get_interactive_markers"
    )
    goal = n.create_client(GetInteractiveMarkers, ns + "/get_interactive_markers")
    feedback = n.create_publisher(Feedback, ns + "/feedback", 5)
    observations, commands, descriptions = [], [], []
    reference = []

    def policy_received(message):
        reference[:] = message.plan_target_trajectories.state_trajectory[0].value

    n.create_subscription(MpcFlattenedController, "/mobile_manipulator_mpc_policy", policy_received, 1)
    n.create_subscription(
        String,
        "/mobile_manipulator/robot_description",
        lambda m: descriptions.append(m.data),
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    n.create_subscription(MpcObservation, "/mobile_manipulator_mpc_observation", observations.append, 10)
    n.create_subscription(MpcTargetTrajectories, "/mobile_manipulator_mpc_target", commands.append, 5)

    def wait(condition, seconds=40):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(n, timeout_sec=0.03)
            if condition():
                return
        raise RuntimeError("Timed out waiting for " + str(condition))

    def marker(client):
        future = client.call_async(GetInteractiveMarkers.Request())
        wait(future.done)
        (result,) = future.result().markers
        return result

    def coords(p):
        return np.array([p.x, p.y, p.z])

    def quat(q):
        return np.array([q.x, q.y, q.z, q.w])

    def palm():
        return buf.lookup_transform("world", "hand2_link_base", Time()).transform

    try:
        wait(
            lambda: descriptions
            and observations
            and reference
            and goal.service_is_ready()
            and cart.service_is_ready()
            and feedback.get_subscription_count()
        )
        model = ET.fromstring(descriptions[-1])
        assert model.attrib["name"] == "psi_r1"
        joints = [j.get("name") for j in model.findall("joint") if j.get("type") != "fixed"]
        assert joints == [f"right_arm_joint{i}" for i in range(1, 8)]
        assert len(observations[-1].input.value) == len(observations[-1].state.value) == 10
        links = [link.get("name") for link in model.findall("link")]
        wait(lambda: all(buf.can_transform("world", link, Time()) for link in links))
        hand = marker(goal)
        cart_pos = coords(marker(cart).pose.position)
        start = palm()
        start_delta = np.linalg.norm(coords(hand.pose.position) - reference[:3])
        assert start_delta < 0.01, ("start a fresh simulation for this test", start_delta)
        desired = Pose()
        desired.orientation = start.rotation
        xyz = coords(start.translation) + [0.19, -0.40, 0.04]
        desired.position.x, desired.position.y, desired.position.z = map(float, xyz)
        msg = Feedback(
            header=Header(frame_id="world"),
            marker_name=hand.name,
            client_id="r1_kitchen_test",
            pose=desired,
            event_type=Feedback.POSE_UPDATE,
        )
        feedback.publish(msg)

        def goal_updated():
            return np.linalg.norm(coords(marker(goal).pose.position) - xyz) < 1e-5

        wait(goal_updated)
        msg.event_type = Feedback.MENU_SELECT
        msg.menu_entry_id = next(e.id for e in hand.menu_entries if e.title == "Send target pose")
        time0 = observations[-1].time
        feedback.publish(msg)
        wait(lambda: commands and np.allclose(commands[-1].state_trajectory[0].value[:3], xyz))
        wait(lambda: observations[-1].time >= time0 + 15, 100)
        last = palm()
        rows = np.array(
            [[o.time - time0, *o.state.value, *o.input.value] for o in observations if o.time >= time0]
        )
        err = np.linalg.norm(coords(last.translation) - xyz)
        angle = (
            Rotation.from_quat(quat(last.rotation)).inv() * Rotation.from_quat(quat(desired.orientation))
        ).magnitude()
        print(
            f"TF {len(links)}/{len(links)}, right-palm marker/initial reference difference {start_delta:.4f} m, "
            f"{len(rows)} observations, final error {err:.4f} m / {angle:.4f} rad, "
            f"base XY displacement {rows[-1, 1:3]-rows[0, 1:3]}, peak lateral input {max(abs(rows[:,12])):.3f} m/s"
        )
        if output:
            output.mkdir(parents=True, exist_ok=True)
            np.savez(
                output / "r1_reach.npz",
                observations=rows,
                goal_xyz=xyz,
                goal_xyzw=quat(desired.orientation),
                cart_xy=cart_pos[:2],
            )
        assert err < 0.025 and angle < 0.05
        assert np.linalg.norm(rows[-1, 1:3] - rows[0, 1:3]) > 0.10 and max(abs(rows[:, 12])) > 0.02
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    check(parser.parse_args().output)
