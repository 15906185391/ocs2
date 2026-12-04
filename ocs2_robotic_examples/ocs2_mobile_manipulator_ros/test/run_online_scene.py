#!/usr/bin/python3
"""Headless ROS trial. Run in a private ROS_DOMAIN_ID with the workspace sourced."""
import argparse
from contextlib import contextmanager
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from ocs2_msgs.msg import (
    LocalEsdf,
    MpcFlattenedController,
    MpcInput,
    MpcObservation,
    MpcState,
    MpcTargetTrajectories,
)
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from demo_environment_cloud import surface

GOAL = [1.31259841, -0.46929609, 0.61459614, 0.89343999, 0.44778619, -0.03163935, 0.01585743]
POST = [0.85, 0.24, 0.35]
OFFSET = np.array([0.4, -0.3, 0.2])


@contextmanager
def plant(output, demo=False):
    task = (
        Path(get_package_share_directory("ocs2_mobile_manipulator"))
        / "config/mabi_mobile/task_environment.info"
    )
    with output.open("w") as log:
        process = subprocess.Popen(
            [
                "ros2",
                "launch",
                "ocs2_mobile_manipulator_ros",
                "manipulator_mabi_mobile.launch.py",
                "rviz:=false",
                "onlineEnvironment:=true",
                "taskFile:=" + str(task),
                "demoCloud:=" + str(demo).lower(),
            ],
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            yield process
        finally:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=20)


def run(blind, output):
    output.mkdir(parents=True, exist_ok=True)
    tag = "blind" if blind else "online"
    rclpy.init()
    node = rclpy.create_node("verify_online_mabi")
    applied = set()
    moving_maps = set()
    static_maps = set()
    empty_maps = set()
    obs = []
    policies = []
    ground_truth = []
    goal_time = None

    def map_received(m):
        stamp = (m.header.stamp.sec, m.header.stamp.nanosec)
        grid = np.frombuffer(m.distances, np.float32).reshape(m.size)
        idx = np.rint(
            (np.array(POST) + [0.11, 0, 0] - [m.origin.x, m.origin.y, m.origin.z]) / m.resolution
        ).astype(int)
        if grid[tuple(idx)] < 0.06:
            static_maps.add(stamp)
        if grid.min() > 1.0:
            empty_maps.add(stamp)
        if m.moving_obstacles:
            moving_maps.add(stamp)

    node.create_subscription(LocalEsdf, "/mobile_manipulator/esdf", map_received, 1)
    node.create_subscription(
        Header, "/mobile_manipulator/esdf_applied", lambda m: applied.add((m.stamp.sec, m.stamp.nanosec)), 10
    )
    node.create_subscription(
        MpcObservation,
        "/mobile_manipulator_mpc_observation",
        lambda m: obs.append([m.time, *m.state.value]),
        10,
    )
    node.create_subscription(
        MpcFlattenedController,
        "/mobile_manipulator_mpc_policy",
        lambda m: policies.append(m.plan_target_trajectories.state_trajectory[0].value[0]),
        1,
    )
    command = node.create_publisher(MpcTargetTrajectories, "/mobile_manipulator_mpc_target", 1)
    sensor = node.create_publisher(PointCloud2, "/environment/points", qos_profile_sensor_data)
    broadcaster = StaticTransformBroadcaster(node)
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = "world", "scene_sensor"
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = OFFSET
    tf.transform.rotation.w = 1.0
    tf.header.stamp = node.get_clock().now().to_msg()
    broadcaster.sendTransform(tf)
    fields = [
        PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")
    ]
    post = surface(POST, [0.22, 0.22, 0.70])
    block = surface([0, 0, 0], [0.18, 0.18, 0.18])
    try:
        with plant(output / (tag + ".log")) as process:
            deadline = time.monotonic() + 140
            next_cloud = 0
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("launch exited")
                rclpy.spin_once(node, timeout_sec=0.015)
                if goal_time is None and policies and obs and command.get_subscription_count():
                    goal_time = obs[-1][0]
                    command.publish(
                        MpcTargetTrajectories(
                            time_trajectory=[goal_time],
                            state_trajectory=[MpcState(value=GOAL)],
                            input_trajectory=[MpcInput(value=[0.0] * 8)],
                        )
                    )
                t = obs[-1][0] - goal_time if goal_time is not None else -1.0
                if time.monotonic() >= next_cloud:
                    next_cloud = time.monotonic() + 0.14
                    center = [0.4, -0.88 + 0.35 * np.sin(0.8 * t), 0.62]
                    objects = []
                    if 0.3 <= t < 15.0:
                        objects.append(post)
                    if 0.3 <= t < 10.0:
                        objects.append(block + center)
                    xyz = (
                        (np.vstack(objects) - OFFSET).astype("<f4")
                        if objects and not blind
                        else np.empty((0, 3), "<f4")
                    )
                    sensor.publish(
                        PointCloud2(
                            header=Header(stamp=node.get_clock().now().to_msg(), frame_id="scene_sensor"),
                            width=len(xyz),
                            height=1,
                            point_step=12,
                            row_step=12 * len(xyz),
                            fields=fields,
                            data=xyz.tobytes(),
                            is_dense=True,
                        )
                    )
                    ground_truth.append([t, *center])
                if t >= 18:
                    break
            else:
                raise RuntimeError("timed out waiting for observed trajectory")
        assert any(abs(v - GOAL[0]) < 1e-4 for v in policies), "new target not in policy"
        assert len(applied & empty_maps) > 1, "empty snapshot was never used"
        if not blind:
            assert len(applied & static_maps) > 5 and len(applied & moving_maps) > 3
            assert max(applied & empty_maps) > max(applied & static_maps), "obstacle removal not applied"
        np.savetxt(output / (tag + ".txt"), [[o[0] - goal_time, *o[1:]] for o in obs if o[0] >= goal_time])
        np.savetxt(output / (tag + "-truth.txt"), ground_truth)
        print(
            tag,
            "observations",
            len(obs),
            "applied maps",
            len(applied),
            "applied with motion",
            len(applied & moving_maps),
            "applied with post",
            len(applied & static_maps),
            "applied empty",
            len(applied & empty_maps),
            flush=True,
        )
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.blind, args.output)
