"""Send a dual-palm step in an isolated R1 dummy kitchen and record observations for ZMP replay."""
import argparse
import time
from pathlib import Path

import numpy as np
import rclpy
from ocs2_msgs.msg import MpcFlattenedController, MpcObservation, MpcTargetTrajectories
from sensor_msgs.msg import JointState


def record(output):
    rclpy.init()
    node = rclpy.create_node("record_r1_zmp_step")
    reference, joints, rows = [], [], []

    def policy(msg):
        reference[:] = [msg.plan_target_trajectories]

    def joint_state(msg):
        joints[:] = msg.name

    def observation(msg):
        rows.append([msg.time, *msg.state.value, *msg.input.value])

    node.create_subscription(MpcFlattenedController, "/mobile_manipulator_mpc_policy", policy, 1)
    node.create_subscription(JointState, "/joint_states", joint_state, 1)
    node.create_subscription(MpcObservation, "/mobile_manipulator/applied_observation", observation, 10)
    pub = node.create_publisher(MpcTargetTrajectories, "/mobile_manipulator_mpc_target", 1)

    def wait(condition):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if condition():
                return
        raise TimeoutError("Waiting for the R1 dummy MPC or the commanded target")

    try:
        wait(lambda: reference and len(joints) == 18 and rows and rows[-1][0] >= 3 and pub.get_subscription_count())
        target = reference[0]
        goals = np.array(target.state_trajectory[-1].value).reshape(2, 7)
        goals[:, :3] += [-0.55, 0.30, 0.15]
        start = rows[-1][0]
        target.time_trajectory = [start]
        target.state_trajectory[-1].value = goals.ravel().tolist()
        pub.publish(target)
        wait(lambda: reference[0] is not target and np.allclose(reference[0].state_trajectory[-1].value, goals.ravel()))
        wait(lambda: rows[-1][0] >= start + 8.0)
        samples = np.asarray([row for row in rows if row[0] >= start - 0.3])
        np.savez_compressed(output, joint_names=joints, observations=samples, goal_xyz=goals[0, :3], left_goal=goals[1])
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    record(args.parse_args().output)
