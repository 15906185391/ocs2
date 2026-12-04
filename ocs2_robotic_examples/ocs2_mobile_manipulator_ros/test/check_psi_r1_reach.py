"""Exercise both palm menus and the 21-DoF whole-body controller on a freshly launched PSI R1 kitchen simulation."""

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
from sensor_msgs.msg import JointState
from scipy.spatial.transform import Rotation
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import InteractiveMarkerFeedback as Feedback
from visualization_msgs.msg import MarkerArray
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
    reference, reported_joints = [], []
    paths = {}

    def path_names(topic):
        def receive(message):
            paths[topic] = {marker.ns for marker in message.markers if marker.points}
        return receive

    for topic in ("observedPaths", "optimizedStateTrajectory"):
        n.create_subscription(MarkerArray, "/mobile_manipulator/" + topic, path_names(topic), 1)
    def joint_state_received(message):
        reported_joints[:] = message.name

    n.create_subscription(JointState, "/joint_states", joint_state_received, 1)

    def policy_received(message):
        reference[:] = message.plan_target_trajectories.state_trajectory[0].value

    n.create_subscription(MpcFlattenedController, "/mobile_manipulator_mpc_policy", policy_received, 1)
    n.create_subscription(
        String,
        "/mobile_manipulator/robot_description",
        lambda m: descriptions.append(m.data),
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    n.create_subscription(MpcObservation, "/mobile_manipulator/applied_observation", observations.append, 10)
    n.create_subscription(MpcTargetTrajectories, "/mobile_manipulator_mpc_target", commands.append, 5)

    def wait(condition, seconds=40):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(n, timeout_sec=0.03)
            if condition():
                return
        raise RuntimeError("Timed out waiting for " + str(condition))

    def markers(client):
        future = client.call_async(GetInteractiveMarkers.Request())
        wait(future.done)
        return {marker.name: marker for marker in future.result().markers}

    def coords(p):
        return np.array([p.x, p.y, p.z])

    def quat(q):
        return np.array([q.x, q.y, q.z, q.w])

    def pose_vector(pose):
        return np.r_[coords(pose.position), quat(pose.orientation)]

    def palm_errors(expected):
        errors = []
        for frame, goal_pose in zip(("hand2_link_base", "hand1_link_base"), expected):
            tf = buf.lookup_transform("world", frame, Time()).transform
            angle = (Rotation.from_quat(quat(tf.rotation)).inv() * Rotation.from_quat(goal_pose[3:])).magnitude()
            errors.append([np.linalg.norm(coords(tf.translation) - goal_pose[:3]), angle])
        return np.array(errors)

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
        body = ["ankle_pitch_joint", "knee_pitch_joint", "torso_pitch_joint", "torso_yaw_joint"]
        names = body + [f"{side}_arm_joint{i}" for side in ("left", "right") for i in range(1, 8)]
        assert set(joints) == set(names) and len(joints) == 18
        wait(lambda: reported_joints and len(paths) == 2)
        assert reported_joints == names
        assert {"Observed tool", "Observed left tool", "Observed base"} <= paths["observedPaths"]
        assert {"EE Trajectory", "Left EE Trajectory", "Base Trajectory"} <= paths["optimizedStateTrajectory"]
        assert len(observations[-1].input.value) == len(observations[-1].state.value) == 21
        links = [link.get("name") for link in model.findall("link")]
        wait(lambda: all(buf.can_transform("world", link, Time()) for link in links))
        hands = markers(goal)
        assert set(hands) == {"Goal", "LeftGoal"}
        cart_pos = coords(markers(cart)["kitchen_cart"].pose.position)
        expected = np.array(reference).reshape(2, 7)
        starts = expected.copy()
        first_state = np.array(observations[-1].state.value)
        time0 = observations[-1].time
        for i, (name, displacement, rotation) in enumerate((
            ("Goal", [0.06, 0.12, 0.10], [0.00, 0.08, 0.00]),
            ("LeftGoal", [0.08, 0.12, 0.12], [0.00, 0.00, -0.10]),
        )):
            assert np.allclose(pose_vector(hands[name].pose), starts[i], atol=0.012), "start a fresh simulation"
            expected[i, :3] += displacement
            expected[i, 3:] = (Rotation.from_rotvec(rotation) * Rotation.from_quat(starts[i, 3:])).as_quat()
            desired = Pose()
            desired.position.x, desired.position.y, desired.position.z = map(float, expected[i, :3])
            desired.orientation.x, desired.orientation.y, desired.orientation.z, desired.orientation.w = map(float, expected[i, 3:])
            msg = Feedback(header=Header(frame_id="world"), marker_name=name, client_id="r1_kitchen_test",
                           pose=desired, event_type=Feedback.POSE_UPDATE)
            feedback.publish(msg)
            wait(lambda: np.allclose(pose_vector(markers(goal)[name].pose), expected[i], atol=1e-5))
            msg.event_type = Feedback.MENU_SELECT
            msg.menu_entry_id = next(e.id for e in hands[name].menu_entries if e.title == "Send target pose")
            feedback.publish(msg)
            wait(lambda: commands and np.allclose(commands[-1].state_trajectory[0].value, expected.ravel()))
            wait(lambda: np.allclose(reference, expected.ravel()))
            settle = observations[-1].time + 8
            wait(lambda: observations[-1].time >= settle, 120)
            errors = palm_errors(expected)
            print(f"{name} committed, right/left errors [m, rad]: {errors.tolist()}", flush=True)
            assert np.all(errors < [0.025, 0.05]), errors
        rows = np.array([[o.time - time0, *o.state.value, *o.input.value] for o in observations if o.time >= time0])
        assert np.isfinite(rows).all()
        for i, name in enumerate(names):
            limit = model.find(f"./joint[@name='{name}']/limit")
            assert np.all(rows[:, 4 + i] >= float(limit.get("lower")) - 1e-4), name
            assert np.all(rows[:, 4 + i] <= float(limit.get("upper")) + 1e-4), name
        change = rows[-1, 1:22] - first_state
        print(f"{len(rows)} observations, base XY travel {np.linalg.norm(change[:2]):.4f} m, "
              f"ankle/knee/trunk pitch/yaw changes {change[3:7]} rad", flush=True)
        assert np.linalg.norm(change[:2]) > 0.02 and np.max(np.abs(change[5:7])) > 0.025
        assert all(np.linalg.norm(change[start:start + 7]) > 0.05 for start in (7, 14))
        if output:
            output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output / "r1_reach.npz", observations=rows, joint_names=names,
                                goal_xyz=expected[0, :3], goal_xyzw=expected[0, 3:],
                                left_goal=expected[1], cart_xy=cart_pos[:2])
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    check(parser.parse_args().output)
