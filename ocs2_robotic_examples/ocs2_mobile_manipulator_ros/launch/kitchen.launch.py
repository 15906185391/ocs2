"""PSI R1 simulated mobile manipulation with an interactive kitchen cart."""

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def kitchen_model(source, output):
    """Bake parked joint positions into the URDF used by both Pinocchio and RViz."""
    tree = ET.parse(source)
    active = {f"right_arm_joint{i}" for i in range(1, 8)}
    parked = {
        "ankle_pitch_joint": -0.45,
        "knee_pitch_joint": 0.90,
        "torso_pitch_joint": -0.45,
        "left_arm_joint1": 1.28,
        "left_arm_joint2": -1.12,
        "left_arm_joint4": -0.55,
    }
    joints = {j.attrib["name"]: j for j in tree.findall("joint")}
    if tree.getroot().get("name") != "psi_r1" or not (active | parked.keys()) <= joints.keys():
        raise ValueError(f"Incompatible PSI R1 robot description: {source}")
    for name, joint in joints.items():
        if name in active or joint.get("type") == "fixed":
            continue
        angle = parked.get(name, 0.0)
        if angle:
            origin = joint.find("origin")
            rpy = np.fromstring(origin.attrib["rpy"], sep=" ")
            axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
            rotation = Rotation.from_euler("xyz", rpy) * Rotation.from_rotvec(angle * axis)
            origin.set("rpy", " ".join(format(v, ".16g") for v in rotation.as_euler("xyz")))
        joint.set("type", "fixed")
        for tag in ("axis", "limit", "mimic", "dynamics", "safety_controller"):
            element = joint.find(tag)
            if element is not None:
                joint.remove(element)
    tree.write(output, encoding="utf-8", xml_declaration=True)


def start(context):
    share = Path(get_package_share_directory("psi_r1"))
    temp = tempfile.TemporaryDirectory(prefix="ocs2_psi_r1_")
    model = Path(temp.name) / "psi_r1_kitchen.urdf"
    kitchen_model(share / "urdf/Psi_R1.urdf", model)
    common = (
        Path(get_package_share_directory("ocs2_mobile_manipulator_ros"))
        / "launch/include/environment.launch.py"
    )
    return [
        RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(function=lambda _: temp.cleanup())])),
        AppendEnvironmentVariable("ROS_PACKAGE_PATH", str(share.parent), prepend=True),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(common)),
            launch_arguments={
                "initialGoalFrame": "hand2_link_base",
                "urdfFile": str(model),
                "taskFile": LaunchConfiguration("taskFile"),
                "libFolder": LaunchConfiguration("libFolder"),
            }.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("demoCloud", default_value="true"),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument(
                "taskFile",
                default_value=get_package_share_directory("ocs2_mobile_manipulator")
                + "/config/psi_r1/task.info",
            ),
            DeclareLaunchArgument(
                "libFolder", default_value="/tmp/ocs2_mobile_manipulator_auto_generated/psi_r1_kitchen"
            ),
            OpaqueFunction(function=start),
        ]
    )
