"""Compatibility entry point for the MABI example and the interactive kitchen."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def start(context):
    package = Path(get_package_share_directory("ocs2_mobile_manipulator_ros"))
    kitchen = IfCondition(LaunchConfiguration("demoCloud")).evaluate(context)
    explicit_model = any(key in context.launch_configurations for key in ("urdfFile", "taskFile"))
    if kitchen and not explicit_model and LaunchConfiguration("kitchenRobot").perform(context) == "psi_r1":
        return [
            IncludeLaunchDescription(PythonLaunchDescriptionSource(str(package / "launch/kitchen.launch.py")))
        ]

    assets = Path(get_package_share_directory("ocs2_robotic_assets"))
    config = Path(get_package_share_directory("ocs2_mobile_manipulator")) / "config/mabi_mobile"
    return [
        DeclareLaunchArgument(
            "urdfFile",
            default_value=str(assets / "resources/mobile_manipulator/mabi_mobile/urdf/mabi_mobile.urdf"),
        ),
        DeclareLaunchArgument(
            "taskFile", default_value=str(config / ("task_environment.info" if kitchen else "task.info"))
        ),
        DeclareLaunchArgument(
            "libFolder", default_value="/tmp/ocs2_mobile_manipulator_auto_generated/mabi_mobile"
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(package / "launch/include/environment.launch.py")),
            launch_arguments={key: LaunchConfiguration(key) for key in ("urdfFile", "taskFile", "libFolder")}.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("demoCloud", default_value="false"),
            DeclareLaunchArgument(
                "kitchenRobot",
                default_value="psi_r1",
                choices=["psi_r1", "mabi_mobile"],
                description="Robot for the kitchen demo when no taskFile or urdfFile is supplied",
            ),
            OpaqueFunction(function=start),
        ]
    )
