import os
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch_ros.parameter_descriptions import ParameterValue

import launch
import launch_ros.actions
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    package = get_package_share_directory("ocs2_mobile_manipulator_ros")
    demo = LaunchConfiguration("demoCloud")
    ld = launch.LaunchDescription([
        launch.actions.DeclareLaunchArgument('demoCloud', default_value='false', description='Simulated furnished kitchen with a hand-movable cart'),
        launch.actions.DeclareLaunchArgument('use_sim_time', default_value='false'),
        launch_ros.actions.SetParameter(name='use_sim_time', value=launch.substitutions.LaunchConfiguration('use_sim_time')),
        launch.actions.DeclareLaunchArgument('onlineMapConfig', default_value=os.path.join(
            get_package_share_directory('ocs2_mobile_manipulator_ros'), 'config', 'online_map.yaml')),
        launch.actions.DeclareLaunchArgument(
            name='rviz',
            default_value='true'
        ),
        launch.actions.DeclareLaunchArgument(
            name='debug',
            default_value='false'
        ),
        launch.actions.DeclareLaunchArgument(
            name='urdfFile',
            default_value=get_package_share_directory(
                'ocs2_robotic_assets') + '/resources/mobile_manipulator/mabi_mobile/urdf/mabi_mobile.urdf'
        ),
        launch.actions.DeclareLaunchArgument(
            name='taskFile',
            default_value=[get_package_share_directory('ocs2_mobile_manipulator') + '/config/mabi_mobile/',
                           IfElseSubstitution(demo, 'task_environment.info', 'task.info')]
        ),
        launch.actions.DeclareLaunchArgument(
            name='libFolder',
            default_value='/tmp/ocs2_mobile_manipulator_auto_generated/mabi_mobile'
        ),
        launch.actions.DeclareLaunchArgument('onlineEnvironment', default_value=demo),
        launch.actions.DeclareLaunchArgument('rvizconfig', default_value=IfElseSubstitution(demo,
            os.path.join(package, 'rviz', 'kitchen.rviz'), os.path.join(package, 'rviz', 'mobile_manipulator.rviz'))),
        launch.actions.DeclareLaunchArgument('cloudTopic', default_value='/environment/points'),
        launch.actions.DeclareLaunchArgument('mapUpdateMode', default_value='snapshot'),
        launch_ros.actions.Node(
            package='ocs2_mobile_manipulator_ros', executable='local_esdf_mapper.py',
            condition=launch.conditions.IfCondition(launch.substitutions.LaunchConfiguration('onlineEnvironment')),
            parameters=[launch.substitutions.LaunchConfiguration('onlineMapConfig'), {'cloud_topic': launch.substitutions.LaunchConfiguration('cloudTopic'),
                         'kitchen_scene': ParameterValue(demo, value_type=bool),
                         'update_mode': IfElseSubstitution(demo, 'snapshot', LaunchConfiguration('mapUpdateMode'))}]),
        launch_ros.actions.Node(
            package='ocs2_mobile_manipulator_ros', executable='kitchen_scene.py',
            condition=launch.conditions.IfCondition(launch.substitutions.LaunchConfiguration('demoCloud')),
            parameters=[{'cloud_topic': launch.substitutions.LaunchConfiguration('cloudTopic')}]),
        launch.actions.DeclareLaunchArgument('environmentFile', default_value=''),
        launch.actions.IncludeLaunchDescription(
            launch.launch_description_sources.PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory(
                    'ocs2_mobile_manipulator_ros'), 'launch/include/mobile_manipulator.launch.py')
            ),
            launch_arguments={
                'rviz': launch.substitutions.LaunchConfiguration('rviz'),
                'debug': launch.substitutions.LaunchConfiguration('debug'),
                'urdfFile': launch.substitutions.LaunchConfiguration('urdfFile'),
                'onlineMapConfig': launch.substitutions.LaunchConfiguration('onlineMapConfig'),
                'onlineEnvironment': launch.substitutions.LaunchConfiguration('onlineEnvironment'),
                'environmentFile': launch.substitutions.LaunchConfiguration('environmentFile'),
                'taskFile': launch.substitutions.LaunchConfiguration('taskFile'),
                'libFolder': launch.substitutions.LaunchConfiguration('libFolder')
            }.items()
        )
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()
