"""Lab 3 bring-up: Gazebo + RViz2 + controllers + /pick_and_place action server.

  ros2 launch arm_pick_place lab3.launch.py                 # simulation
  ros2 launch arm_pick_place lab3.launch.py hardware:=true port:=/dev/ttyUSB0
  ros2 launch arm_pick_place lab3.launch.py moveit:=true    # bonus: MoveIt 2
  ros2 launch arm_pick_place lab3.launch.py headless:=true  # no GUI windows
"""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            RegisterEventHandler)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg = get_package_share_directory('arm_pick_place')
    controllers = os.path.join(pkg, 'config', 'controllers.yaml')
    world = os.path.join(pkg, 'worlds', 'lab3.sdf')
    rviz_cfg = os.path.join(pkg, 'config', 'lab3.rviz')
    robot_description = xacro.process_file(
        os.path.join(pkg, 'urdf', 'arm.urdf.xacro'),
        mappings={'controllers_file': controllers}).toxml()

    headless = LaunchConfiguration('headless')
    hardware = LaunchConfiguration('hardware')
    moveit = LaunchConfiguration('moveit')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': [PythonExpression([
            "'-r -s ' if '", headless, "' == 'true' else '-r '"]), world]}.items())

    clock_bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'], output='screen')

    rsp = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        parameters=[{'robot_description': ParameterValue(robot_description, value_type=str),
                     'use_sim_time': True}])

    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-topic', '/robot_description', '-name', 'lab3_arm', '-z', '0.0'])

    controllers_spawner = Node(
        package='controller_manager', executable='spawner',
        arguments=['joint_state_broadcaster', 'arm_controller', 'gripper_controller',
                   '--controller-manager-timeout', '60'])

    rviz = Node(
        package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg],
        parameters=[{'use_sim_time': True}], condition=UnlessCondition(headless))

    server = Node(
        package='arm_pick_place', executable='pick_and_place_server.py',
        output='screen',
        parameters=[{'use_sim_time': True,
                     'use_moveit': ParameterValue(moveit, value_type=bool)}])

    servo_bridge = Node(
        package='arm_pick_place', executable='servo_bridge.py', output='screen',
        parameters=[{'port': LaunchConfiguration('port')}],
        condition=IfCondition(hardware))

    move_group = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('arm_pick_place_moveit_config'),
            'launch', 'move_group.launch.py')),
        condition=IfCondition(moveit))

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('hardware', default_value='false',
                              description='start the serial bridge to the real servos'),
        DeclareLaunchArgument('port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('moveit', default_value='false',
                              description='bonus: plan with MoveIt 2'),
        gazebo, clock_bridge, rsp, spawn, controllers_spawner, rviz, servo_bridge,
        move_group,
        # start the action server once the controllers are up
        RegisterEventHandler(OnProcessExit(target_action=controllers_spawner,
                                           on_exit=[server])),
    ])
