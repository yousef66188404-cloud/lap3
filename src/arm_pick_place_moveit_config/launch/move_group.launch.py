"""MoveIt 2 move_group for the Lab 3 arm (bonus).
Started by:  ros2 launch arm_pick_place lab3.launch.py moveit:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    arm = get_package_share_directory('arm_pick_place')
    config = (
        MoveItConfigsBuilder('lab3_arm', package_name='arm_pick_place_moveit_config')
        .robot_description(
            file_path=os.path.join(arm, 'urdf', 'arm.urdf.xacro'),
            mappings={'controllers_file': os.path.join(arm, 'config', 'controllers.yaml')})
        .robot_description_semantic(file_path='config/lab3_arm.srdf')
        .robot_description_kinematics(file_path='config/kinematics.yaml')
        .joint_limits(file_path='config/joint_limits.yaml')
        .trajectory_execution(file_path='config/moveit_controllers.yaml')
        .planning_pipelines(pipelines=['ompl'])
        .to_moveit_configs()
    )
    return LaunchDescription([
        Node(package='moveit_ros_move_group', executable='move_group', output='screen',
             parameters=[config.to_dict(), {'use_sim_time': True}]),
    ])
