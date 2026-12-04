"""Launch mode ROS 2.

Contoh::

    ros2 launch vision_swerve vision.launch.py
    ros2 launch vision_swerve vision.launch.py use_simulation:=true
    ros2 launch vision_swerve vision.launch.py params_file:=/path/ke/params.yaml

Argumen launch:

``params_file``
    Berkas parameter YAML (bawaan: ``share/vision_swerve/config/vision_params.yaml``).
``use_simulation``
    ``true`` untuk memakai citra simulasi bawaan (tanpa kamera terpasang).
``camera_index``
    Indeks device kamera V4L2; diabaikan bila ``use_simulation`` atau picamera2 aktif.
``log_level``
    Tingkat log node (``debug``, ``info``, ``warn``, ``error``).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    params_file = LaunchConfiguration("params_file")
    use_simulation = LaunchConfiguration("use_simulation")
    camera_index = LaunchConfiguration("camera_index")
    log_level = LaunchConfiguration("log_level")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("vision_swerve"), "config", "vision_params.yaml"]
                ),
                description="Berkas parameter YAML untuk node visi.",
            ),
            DeclareLaunchArgument(
                "use_simulation",
                default_value="false",
                description="Pakai citra simulasi (tanpa kamera).",
            ),
            DeclareLaunchArgument(
                "camera_index",
                default_value="0",
                description="Indeks device kamera V4L2.",
            ),
            DeclareLaunchArgument(
                "log_level",
                default_value="info",
                description="Tingkat log node.",
            ),
            Node(
                package="vision_swerve",
                executable="vision_node",
                name="vision_swerve_node",
                output="screen",
                emulate_tty=True,
                arguments=["--ros-args", "--log-level", log_level],
                parameters=[
                    params_file,
                    {
                        "use_simulation": ParameterValue(use_simulation, value_type=bool),
                        "camera_index": ParameterValue(camera_index, value_type=int),
                    },
                ],
            ),
        ]
    )
