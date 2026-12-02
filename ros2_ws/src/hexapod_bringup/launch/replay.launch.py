"""Replay a bag's raw lidar and IMU topics through FAST-LIO and a Nav2 costmap.

Usage: ros2 launch hexapod_bringup replay.launch.py bag:=<input bag>
    [roll:= pitch:= height:= base_x:= ... base_yaw:= rviz:=true]
See ros2_ws/README.md, "Replay a bag".
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Raw sensor topics only; the bags also hold the Jetson's FAST-LIO output.
RAW_TOPICS = ["/livox/lidar", "/livox/imu"]


def generate_launch_description():
    bag = LaunchConfiguration("bag")
    share = get_package_share_directory("hexapod_bringup")
    fast_lio_config = os.path.join(
        get_package_share_directory("fast_lio"), "config", "mid360.yaml"
    )

    # Use the recorded time from the bag instead of the system clock for all nodes.
    sim_time = {"use_sim_time": True}

    fast_lio = Node(
        package="fast_lio",
        executable="fastlio_mapping",
        # Later entries override earlier ones; skip the map file written on exit.
        parameters=[fast_lio_config, {"pcd_save.pcd_save_en": False}, sim_time],
        output="screen",
    )
    # odom -> camera_init: levels FAST-LIO's start frame and puts odom on the floor.
    level = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="level_odom",
        arguments=[
            "--z",
            LaunchConfiguration("height"),
            "--roll",
            LaunchConfiguration("roll"),
            "--pitch",
            LaunchConfiguration("pitch"),
            "--frame-id",
            "odom",
            "--child-frame-id",
            "camera_init",
        ],
        parameters=[sim_time],
    )
    # body -> base_link: the robot body's pose in the lidar's frame. Zero only
    # fits the bench bags, where there is no robot body; on the robot it is the
    # lidar's mount.
    mount = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="mount_base_link",
        arguments=[
            *(
                arg
                for axis in ("x", "y", "z", "roll", "pitch", "yaw")
                for arg in (f"--{axis}", LaunchConfiguration(f"base_{axis}"))
            ),
            "--frame-id",
            "body",
            "--child-frame-id",
            "base_link",
        ],
        parameters=[sim_time],
    )
    costmap = Node(
        package="nav2_costmap_2d",
        executable="nav2_costmap_2d",
        name="costmap",
        parameters=[os.path.join(share, "config", "costmap.yaml"), sim_time],
        output="screen",
    )
    # The costmap is a lifecycle node; this configures and activates it.
    # Aside: heartbeat (bond) check off for replay only; on bag time the bond
    # never forms. A robot launch file must keep it on.
    lifecycle = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_costmap",
        parameters=[
            {"node_names": ["costmap"], "autostart": True, "bond_timeout": 0.0},
            sim_time,
        ],
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", os.path.join(share, "config", "replay.rviz")],
        parameters=[sim_time],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )
    # --clock publishes the bag's recorded time on /clock. The player waits,
    # paused, for the gate below to resume it.
    player = ExecuteProcess(
        cmd=[
            "ros2", "bag", "play", bag, "--clock", "--start-paused",
            "--topics", *RAW_TOPICS,
        ],
        output="screen",
    )
    # Resumes the player once FAST-LIO subscribes to the raw topics, so it
    # sees the bag's first IMU samples, then exits on FAST-LIO's first pose.
    # The lifecycle manager starts after that: activating the costmap any
    # earlier fails, as its clock reads 0 before bag time arrives.
    gate = Node(
        package="hexapod_bringup",
        executable="replay_gate.py",
        arguments=[
            # FAST-LIO's node name, set in its source (laserMapping.cpp).
            "--subscriber", "laser_mapping",
            "--topics", *RAW_TOPICS,
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("bag", description="Input bag folder"),
            DeclareLaunchArgument(
                "roll", default_value="0.0", description="Levelling roll, rad"
            ),
            DeclareLaunchArgument(
                "pitch", default_value="0.0", description="Levelling pitch, rad"
            ),
            DeclareLaunchArgument(
                "height",
                default_value="0.0",
                description="Lidar height above the floor, m",
            ),
            *(
                DeclareLaunchArgument(
                    f"base_{axis}",
                    default_value="0.0",
                    description=f"base_link {axis} in the lidar (body) frame, {unit}",
                )
                for axis, unit in (
                    ("x", "m"),
                    ("y", "m"),
                    ("z", "m"),
                    ("roll", "rad"),
                    ("pitch", "rad"),
                    ("yaw", "rad"),
                )
            ),
            DeclareLaunchArgument(
                "rviz", default_value="false", description="Open RViz"
            ),
            fast_lio,
            level,
            mount,
            costmap,
            rviz,
            player,
            gate,
            # Exit code 1: FAST-LIO or the player never came up, or the bag
            # ended before a pose.
            RegisterEventHandler(
                OnProcessExit(
                    target_action=gate,
                    on_exit=lambda event, _: (
                        [lifecycle]
                        if event.returncode == 0
                        else [EmitEvent(event=Shutdown(reason="replay gate failed"))]
                    ),
                )
            ),
            # Stop everything when playback ends.
            RegisterEventHandler(
                OnProcessExit(
                    target_action=player,
                    on_exit=[EmitEvent(event=Shutdown(reason="bag finished"))],
                )
            ),
        ]
    )
