#!/usr/bin/env python3
"""Start a paused bag player once FAST-LIO subscribes, then wait for its first pose.

replay.launch.py starts `ros2 bag play --start-paused` and this node together.
This node:

1. Waits until --subscriber subscribes to every topic in --topics. FAST-LIO
   estimates gravity and the IMU's bias from the first IMU samples, so a bag
   that starts before it subscribes degrades its output without any warning.
2. Calls the player's resume service.
3. Exits 0 on the first message on --odometry. The launch file then activates
   the costmap, which fails to activate while its clock still reads 0, that
   is, before bag time arrives.

Exits 1 if the subscriptions or the player's service are missing after
--timeout seconds.
"""

import argparse
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from rosbag2_interfaces.srv import Resume


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--subscriber", required=True, help="Name of the node that must subscribe"
    )
    parser.add_argument(
        "--topics", nargs="+", required=True, help="Topics it must subscribe to"
    )
    parser.add_argument("--odometry", default="/Odometry", help="Its pose topic")
    parser.add_argument(
        "--player", default="/rosbag2_player", help="The bag player's node"
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Seconds to wait, wall time"
    )
    # A launch_ros Node appends --ros-args; argparse must not see them.
    return parser.parse_args(remove_ros_args(sys.argv)[1:])


def run(node, args):
    log = node.get_logger()
    deadline = time.monotonic() + args.timeout

    waiting = set(args.topics)
    while True:
        waiting = {
            topic
            for topic in waiting
            if not any(
                info.node_name == args.subscriber
                for info in node.get_subscriptions_info_by_topic(topic)
            )
        }
        if not waiting:
            break
        if time.monotonic() > deadline:
            log.error(
                f"{args.subscriber} has not subscribed to {sorted(waiting)} "
                f"after {args.timeout} s"
            )
            return 1
        rclpy.spin_once(node, timeout_sec=0.1)

    client = node.create_client(Resume, f"{args.player}/resume")
    if not client.wait_for_service(timeout_sec=max(0.0, deadline - time.monotonic())):
        log.error(f"{args.player}/resume is not available after {args.timeout} s")
        return 1
    future = client.call_async(Resume.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
    if not future.done():
        log.error(f"{args.player}/resume did not answer")
        return 1
    log.info(f"{args.subscriber} has subscribed; playing the bag")

    poses = []
    node.create_subscription(Odometry, args.odometry, poses.append, 1)
    while not poses:
        rclpy.spin_once(node, timeout_sec=0.5)
    log.info(f"First message on {args.odometry}")
    return 0


def main():
    args = parse_args()
    rclpy.init()
    node = Node("replay_gate")
    try:
        return run(node, args)
    except (KeyboardInterrupt, ExternalShutdownException):
        # The launch stops this node when the bag ends before the first pose.
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
