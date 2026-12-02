#!/bin/bash
# Container entry point: load Jazzy and the workspace, then run the command.
set -e
source /opt/ros/jazzy/setup.bash
source /ros2_ws/install/setup.bash
exec "$@"
