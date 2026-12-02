# ROS 2 Jazzy image with this workspace built in. See README.md, "Docker".
FROM ros:jazzy-ros-base

# Compiler jobs; low by default for the Jetson's 7.4 GB of memory.
ARG MAKE_JOBS=2

SHELL ["/bin/bash", "-c"]

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        cmake git ros-dev-tools ros-jazzy-pcl-ros libapr1-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ros2_ws
COPY hexapod.repos ./
COPY patches/ patches/
COPY src/hexapod_bringup/ src/hexapod_bringup/

# README steps 2 to 5.
RUN mkdir -p src/external \
    && vcs import --recursive src/external < hexapod.repos \
    && touch src/external/Livox-SDK2/COLCON_IGNORE \
    && cmake -S src/external/Livox-SDK2 -B src/external/Livox-SDK2/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build src/external/Livox-SDK2/build -j"${MAKE_JOBS}" \
    && cmake --install src/external/Livox-SDK2/build \
    && ldconfig \
    && cp src/external/livox_ros_driver2/package_ROS2.xml src/external/livox_ros_driver2/package.xml \
    && cp -r src/external/livox_ros_driver2/launch_ROS2 src/external/livox_ros_driver2/launch \
    && git -C src/external/FAST_LIO apply ../../../patches/fast_lio_cxx17.patch

# Dependencies that ros-base lacks but the desktop install used in WSL has.
RUN apt-get update \
    && rosdep update --rosdistro jazzy \
    && rosdep install --from-paths src --ignore-src --rosdistro jazzy -y \
    && rm -rf /var/lib/apt/lists/*

# README step 6.
RUN source /opt/ros/jazzy/setup.bash \
    && MAKEFLAGS="-j${MAKE_JOBS}" colcon build --parallel-workers 1 \
        --cmake-args -DROS_EDITION=ROS2 -DDISTRO_ROS=jazzy -DCMAKE_BUILD_TYPE=Release

COPY entrypoint.sh /entrypoint.sh
RUN chmod 755 /entrypoint.sh

# Keeps these nodes apart from any Humble nodes on the Jetson.
ENV ROS_DOMAIN_ID=42

# UID 1000: matches `cupi`, so files written to mounted folders belong to it.
USER ubuntu
WORKDIR /home/ubuntu

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
