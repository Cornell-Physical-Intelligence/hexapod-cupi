# Hexapod architecture

This guide specifies the hexapod's modules, signals and hardware, and it names
the file that owns each decision. Use [TRAINING](docs/TRAINING.md) for
locomotion goals and acceptance, and the
[progress site](https://cornell-physical-intelligence.github.io/hexapod-cupi/)
for demonstrated results.

The robot surveys an open, flat field with an omnidirectional lidar. An
operator draws the area and its exclusions on a map, and the robot receives an
elevation map of that area. The robot follows a route through the area and
stops at each survey point.

## Signal flow

```mermaid
flowchart LR
  Sensors["Lidar, camera, GPS"] --> Perception["Perception"]
  Perception -->|"pose, scan progress"| Planner["Path planner: route search"]
  Planner -->|"waypoints"| Follower["Path planner: route follower"]
  Perception -->|"pose"| Follower
  Follower -->|"velocity command"| Policy["Motion control: walking loop"]
  Lidar["Lidar IMU"] -->|"IMU stream"| Cond["Motion control: IMU conditioning"]
  Cond -->|"rotation rate, gravity direction"| Policy
  Policy -->|"θ_des"| Low["Low level control"]
  Low -->|"θ, θ̇"| Policy
  Low -->|"motor command"| Robot["Robot: 18 motors"]
  Robot -->|"θ, θ̇"| Low
```

## Modules

| Module | People | Input | Output |
| --- | --- | --- | --- |
| Perception | Hendry (`justanotherinternetguy`), Claire (`cclaireshi`), Thomas (`ThomasXin50`) | Lidar points, IMU stream, stereo images, GPS fix | Pose, scan progress |
| Path planner | Amanuel (`amanuel1167`), Alicia (`ah2445-dev`), Thomas (`ThomasXin50`) | Pose, scan progress, elevation map | Velocity command |
| Motion control | Julian (`S0ulSyte`), Shaurya (`ShauryaSen`) | Velocity command, θ, θ̇, IMU stream | θ_des |
| Low level control | Nick (`GoatDerril`) | θ_des, motor replies | Motor commands, θ, θ̇ |

## Signals

| Signal | Fields | Rate | Notes |
| --- | --- | --- | --- |
| Pose | x, y in m; heading in rad | Open | Map frame: +x east, +y north, heading counterclockwise from +x. Type `Pose2D`. |
| Scan progress | Open | Open | |
| Waypoint | x, y in m; yaw in rad | On each new route | Map frame. Yaw is the body's heading at that point. Internal to the path planner. |
| Velocity command | vx forward, vy left in m/s; wz turn rate in rad/s | On each new command | Type `VelocityCommand`. Allowed values: see [Navigation and commands](#navigation-and-commands). |
| IMU stream | Rotation rate in rad/s, acceleration in g, 3 axes each | 200, 500, 100 or 50 Hz, by setting | Lidar axes. UDP port 56401, published as `/livox/imu`. |
| θ, θ̇ | 18 joint angles in rad, 18 joint rates in rad/s | 50 Hz | Joint order: `JOINT_NAMES` in `src/locomotion/robots/hexapod.py`. |
| θ_des | 18 joint position targets in rad | 50 Hz | Same joint order. |
| Motor command | Open | Open | |

## Hardware

Positions are in the body frame, from the body's centre. Each row marked
PR #116 comes from the open sensor head PR, which is not approved yet.

| Part | Specification |
| --- | --- |
| Motors | 18 RS05, one for each joint. CAN at 1 Mbit/s. Each motor senses angle, current or torque, temperature and voltage. |
| Sensor head (PR #116) | One aluminium plate, 144 g, that carries the lidar and the camera at the +Y end, over the Jetson. |
| Lidar | Livox Mid-360. Roll and pitch on the body are 0. PR #116: centred, 120 mm toward +Y, optical centre 209.5 mm above the ground, connector toward the body's centre. Livox splitter cable to the Jetson's Ethernet jack, 100BASE-TX. 9 to 27 V, 6.5 W average. |
| IMU | ICM40609, inside the lidar. It is the robot's one IMU. |
| Camera | Stereo. PR #116: Orbbec Gemini 336, lens centred, 200 mm toward +Y, 174.5 mm above the ground, pitched 25 degrees down. Depth view 90 × 65 degrees, from 0.10 m. USB to the Jetson. |
| GPS | No RTK. Position error up to 3 m. |
| Computer | Jetson Orin Nano 8 GB, inside the body at the +Y end. |
| Battery (PR #116) | 13S 2 Ah LiPo pack, 48.1 V, 636 g, inside the body at the −Y end. |
| Mass (PR #116) | 8.74 kg with the sensor head and cables. The approved model has 7.47 kg. |

## Perception

Jobs: localization and mapping (SLAM), object detection and tracking, and road
segmentation.

FAST-LIO computes the pose from the lidar and the IMU. GPS places that pose in
the map frame.

## Path planner

The route search produces waypoints. `planner.py` and `grid.py` in
`src/navigation` return (x, y) points today, with no yaw.

### Navigation and commands

The route follower, `WaypointFollower` in `src/navigation/waypoint.py`,
compares the pose with the next waypoint and sends a velocity command. The
policy receives no position and no heading.

| Rule | Value |
| --- | --- |
| Walk commands | 8 directions, 45 degrees apart, at 0.025 or 0.05 m/s |
| Turn command | 0.2 rad/s, either direction |
| Stand command | All zero |
| Heading while walking | Held at a multiple of 45 degrees |
| Shortest hold of a walk command | 2 s. A reached goal or a heading error of 0.05 rad ends the hold. |
| Goal reached | Within 0.06 m |
| Waypoint yaw | Not read yet |

`stage2_flat` in `configs/walking_requirements.json` owns the command values.
Navigation sends those commands alone, and
`src/navigation/tests/test_requirements.py` fails when the follower's commands
and the file differ. A wider set of commands needs a new requirement set and a
new judgement of the controller.

The map frame is one local east-north frame for the map, the route and the
pose. `Pose2D` has no time stamp and no uncertainty field. Extend it before
the route follower reads a live pose.

## Motion control

The walking loop runs the policy `c48_long` at 50 Hz.
`configs/accepted_controller.json` names its checkpoint.

### Policy input

The input has 233 values. `src/locomotion/rl/wrapper.py` sets their order and
scale.

| Block | Size | Content |
| --- | --- | --- |
| Frames | 5 × 42 | The last 5 cycles, oldest first. Each frame: rotation rate (3), gravity direction (3), θ − neutral (18), θ̇ (18). |
| Command | 3 | vx, vy, wz |
| Last targets | 18 | (previous θ_des − neutral) / 0.35 |
| Gait clock | 2 | Sine and cosine of a phase with a period of 60 cycles. Both are 0 under the stand command. |

The neutral pose is 0 rad for each coxa, −0.3 rad for each femur and 0.4 rad
for each tibia.

### Policy output

The policy returns 18 actions, `a`. The walking loop computes θ_des:

```
m      = clip((a + previous a) / 2, −1, 1)       previous a = 0 on the first cycle
target = clip(neutral + 0.35 × m, joint limits)
θ_des  = previous θ_des + clip(target − previous θ_des, −0.040, 0.040)
```

### IMU conditioning

This program does not exist yet. It reads `/livox/imu` and gives the walking
loop two vectors at 50 Hz, in the order forward, left, up:

- Rotation rate in rad/s.
- Gravity direction, a unit vector. It is (0, 0, −1) on a level body.

In the URDF's body axes, the code takes forward as −Y, left as +X and up as +Z. See [Open](#open) for the front of the robot.

The program converts acceleration to m/s², rotates each reading from the
lidar's axes to the body's, and filters the gyroscope and the accelerometer
together to find gravity.

## Low level control

The simulator applies this law to each joint at 400 Hz:

```
τ = 12 × (θ_des − θ) − KD × θ̇
```

| Constant | Value |
| --- | --- |
| KD | 0.442 coxa, 0.246 femur, 0.106 tibia |
| Torque limit | 1.6 N·m up to 450 rpm, falling to 0 at 480 rpm |

`src/locomotion/robots/rs05.py` holds the law. On the robot, low level control
drives the 18 motors over CAN and returns θ and θ̇.

## Not built yet

| Item | Missing |
| --- | --- |
| Motor bus | CAN adapter, number of buses, message format, loop rate, and where the law runs: in the motor or on the Jetson. The repo has no CAN code. |
| Walking loop | The program on the Jetson: load `c48_long`, build the input, send θ_des. Also start-up, shut-down and the zero of each joint. |
| IMU conditioning | The program, the lidar's yaw on the body, and the measured delay and noise. `c48_long` trained with neither. |
| Live pose | FAST-LIO runs on recorded data alone (`ros2_ws/`, open PRs #112 and #113). Also a time stamp on the pose and the step from GPS to the map frame. |
| Waypoint yaw | Yaw in the route search's output and in the route follower's input. |
| Sensor mounts | PR #116 holds the sensor head's design and a candidate URDF of 8.11 kg. The candidate has no lidar or camera link and no sensor head mass. `hardware/sensor_head/out/sensor_head.json` in that PR holds the positions. |
| Power | Converters from the battery to the lidar and the Jetson, and a switch. |
| Timing | A measured budget on the Jetson for the lidar driver, FAST-LIO, the walking loop and the motor loop. |
| Controller | In simulation `c48_long` drifts 0.298 m in a 20 s walk (limit 0.10 m) and tilts 1.81 degrees at rest (limit 1.7 degrees). It trained on the 7.47 kg model and is untested with delay, payload and sensor noise. The leg stand numbers are pending. |

## Open

- Front of the robot. The sensor head of PR #116 faces +Y. The code and `c48_long` take −Y as forward.
- Approval of the Gemini 336 and of the sensor head in PR #116.
- Content of the scan progress.
- Outputs of object detection and of road segmentation.
- Source and format of the elevation map.
- Reader of the motors' current or torque, temperature and voltage.
- IMU: output rate, axis directions inside the lidar, time base of its
  packets, and the walking loop's action on stale data.
- Start of the gait clock on the robot.

## Owner files

The program lead decides the content of the first four files. Contributors edit
`site/project.json` for progress, and a step becomes done only with a named
acceptance. To change a decision, change its file. The last column names what
reads each file; review covers a field that no check reads, such as
`pose_source`.

| File | Decides | Read by |
| --- | --- | --- |
| [`robot/active_model.json`](robot/active_model.json) | The approved robot model and its motor corrections, with the hash of each model file. | `tools/check_pipeline_lineages.py current` binds the URDF, model and USD hashes. |
| [`configs/walking_requirements.json`](configs/walking_requirements.json) | What the survey asks of the walking controller: the commands navigation may send, the hold times, the stop tolerance and routes, the tilt and motor torque limits, the pose source and the payload. | `contracts.command.CommandSet` builds the bank used by training, navigation and [the judge](src/locomotion/evaluation/requirements.py); native packs freeze the owner file with their source manifest. |
| [`configs/accepted_controller.json`](configs/accepted_controller.json) | The one checkpoint the project calls its walking controller, the requirement set it claims, each judged row with its evidence, and what nobody has judged yet. | `tools/controller_evidence.py` binds hashes, limits, values and verdicts to their source records in publication checks and regression tests. |
| [`configs/approved_code_version.json`](configs/approved_code_version.json) | The code version approved to run native evaluations of the accepted controller, and the receipt that binds its runtime files. | `tests/test_approved_code_version.py` binds the receipt; `tools/project_site.py check` reports a lapsed approval and does not fail on it. |
| [`site/project.json`](site/project.json) | The roadmap: the state of each step, its owner file and what done means. | `tools/project_site.py check` refuses a done step that its rules do not admit. |

## Code boundaries

| Package | Responsibility |
| --- | --- |
| [`robot/`](robot/active_model.json) | Select the approved model and its motor corrections. Keep model identity with simulation inputs and results. |
| [`src/locomotion/`](src/locomotion/README.md) | Train and evaluate the walking controller. Keep the omniwalk and hexapod experiments separate; share evaluation tools and motion-prior data. |
| [`src/contracts/`](src/contracts/README.md) | Define shared velocity commands and planar poses without simulator dependencies. Retain checkpoint identity checks. |
| [`src/navigation/`](src/navigation/README.md) | Plan routes and turn poses into the commands of the walking requirements. It holds a waypoint follower and a grid route planner. |
| [`src/mission/`](src/mission/README.md) | Future operator controls and mission execution. Its Mid-360 ray-pattern and transport prototypes have no navigation role yet. |
| `viewer/` and `site/` | Inspect the model and publish progress. Keep these tools outside robot control. |

Navigation and mission code use the shared contracts and must not import
locomotion. Keep planning and network access outside the control loop. A
simulator backend belongs behind the locomotion interface; its choice must
not dictate the route follower or mission API.

GeoData owns survey data acquisition and export. Agree on pose and stop-status
exchange with the payload team before integrating survey execution.

## Integration requirements

- Keep the full moving footprint within the approved area, including position
  error and stopping distance.
- Define command validity and the handling of a lost pose or GPS fix before
  the route follower drives hardware.
- Use the approved model in `robot/active_model.json` and the controller in
  `configs/accepted_controller.json`. A candidate becomes the controller only
  by replacing that file.
- Run native evaluations on the code version that
  `configs/approved_code_version.json` approves.
- Validate actuator behavior on the
  [single-leg stand](docs/LEG_STAND_HARDWARE.md) before full-body tests.
  Simulation evidence alone cannot qualify a hardware release.
