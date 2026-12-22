# Leg stand measurements

Draft of 14 November 2026. Read this page at the stand. Each test lists what to do, what to write down and the
number to compare with. [LEG_STAND_HARDWARE](../../docs/LEG_STAND_HARDWARE.md) holds the parts and wiring, and
[README](README.md) holds the camera height tracker.

## Before any test

The stand cannot drive a motor yet. Tick each item first.

- [ ] Motor power supply. Set it to the lowest voltage the battery will reach. The motor allows 15 to 60 V and
      is rated at 48 V. Voltage used: ______ V
- [ ] Motor cable adapter at 1 Mbit/s.
- [ ] A power cutoff within reach of the person at the stand.
- [ ] Motor settings, to match the simulator:

  | Setting | Value |
  | --- | --- |
  | Spring stiffness | 12 |
  | Damping | 0.442 coxa, 0.246 femur, 0.106 tibia |
  | Torque limit (`limit_torque`) | 1.6 N·m |
  | Command timeout (`CAN_TIMEOUT`) | 4000, which is 0.2 s. The motor ships with it off. |

- [ ] Motor firmware version: ______  What the motor is bolted to (its cooling): ______

Each motor reply carries four readings: angle, speed, torque and temperature. The motor raises a fault at 135 °C.

## Reference numbers

| Item | Number |
| --- | --- |
| Robot weight | 7.47 kg |
| Weight on one foot, six legs down | 12.2 N |
| Weight on one foot, three legs down | 24.4 N |
| Extra weight on one foot for each kg on the deck, six legs down | 1.6 N |
| Targets the controller sends | 50 per second |
| Joint range in walking | within 20° of the standing angle |
| Joint-speed limit, provisional | 19 turns per minute |
| Torque cap in the simulator | 1.6 N·m |
| Motor, continuous torque at standstill | 1.2 N·m |
| Motor, torque at standstill for 175 s | 1.6 N·m |
| Motor, rated torque at 100 turns per minute with the maker's cooling plate | 1.6 N·m |
| Standing angles of one leg | coxa 0°, femur −17.2°, tibia 22.9° |

## Test 1: one motor on the bench

Send a target 50 times a second for 5 minutes. That is 15,000 targets.

| Reading | Simulator assumes | Measured |
| --- | --- | --- |
| Replies missed, out of 15,000 | 0 | |
| Delay from a target jump to first motion | 0 ms | |
| Angle sign and zero against a mark on the motor | correct | |
| Time for the motor to release after targets stop | 0.2 s | |

## Test 2: speed sweep

This test sets the joint-speed limit. Press the foot down with 12 N, then with 24 N. Sweep one joint back and
forth across its walking range at a constant target speed. Hold each speed for several minutes.

Walking ranges from the recorded walk: coxa −8° to +9°, femur −5° to +14°, tibia −9° to +4°, from the standing
angle.

Lag is the angle by which the joint trails its target. The simulator predicts it for a free joint. A load adds
4.8° for each N·m.

| Speed, turns/min | Coxa lag, predicted | measured | Femur lag, predicted | measured | Tibia lag, predicted | measured |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 2.2° | | 1.2° | | 0.5° | |
| 19 | 4.2° | | 2.3° | | 1.0° | |
| 30 | 6.6° | | 3.7° | | 1.6° | |
| 46 | 10.2° | | 5.7° | | 2.4° | |
| 60 | 13.3° | | 7.4° | | 3.2° | |

For each joint and speed, also write down:

| Joint | Speed | Peak torque, N·m | Average torque, N·m | Temperature at the end, °C |
| --- | --- | --- | --- | --- |
| | | | | |
| | | | | |
| | | | | |

A speed passes when four things hold:

1. Measured lag is within 1° of the prediction plus the load term.
2. Peak torque is under 1.6 N·m.
3. Average torque is under the motor's continuous rating.
4. Temperature levels off under the 135 °C fault.

The limit is the highest passing speed on the weakest joint, times 0.8. Limit found: ______ turns per minute

## Test 3: standing hold

This test tells you whether the robot can stand with its deck load. Weigh each deck part first.

| Deck part | Weight, kg |
| --- | --- |
| Mid-360 laser scanner | 0.265 |
| Jetson Orin Nano and carrier | |
| Camera | |
| Battery | |
| Mounts and cables | |
| **Total** | |

Press the foot down with 12.2 N plus 1.6 N for each kg of deck weight. Hold the standing angles for 10 minutes.

| Minute | Femur torque, N·m | Tibia torque, N·m | Temperature, °C |
| --- | --- | --- | --- |
| 1 | | | |
| 5 | | | |
| 10 | | | |

Compare: the simulator's hardest-worked joint holds 1.17 N·m with an empty deck. The test passes when torque
stays under 1.2 N·m and temperature levels off.

## Test 4: step and slow sweep

These readings give the friction and the inertia that the motor model needs. Take the foot off the plate.

| Reading | Measured |
| --- | --- |
| Jump one target by 5°. Time to cover 90% of the jump, ms | coxa ____ femur ____ tibia ____ |
| Overshoot past the target, degrees | coxa ____ femur ____ tibia ____ |
| Sweep at 2 turns per minute. Torque in each direction, N·m | coxa ____ femur ____ tibia ____ |

Ask the locomotion owner for the simulator's curve of the same jump.

## Test 5: leg replay

Replay the right middle leg from the recorded 5 cm/s walk: 20 s of targets at 50 per second, in
`src/locomotion/tests/fixtures/control_trace.npz`. Keep the foot on the plate.

| Reading | Coxa, simulator | measured | Femur, simulator | measured | Tibia, simulator | measured |
| --- | --- | --- | --- | --- | --- | --- |
| Mean absolute gap between target and angle | 0.94° | | 2.99° | | 1.77° | |
| RMS torque from 400 Hz samples, N·m | 0.15 | | 0.76 | | 0.50 | |
| Peak torque, N·m | 1.13 | | 1.34 | | 0.88 | |

Also record the foot force and the carriage height. Then replay at 1.5 and 2 times the speed.

## The stand's own sensors

| Sensor | Check | Result |
| --- | --- | --- |
| USB power | Startup current, running current, voltage under load, noise with the motor on | |
| Force sensor | Known loads at the foot positions. Repeat up and down for hysteresis. | |
| Carriage encoder | Home reference. Distance per count against gauge blocks. | |
| Camera tracker | Width of the inked tag squares by calipers. Nominal 20.8 mm. | |
| Camera tracker | Five reference points and two held-out points over the full stroke. On 9 November a 90.00 mm move read 87.44 mm. | |
| Camera tracker | Camera tilt against the mount design. Measured 7.35° on 9 November. | |

## One test away from the stand

Place 2, 5 and 10 cm blocks on a flat floor. Record the laser scanner at its mounting height. Count the blocks
that the height map shows. The map must show a 5 cm obstacle.

| Block | Shown in the height map |
| --- | --- |
| 2 cm | |
| 5 cm | |
| 10 cm | |

## Where the numbers go

| Number | File |
| --- | --- |
| Joint-speed limit and measured torque | `robot/active_model.json` |
| Deck weight | payload entry of `configs/walking_requirements.json` |
| Delay and missed replies | training settings, issue 67 |
| Friction, inertia and step curves | `src/locomotion/robots/rs05.py` |
