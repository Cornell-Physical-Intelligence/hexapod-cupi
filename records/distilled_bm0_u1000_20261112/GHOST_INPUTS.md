# The ghost inputs: sources and evidence

Answers the PR #108 input review: where each of the nine ghost channels the bm0 actor receives comes
from, and the evidence for feeding them to a joint-level actor.

**All nine ghost channels are original to this experiment as inputs to the walking actor.** No paper
found feeds any of them to a joint-level policy in this form; the nearest prior work and the difference
from it are given per channel. Paths are relative to the repository root and refer to this branch.

## Where the actor receives them

- **Simulator ghost (critic, and the actor in earlier models):** `ghost_v10_features` in `src/locomotion/omniwalk/mdp/destination.py:91`. The along-track pair is added by `along_track=True` (the `ghost_v11` layout, 9 values).
- **Robot-computable version (this PR's actor):** `OdometryGhost.features`, `src/locomotion/omniwalk/mdp/odometry.py:139`. It produces the same nine values from leg odometry instead of the simulator's world pose.
- **Actor and critic split:** `DestinationInputs.actor_view`, `src/locomotion/omniwalk/mdp/destination_inputs.py:95`. The actor gets the odometry version and the critic keeps the simulator ghost.
- **Reference ("ghost"):** the pose reached by integrating the current command from where the body was when that command began. It is reset at every command change.

## Each channel

| Actor columns | Channel | Scale | Added | Why (record) | Nearest prior work | Difference | Status |
|---|---|---|---|---|---|---|---|
| 0–1 | Sideways gap: the body-to-ghost gap with its along-path part removed, in navigation axes | ÷ 0.1 m | v20 (`ghost_v10`) | robots lagged and slid at top speed | (a) cross-track error in path followers, e.g. the Weaver hexapod's; (b) Rudin et al. 2022, Sec. II-A: a joint-level actor observes the target's 3D position in the base frame | (a) feeds the path follower, not the actor; (b) a fixed goal sampled once per episode, not split into along- and cross-track, not a reference that moves with the command | **original** |
| 2–3 | sin, cos of heading gap | — | v1 (`ghost`) | c48 ended 16° off heading | none found; Rudin et al. 2022 gives the actor no target heading | — | **original** |
| 4 | Controls since the command began | ÷ 250 | v1 (`ghost`) | added together with the gap and heading | Rudin et al. 2022, Sec. II-A and II-E: the actor and critic observe the remaining time to reach the target | theirs counts down to the episode's deadline (normalization not stated); ours counts up from the last command change, scaled by the 250-control longest command | **original** |
| 5–6 | Body velocity minus ghost velocity, in navigation axes | ÷ 0.1 m/s | v20 (`ghost_v10`) | lag at top speed | velocity-tracking policies, which observe command and measured velocity as separate inputs (Rudin et al. 2022 observes base velocity alone) | ours is their difference, rotated into the ghost's heading | **original** |
| 7–8 | Along-track gap: the gap's part along the ghost's path | ÷ 0.1 m | v21 (`ghost_v11`) | walks ended 7–126 mm short or long | as columns 0–1: Weaver's along-track error; Rudin et al. 2022's base-frame target position | as columns 0–1 | **original** |

Rudin et al. 2022: N. Rudin, D. Hoeller, M. Bjelonic, M. Hutter, "Advanced Skills by Learning Locomotion and Local Navigation End-to-End", IROS 2022, https://arxiv.org/abs/2209.12827. Its actor observes the target position in the base frame and the remaining time (Sec. II-A, II-E), outputs joint position targets, and has no target-heading input.

## Evidence for feeding them to the actor (all on the surrogate)

1. **Whole ghost, same checkpoint (2026-11-07):**

   | Actor's ghost input | full96 | omni15 |
   |---|---|---|
   | simulator ghost | 59/96 | 15/16 |
   | leg-odometry ghost (od1 u1200) | 53/96 | 16/16 |
   | none (ghost-blind) | 39/96 | 8/16 |

   The leg-odometry ghost recovers 14 of the ~20 cases lost without a ghost.

2. **Channel ablation (2026-12-01, new).**
   - **Setup:** four matched fine-tunes from od1 u1200 under the pfit1 recipe, 2000 updates, one training seed each. The arms differ only in which odometry ghost columns the actor sees as zero; the critic is unchanged.
   - **Judging:** at update 2000 on main's walking-requirements judge (stage2_flat, 26 cases), plain and with the leg-stand fitted actuator axes on two test seeds.

   | Actor input | plain | fitted s10 | fitted s11 | Median drift (plain / fitted) |
   |---|---|---|---|---|
   | all nine | 26/26 | 21/26 | 20/26 | 25 / 48 mm |
   | timer zeroed (col 4) | 26/26 | 21/26 | 21/26 | 21 / 51–55 mm |
   | sideways gap zeroed (cols 0–1) | 16/26 | 11/26 | 7/26 | 100 / 114–121 mm |
   | along-track gap zeroed (cols 7–8) | 10/26 | 6/26 | 6/26 | 289 / 393–417 mm |

   - **Along-track gap:** without it the actor walks at 38–53% of the commanded speed instead of 85%, and it falls behind and stays behind. It fails nearly every walk and arc case. Turns in place and stops are unaffected.
   - **Sideways gap:** without it the actor keeps its speed but slides off the line. Both turns in place fail, and with the fitted axes it stops worse, failing 3–5 of the 5 routes.
   - **Timer:** no measured benefit on any of the three judges. It was the only arm that crossed a joint stop, by 0.009 rad, but the control came within 0.004 rad, so one seed can't separate them.
   - **Other metrics:** tilt, torque, joint speed, action saturation and body height are flat across all four arms.
   - **Record:** results in `records/curriculum_20261109/decisions.md` ("Result — ghost-channel ablation on the surrogate"); code on `jg2399/ghost-channel-ablation` (goes up with the native PR); full results in [`records/ghost_channel_ablation_20261130/RESULTS.md`](../ghost_channel_ablation_20261130/RESULTS.md).
   - **Not ablated:** the heading pair and relative velocity. They were last tested as part of the whole ghost (item 1).

## Where this leaves the inputs

- Only the command timer does not seem needed: zeroing the along-track or the sideways gap cost 10-16
  passes and multiplied drift, while zeroing the timer changed nothing measurable on any of the three
  judges. The next candidate would keep both gaps and drop the timer; the heading pair and relative
  velocity stay until they are ablated on their own. Removing an input changes the lineage and waits on
  the program lead's OK. The frozen bm0 checkpoint keeps all nine.
- This branch is a research record with no deployment claim. The native reproduction of these inputs
  and a native test of the frozen checkpoint with leg odometry come in a separate PR, with the robot
  runtime.
