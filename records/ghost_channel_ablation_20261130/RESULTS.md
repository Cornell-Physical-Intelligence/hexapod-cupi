# Ghost-channel ablation: full results (surrogate, 2026-12-01)

Four matched surrogate PPO fine-tunes from od1 u1200 (destination_v70) under pfit1's recipe without the
predictor, 2000 updates, one training seed each, differing only in which leg-odometry ghost columns the
actor sees as zero (critic unchanged): control (all nine), no_time (column 4), no_side (columns 0-1),
no_along (columns 7-8). Judged at u2000 on main's walking-requirements judge (stage2_flat, 26 cases):
plain, and with the leg-stand fitted actuator axes on test seeds 20261110 and 20261111.

Setup, hashes and interpretation: `records/curriculum_20261109/decisions.md`, "Result — ghost-channel
ablation on the surrogate (2026-12-01)", and [GHOST_INPUTS.md](../distilled_bm0_u1000_20261112/GHOST_INPUTS.md).
The training and judging code (the three ablation input names, `run_ablation.sh`, `compare_arms.py`) is on
`jg2399/ghost-channel-ablation` and goes up with the native PR. Limits: surrogate only, one training seed
per arm, judged at u2000 only, no native replay.

## Run log

```
[2026-11-30 08:15:39] commit 6d2c6ce3, start records/curriculum_20261109/od1/checkpoint_update001200.pt (3bdfb00559840787), updates 2000
[2026-11-30 16:37:41] trained control (terrain_v2_odom): exit 0, {"update": 2000, "reward": -135.1566507911937, "command_speed": 0.09359696811236506, "std": 0.05000017583370209, "collect_s": 4.277, "learn_s": 0.721, "wall_s":
[2026-11-30 16:37:46] trained no_time (terrain_v2_odom_no_time): exit 0, {"update": 2000, "reward": -86.09586087361377, "command_speed": 0.10350821085711767, "std": 0.05000017583370209, "collect_s": 2.825, "learn_s": 0.336, "wall_s":
[2026-12-01 00:13:34] trained no_along (terrain_v2_odom_no_along): exit 0, {"update": 2000, "reward": -133.3925695486614, "command_speed": 0.05647740282541376, "std": 0.05000017583370209, "collect_s": 2.412, "learn_s": 0.571, "wall_s":
[2026-12-01 00:13:39] trained no_side (terrain_v2_odom_no_side): exit 0, {"update": 2000, "reward": -34.98822263170061, "command_speed": 0.09726765888521527, "std": 0.05000017583370209, "collect_s": 1.753, "learn_s": 0.244, "wall_s":
[2026-12-01 00:47:29] judged no_time u2000
[2026-12-01 00:47:36] judged control u2000
[2026-12-01 01:21:03] judged no_along u2000
[2026-12-01 01:21:22] judged no_side u2000
judge_control_u2000_fitted_20261110: 21/26 pass; failed walk_0.050_180deg, walk_0.050_225deg, walk_0.050_270deg, arc_-0.15, route_forward_0.5m
judge_control_u2000_fitted_20261111: 20/26 pass; failed stand, walk_0.025_180deg, walk_0.025_315deg, arc_+0.15, route_forward_0.5m, route_back_0.5m
judge_control_u2000_plain: 26/26 pass
judge_no_along_u2000_fitted_20261110: 6/26 pass; failed walk_0.025_0deg, walk_0.025_45deg, walk_0.025_90deg, walk_0.025_135deg, walk_0.025_180deg, walk_0.025_225deg, walk_0.025_270deg, walk_0.025_315deg, walk_0.050_0deg, walk_0.050_45deg, walk_0.050_90deg, walk_0.050_135deg, walk_0.050_180deg, walk_0.050_225deg, walk_0.050_270deg, walk_0.050_315deg, arc_-0.15, arc_+0.15, route_forward_0.5m, route_back_0.5m
judge_no_along_u2000_fitted_20261111: 6/26 pass; failed walk_0.025_0deg, walk_0.025_45deg, walk_0.025_90deg, walk_0.025_135deg, walk_0.025_180deg, walk_0.025_225deg, walk_0.025_315deg, walk_0.050_0deg, walk_0.050_45deg, walk_0.050_90deg, walk_0.050_135deg, walk_0.050_180deg, walk_0.050_225deg, walk_0.050_270deg, walk_0.050_315deg, arc_-0.15, arc_+0.15, route_forward_0.5m, route_left_0.5m, route_back_0.5m
judge_no_along_u2000_plain: 10/26 pass; failed walk_0.025_0deg, walk_0.025_45deg, walk_0.025_90deg, walk_0.025_135deg, walk_0.025_180deg, walk_0.025_315deg, walk_0.050_0deg, walk_0.050_45deg, walk_0.050_90deg, walk_0.050_135deg, walk_0.050_180deg, walk_0.050_225deg, walk_0.050_270deg, walk_0.050_315deg, arc_-0.15, arc_+0.15
judge_no_side_u2000_fitted_20261110: 11/26 pass; failed walk_0.025_0deg, walk_0.025_180deg, walk_0.025_225deg, walk_0.025_270deg, walk_0.025_315deg, walk_0.050_45deg, walk_0.050_180deg, walk_0.050_270deg, walk_0.050_315deg, turn_-0.20, turn_+0.20, arc_-0.15, route_diagonal_0.5m, route_left_0.5m, route_L_0.8m
judge_no_side_u2000_fitted_20261111: 7/26 pass; failed walk_0.025_0deg, walk_0.025_90deg, walk_0.025_135deg, walk_0.025_180deg, walk_0.025_270deg, walk_0.025_315deg, walk_0.050_0deg, walk_0.050_180deg, walk_0.050_270deg, walk_0.050_315deg, turn_-0.20, turn_+0.20, arc_-0.15, arc_+0.15, route_forward_0.5m, route_diagonal_0.5m, route_left_0.5m, route_back_0.5m, route_L_0.8m
judge_no_side_u2000_plain: 16/26 pass; failed walk_0.025_180deg, walk_0.025_270deg, walk_0.025_315deg, walk_0.050_45deg, walk_0.050_180deg, walk_0.050_225deg, walk_0.050_270deg, walk_0.050_315deg, turn_+0.20, arc_-0.15
judge_no_time_u2000_fitted_20261110: 21/26 pass; failed stand, walk_0.025_315deg, walk_0.050_180deg, walk_0.050_225deg, walk_0.050_270deg
judge_no_time_u2000_fitted_20261111: 21/26 pass; failed walk_0.050_225deg, walk_0.050_315deg, route_forward_0.5m, route_left_0.5m, route_back_0.5m
judge_no_time_u2000_plain: 26/26 pass
[2026-12-01 01:21:23] ABLATION DONE
```

## Every metric and every case (compare_arms.py output)

## fitted_20261110 u2000

| metric | control | no_time | no_side | no_along |
|---|---|---|---|---|
| pass | 21/26 | 21/26 | 11/26 | 6/26 |
| tilt_deg worst | 1.83 | 1.93 | 1.16 | 1.75 |
| tilt_deg median | 1.14 | 1.03 | 0.822 | 1 |
| applied_torque_nm worst | 1.6 | 1.6 | 1.6 | 1.6 |
| applied_torque_nm median | 1.6 | 1.6 | 1.6 | 1.6 |
| drift_per_hold_m worst | 0.188 | 0.173 | 0.282 | 0.789 |
| drift_per_hold_m median | 0.0478 | 0.0514 | 0.121 | 0.417 |
| stopping_distance_m worst | 0.0273 | 0.0391 | 0.117 | 0.043 |
| stopping_distance_m median | 0.0141 | 0.0157 | 0.0314 | 0.0114 |
| stop_position_m worst | 0.0714 | 0.081 | 0.174 | 0.1 |
| stop_position_m median | 0.0583 | 0.0683 | 0.0998 | 0.0658 |
| speed/cmd median | 0.847 | 0.842 | 0.855 | 0.394 |
| speed/cmd min | 0.161 | 0.16 | 0.127 | 0.176 |
| hold max gap m (worst) | 0.188 | 0.173 | 0.282 | 0.789 |
| hold end gap m (median) | 0.012 | 0.0112 | 0.0134 | 0.0129 |
| stop final dist m (worst) | 0.0273 | 0.0391 | 0.117 | 0.043 |
| joint margin rad (min) | 0.0261 | -0.00862 | 0.0218 | 0.0146 |
| joint margin rad (median) | 0.179 | 0.159 | 0.183 | 0.171 |
| cases margin < 0.05 rad | 2 | 2 | 1 | 1 |
| joint-bound steps (sum) | 0 | 2 | 0 | 0 |
| speed-bound steps (sum) | 0 | 0 | 0 | 0 |
| peak joint speed rad/s | 34.7 | 37.5 | 31.4 | 33.8 |
| touchdown overshoot (sum) | 0 | 0 | 0 | 0 |
| action |a|>=0.95 frac (max) | 0.000556 | 0.00111 | 0.000833 | 0.00356 |
| target at limiter frac (median) | 0.278 | 0.273 | 0.286 | 0.28 |
| root height m (min mean) | 0.0977 | 0.0986 | 0.1 | 0.0998 |
| worst joint torque rms Nm | 0.98 | 0.961 | 0.928 | 0.946 |
| peak foot force N | 250 | 280 | 253 | 287 |
| consensus pass/checked | 0/0 | 0/0 | 0/0 | 0/0 |
| complete_trace worst |  | 262 |  |  |
| complete_trace median |  | 262 |  |  |

| case | control | no_time | no_side | no_along |
|---|---|---|---|---|
| stand | pass | FAIL tilt_deg | pass | pass |
| walk_0.025_0deg | pass (43 mm) | pass (44 mm) | FAIL drift_per_hold_m (239 mm) | FAIL drift_per_hold_m (289 mm) |
| walk_0.025_45deg | pass (30 mm) | pass (31 mm) | pass (79 mm) | FAIL drift_per_hold_m (339 mm) |
| walk_0.025_90deg | pass (17 mm) | pass (19 mm) | pass (20 mm) | FAIL drift_per_hold_m (391 mm) |
| walk_0.025_135deg | pass (66 mm) | pass (79 mm) | pass (74 mm) | FAIL drift_per_hold_m (305 mm) |
| walk_0.025_180deg | pass (38 mm) | pass (37 mm) | FAIL drift_per_hold_m (254 mm) | FAIL drift_per_hold_m (133 mm) |
| walk_0.025_225deg | pass (58 mm) | pass (71 mm) | FAIL drift_per_hold_m,stopping_distance_m (104 mm) | FAIL drift_per_hold_m (142 mm) |
| walk_0.025_270deg | pass (48 mm) | pass (41 mm) | FAIL drift_per_hold_m (185 mm) | FAIL drift_per_hold_m (167 mm) |
| walk_0.025_315deg | pass (85 mm) | FAIL drift_per_hold_m (110 mm) | FAIL drift_per_hold_m (201 mm) | FAIL drift_per_hold_m (430 mm) |
| walk_0.050_0deg | pass (39 mm) | pass (76 mm) | pass (35 mm) | FAIL drift_per_hold_m (624 mm) |
| walk_0.050_45deg | pass (35 mm) | pass (73 mm) | FAIL stopping_distance_m (64 mm) | FAIL drift_per_hold_m (602 mm) |
| walk_0.050_90deg | pass (38 mm) | pass (51 mm) | pass (91 mm) | FAIL drift_per_hold_m (789 mm) |
| walk_0.050_135deg | pass (25 mm) | pass (28 mm) | pass (39 mm) | FAIL drift_per_hold_m (404 mm) |
| walk_0.050_180deg | FAIL drift_per_hold_m (157 mm) | FAIL drift_per_hold_m (106 mm) | FAIL drift_per_hold_m (177 mm) | FAIL drift_per_hold_m (533 mm) |
| walk_0.050_225deg | FAIL drift_per_hold_m (188 mm) | FAIL complete_trace | pass (90 mm) | FAIL drift_per_hold_m,tilt_deg (488 mm) |
| walk_0.050_270deg | FAIL drift_per_hold_m (128 mm) | FAIL drift_per_hold_m (173 mm) | FAIL drift_per_hold_m (282 mm) | FAIL drift_per_hold_m (455 mm) |
| walk_0.050_315deg | pass (47 mm) | pass (60 mm) | FAIL drift_per_hold_m (160 mm) | FAIL drift_per_hold_m (445 mm) |
| turn_-0.20 | pass (15 mm) | pass (16 mm) | FAIL drift_per_hold_m (163 mm) | pass (16 mm) |
| turn_+0.20 | pass (65 mm) | pass (56 mm) | FAIL drift_per_hold_m (137 mm) | pass (51 mm) |
| arc_-0.15 | FAIL drift_per_hold_m (104 mm) | pass (40 mm) | FAIL drift_per_hold_m (179 mm) | FAIL drift_per_hold_m (516 mm) |
| arc_+0.15 | pass (58 mm) | pass (49 mm) | pass (32 mm) | FAIL drift_per_hold_m (517 mm) |
| route_forward_0.5m | FAIL tilt_deg | pass | pass | FAIL stop_position_m |
| route_diagonal_0.5m | pass | pass | FAIL stopping_distance_m,stop_position_m | pass |
| route_left_0.5m | pass | pass | FAIL stopping_distance_m | pass |
| route_back_0.5m | pass | pass | pass | FAIL stop_position_m |
| route_L_0.8m | pass | pass | FAIL stopping_distance_m,stop_position_m | pass |

## fitted_20261111 u2000

| metric | control | no_time | no_side | no_along |
|---|---|---|---|---|
| pass | 20/26 | 21/26 | 7/26 | 6/26 |
| tilt_deg worst | 1.95 | 2.14 | 1.46 | 2.52 |
| tilt_deg median | 1.12 | 1.07 | 0.861 | 0.917 |
| applied_torque_nm worst | 1.6 | 1.6 | 1.6 | 1.6 |
| applied_torque_nm median | 1.6 | 1.6 | 1.6 | 1.6 |
| drift_per_hold_m worst | 0.107 | 0.132 | 0.297 | 0.737 |
| drift_per_hold_m median | 0.0478 | 0.0545 | 0.114 | 0.393 |
| stopping_distance_m worst | 0.0543 | 0.127 | 0.176 | 0.0899 |
| stopping_distance_m median | 0.014 | 0.0151 | 0.0314 | 0.0101 |
| stop_position_m worst | 0.093 | 0.147 | 0.219 | 0.121 |
| stop_position_m median | 0.0638 | 0.0964 | 0.189 | 0.086 |
| speed/cmd median | 0.847 | 0.858 | 0.849 | 0.384 |
| speed/cmd min | 0.728 | 0.158 | 0.0908 | 0.124 |
| hold max gap m (worst) | 0.107 | 0.132 | 0.297 | 0.737 |
| hold end gap m (median) | 0.0109 | 0.012 | 0.0169 | 0.0139 |
| stop final dist m (worst) | 0.0543 | 0.127 | 0.176 | 0.0899 |
| joint margin rad (min) | 0.0039 | 0.000517 | 0.0717 | 0.0417 |
| joint margin rad (median) | 0.172 | 0.169 | 0.181 | 0.152 |
| cases margin < 0.05 rad | 3 | 2 | 0 | 1 |
| joint-bound steps (sum) | 0 | 9 | 0 | 0 |
| speed-bound steps (sum) | 0 | 0 | 0 | 0 |
| peak joint speed rad/s | 29.9 | 27.1 | 31.3 | 27.9 |
| touchdown overshoot (sum) | 0 | 0 | 0 | 0 |
| action |a|>=0.95 frac (max) | 0.00111 | 0.00144 | 0.00116 | 0.00338 |
| target at limiter frac (median) | 0.242 | 0.269 | 0.26 | 0.267 |
| root height m (min mean) | 0.0974 | 0.0985 | 0.0992 | 0.0995 |
| worst joint torque rms Nm | 0.966 | 0.959 | 0.933 | 0.997 |
| peak foot force N | 218 | 217 | 257 | 258 |
| consensus pass/checked | 0/0 | 0/0 | 0/0 | 0/0 |

| case | control | no_time | no_side | no_along |
|---|---|---|---|---|
| stand | FAIL tilt_deg | pass | pass | pass |
| walk_0.025_0deg | pass (33 mm) | pass (100 mm) | FAIL drift_per_hold_m (107 mm) | FAIL drift_per_hold_m (435 mm) |
| walk_0.025_45deg | pass (41 mm) | pass (77 mm) | pass (54 mm) | FAIL drift_per_hold_m (436 mm) |
| walk_0.025_90deg | pass (81 mm) | pass (69 mm) | FAIL drift_per_hold_m (112 mm) | FAIL drift_per_hold_m (371 mm) |
| walk_0.025_135deg | pass (62 mm) | pass (26 mm) | FAIL drift_per_hold_m (187 mm) | FAIL drift_per_hold_m (304 mm) |
| walk_0.025_180deg | FAIL drift_per_hold_m (107 mm) | pass (55 mm) | FAIL drift_per_hold_m,stopping_distance_m (117 mm) | FAIL drift_per_hold_m (294 mm) |
| walk_0.025_225deg | pass (24 mm) | pass (44 mm) | pass (51 mm) | FAIL drift_per_hold_m (103 mm) |
| walk_0.025_270deg | pass (48 mm) | pass (53 mm) | FAIL drift_per_hold_m (206 mm) | pass (78 mm) |
| walk_0.025_315deg | FAIL tilt_deg (38 mm) | pass (67 mm) | FAIL drift_per_hold_m (227 mm) | FAIL drift_per_hold_m (335 mm) |
| walk_0.050_0deg | pass (48 mm) | pass (38 mm) | FAIL drift_per_hold_m (110 mm) | FAIL drift_per_hold_m (422 mm) |
| walk_0.050_45deg | pass (54 mm) | pass (86 mm) | pass (79 mm) | FAIL drift_per_hold_m (737 mm) |
| walk_0.050_90deg | pass (38 mm) | pass (38 mm) | pass (70 mm) | FAIL drift_per_hold_m (569 mm) |
| walk_0.050_135deg | pass (23 mm) | pass (22 mm) | pass (53 mm) | FAIL drift_per_hold_m (430 mm) |
| walk_0.050_180deg | pass (33 mm) | pass (39 mm) | FAIL drift_per_hold_m (271 mm) | FAIL drift_per_hold_m (393 mm) |
| walk_0.050_225deg | pass (86 mm) | FAIL drift_per_hold_m (101 mm) | pass (88 mm) | FAIL drift_per_hold_m (394 mm) |
| walk_0.050_270deg | pass (57 mm) | pass (67 mm) | FAIL drift_per_hold_m (191 mm) | FAIL drift_per_hold_m (267 mm) |
| walk_0.050_315deg | pass (87 mm) | FAIL drift_per_hold_m (132 mm) | FAIL drift_per_hold_m,stopping_distance_m (297 mm) | FAIL drift_per_hold_m (649 mm) |
| turn_-0.20 | pass (40 mm) | pass (48 mm) | FAIL drift_per_hold_m (220 mm) | pass (52 mm) |
| turn_+0.20 | pass (47 mm) | pass (51 mm) | FAIL drift_per_hold_m (107 mm) | pass (47 mm) |
| arc_-0.15 | pass (64 mm) | pass (54 mm) | FAIL drift_per_hold_m (223 mm) | FAIL drift_per_hold_m (482 mm) |
| arc_+0.15 | FAIL tilt_deg (58 mm) | pass (82 mm) | FAIL drift_per_hold_m (191 mm) | FAIL drift_per_hold_m (642 mm) |
| route_forward_0.5m | FAIL stopping_distance_m,tilt_deg | FAIL stopping_distance_m | FAIL stopping_distance_m,stop_position_m | FAIL stop_position_m |
| route_diagonal_0.5m | pass | pass | FAIL stopping_distance_m,stop_position_m | pass |
| route_left_0.5m | pass | FAIL tilt_deg | FAIL stopping_distance_m,stop_position_m | FAIL stopping_distance_m,stop_position_m |
| route_back_0.5m | FAIL stopping_distance_m,tilt_deg | FAIL stopping_distance_m,stop_position_m | FAIL stopping_distance_m | FAIL stopping_distance_m,tilt_deg,stop_position_m |
| route_L_0.8m | pass | pass | FAIL stopping_distance_m,stop_position_m | pass |

## plain u2000

| metric | control | no_time | no_side | no_along |
|---|---|---|---|---|
| pass | 26/26 | 26/26 | 16/26 | 10/26 |
| tilt_deg worst | 0.568 | 0.544 | 0.886 | 0.571 |
| tilt_deg median | 0.347 | 0.278 | 0.486 | 0.264 |
| applied_torque_nm worst | 1.6 | 1.6 | 1.6 | 1.6 |
| applied_torque_nm median | 1.6 | 1.6 | 1.6 | 1.6 |
| drift_per_hold_m worst | 0.0443 | 0.0507 | 0.227 | 0.481 |
| drift_per_hold_m median | 0.0245 | 0.0211 | 0.1 | 0.289 |
| stopping_distance_m worst | 0.0129 | 0.0113 | 0.022 | 0.0119 |
| stopping_distance_m median | 0.00894 | 0.0076 | 0.0163 | 0.00749 |
| stop_position_m worst | 0.0687 | 0.0667 | 0.0747 | 0.0665 |
| stop_position_m median | 0.0651 | 0.063 | 0.068 | 0.063 |
| speed/cmd median | 0.848 | 0.848 | 0.848 | 0.53 |
| speed/cmd min | 0.158 | 0.159 | 0.157 | 0.176 |
| hold max gap m (worst) | 0.0443 | 0.0507 | 0.227 | 0.481 |
| hold end gap m (median) | 0.0154 | 0.0166 | 0.0567 | 0.267 |
| stop final dist m (worst) | 0.0129 | 0.0113 | 0.022 | 0.0119 |
| joint margin rad (min) | 0.157 | 0.171 | 0.155 | 0.0855 |
| joint margin rad (median) | 0.239 | 0.234 | 0.237 | 0.22 |
| cases margin < 0.05 rad | 0 | 0 | 0 | 0 |
| joint-bound steps (sum) | 0 | 0 | 0 | 0 |
| speed-bound steps (sum) | 0 | 0 | 0 | 0 |
| peak joint speed rad/s | 43.6 | 40.2 | 41 | 34.5 |
| touchdown overshoot (sum) | 1307 | 1126 | 1252 | 1288 |
| action |a|>=0.95 frac (max) | 0 | 0 | 0 | 0 |
| target at limiter frac (median) | 0.0426 | 0.0389 | 0.0368 | 0.0336 |
| root height m (min mean) | 0.104 | 0.104 | 0.103 | 0.103 |
| worst joint torque rms Nm | 0.908 | 0.886 | 0.892 | 0.91 |
| peak foot force N | 82.3 | 80.4 | 80.5 | 81 |
| consensus pass/checked | 26/26 | 26/26 | 16/26 | 9/26 |

| case | control | no_time | no_side | no_along |
|---|---|---|---|---|
| stand | pass | pass | pass | pass |
| walk_0.025_0deg | pass (15 mm) | pass (12 mm) | pass (49 mm) | FAIL drift_per_hold_m (310 mm) |
| walk_0.025_45deg | pass (12 mm) | pass (14 mm) | pass (84 mm) | FAIL drift_per_hold_m (259 mm) |
| walk_0.025_90deg | pass (14 mm) | pass (15 mm) | pass (57 mm) | FAIL drift_per_hold_m (159 mm) |
| walk_0.025_135deg | pass (13 mm) | pass (18 mm) | pass (30 mm) | FAIL drift_per_hold_m (133 mm) |
| walk_0.025_180deg | pass (12 mm) | pass (11 mm) | FAIL drift_per_hold_m (131 mm) | FAIL drift_per_hold_m (134 mm) |
| walk_0.025_225deg | pass (21 mm) | pass (19 mm) | pass (57 mm) | pass (82 mm) |
| walk_0.025_270deg | pass (30 mm) | pass (24 mm) | FAIL drift_per_hold_m (169 mm) | pass (88 mm) |
| walk_0.025_315deg | pass (27 mm) | pass (26 mm) | FAIL drift_per_hold_m (206 mm) | FAIL drift_per_hold_m (307 mm) |
| walk_0.050_0deg | pass (25 mm) | pass (18 mm) | pass (33 mm) | FAIL drift_per_hold_m (466 mm) |
| walk_0.050_45deg | pass (24 mm) | pass (28 mm) | FAIL drift_per_hold_m (104 mm) | FAIL drift_per_hold_m (428 mm) |
| walk_0.050_90deg | pass (44 mm) | pass (51 mm) | pass (42 mm) | FAIL drift_per_hold_m (336 mm) |
| walk_0.050_135deg | pass (39 mm) | pass (41 mm) | pass (57 mm) | FAIL drift_per_hold_m (348 mm) |
| walk_0.050_180deg | pass (30 mm) | pass (28 mm) | FAIL drift_per_hold_m (153 mm) | FAIL drift_per_hold_m (367 mm) |
| walk_0.050_225deg | pass (30 mm) | pass (36 mm) | FAIL drift_per_hold_m (112 mm) | FAIL drift_per_hold_m (185 mm) |
| walk_0.050_270deg | pass (43 mm) | pass (51 mm) | FAIL drift_per_hold_m (188 mm) | FAIL drift_per_hold_m (270 mm) |
| walk_0.050_315deg | pass (44 mm) | pass (38 mm) | FAIL drift_per_hold_m (227 mm) | FAIL drift_per_hold_m (480 mm) |
| turn_-0.20 | pass (7 mm) | pass (6 mm) | pass (96 mm) | pass (6 mm) |
| turn_+0.20 | pass (17 mm) | pass (18 mm) | FAIL drift_per_hold_m (114 mm) | pass (13 mm) |
| arc_-0.15 | pass (32 mm) | pass (19 mm) | FAIL drift_per_hold_m (107 mm) | FAIL drift_per_hold_m (344 mm) |
| arc_+0.15 | pass (24 mm) | pass (23 mm) | pass (65 mm) | FAIL drift_per_hold_m (481 mm) |
| route_forward_0.5m | pass | pass | pass | pass |
| route_diagonal_0.5m | pass | pass | pass | pass |
| route_left_0.5m | pass | pass | pass | pass |
| route_back_0.5m | pass | pass | pass | pass |
| route_L_0.8m | pass | pass | pass | pass |
