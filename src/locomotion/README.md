# Locomotion

You run two Isaac Lab Direct experiments on one robot; compare each under
its own settings. [TRAINING](../../docs/TRAINING.md) defines the goal and
acceptance, and the
[code map](https://cornell-physical-intelligence.github.io/hexapod-cupi/code/)
shows definitions and imports.

| Package | Purpose | Start here |
| --- | --- | --- |
| `robots/` | Robot identity, RS05 motor model, Isaac actuator, the Step 7 randomization declaration, the leg-stand fitted dynamics declaration (`dynamics.py`) and the declared nylon + 0.75 kg body (`body_mass.py`). | `hexapod.py` |
| `omniwalk/` | Omnidirectional walking task, Direct environment and learner recipe. | `env.py`, `task.py` |
| `rl/` | RSL-RL wrapper, PPO subclasses, action distributions, the delay predictor loader and DAgger distillation. | `wrapper.py` |
| `scripts/` | Container entry points: train, play and diagnose. | `train.py` |
| `evaluation/` | Native capture, scene checks, admission, the requirements judge and training diagnostics. | `runner.py` |
| `spark/` | Prepare, launch and bind native allocations. | `prepare.py` |
| `amp/` | Motion demonstrations, motion features and AMP learning. | [README](amp/README.md) |
| `surrogate/` | CPU MuJoCo training and trace replay. | [README](surrogate/README.md) |
| `hexapod/` | Original tripod task with BC and PPO fine-tuning. | `hexapod_env.py` |
| `tests/` | CPU, parity and native replay tests. | [Verification](#verification) |

## Omniwalk files

- `env.py`: `IsaacEnv`: scene, views, layout guards, substep capture, telemetry and stock reset hooks.
- `adapter.py`: `OmniEnv`, the task-facing surface.
- `fitted_dynamics.py`: opt-in native fitted dynamics (`--randomize`) and declared body (`--body`), drawn with `locomotion/robots/dynamics.py`, read back after each write and restored before the final recipe check.
- `env_cfg.py`: `EnvConfig` and the `DirectRLEnvCfg` factory.
- `task.py`: `TrainingTask`: command holds, reward memory, selected resets and an observer hook.
- `mdp/actions.py`: slew limiter and executed-action feature.
- `mdp/frames.py`: quaternion and navigation frames.
- `mdp/observations.py`: proprioception frame and 231-value actor input.
- `mdp/commands.py`: training command settings and gait-clock period; the bank
  uses `contracts.command.CommandSet` and the walking requirements. Training
  keeps its own five-second maximum hold and zero-command quota.
- `mdp/rewards.py`: recorded yaw-gated reward.
- `mdp/loads.py`, `mdp/state.py`, `mdp/terminations.py`: 400 Hz loads and control telemetry, toe points and measured state, and the termination rule. `env.py` and the MuJoCo surrogate import them.
- `agents/rsl_rl_ppo_cfg.py`: Torch-free `ppo_config` and the default `RECIPES['c48_long']`.

The layout mirrors Isaac Lab: `robots/` is `isaaclab_assets`, `omniwalk/` a
`tasks/direct/<task>` package with `agents/`, `rl/` is `isaaclab_rl` and `scripts/`
is `scripts/reinforcement_learning/rsl_rl/`, with `cli.py` as `cli_args.py`.

## Experiment contracts

| Setting | `omniwalk` | `hexapod` |
| --- | --- | --- |
| Actor input | 231 values plus two clock values | 66 values, or 68 with its clock |
| Flat actor | 256/256/128 | 128/128/128 |
| Motor | Explicit curve and 0.040 rad/control slew; 1.6 N·m cap | Implicit PD, 1.6 N·m cap |
| Reward | Recorded yaw-gated reward | Original velocity tracking and penalties |
| Learning | PPO, or AMP with demonstrations | Scripted BC with DAgger, then PPO |

Both use 400 Hz physics with eight substeps; keep their checkpoints separate.

## Stock code and custom code

On `IsaacEnv`, the one `DirectRLEnv` subclass, `step`, `reset` and `cfg` keep
their stock meaning. Callers need a selected-row reset, a dictionary step and
`EnvConfig` as `cfg`. `OmniEnv` supplies that surface, and so does the MuJoCo
surrogate.

Pin RSL-RL 5.0.1 and Isaac Lab `ffff603e`, and follow the
[Direct tutorial](https://isaac-sim.github.io/IsaacLab/main/source/tutorials/03_envs/create_direct_rl_env.html).
Keep custom code for a named contract. The stock contact sensor averages the
patches that tell toe from shaft contact, so `IsaacEnv` keeps one raw PhysX
contact view. State reads use raw PhysX views until native parity admits
`robot.data`.

## Import direction

`tools/source_inventory.py check` enforces the cross-package edges in
`IMPORT_BOUNDARIES`, using the same import resolver as the code map. It resolves
absolute imports, relative imports and imports through package aliases. The
learner wrappers depend on the task's interface; task-specific destination
features stay in `omniwalk`. Navigation and mission cannot import locomotion,
and maintained packages cannot import the retained `hexapod` experiment or
artifact modules. A new edge needs a reviewed boundary change.

## Commands

```sh
uv run python -m locomotion.spark.prepare --help
uv run python -m locomotion.scripts.train --help
uv run python -m locomotion.scripts.play --help
uv run python -m locomotion.scripts.diagnose --help
uv run python -m locomotion.evaluation.admission --help
uv run python -m locomotion.surrogate.train --help
```

`prepare --mode` picks the script a pack runs (`ENTRY_POINTS` in
`spark/validation.py`). The default command line reproduces the recorded
configuration of the `c48_long` checkpoint. Option flags replace recipe values,
and `--recipe none` keeps the plain defaults. `test_recipe.py` proves the
recipe against the checkpoint's compatibility receipt.

For the hexapod task, put this repository's `src/` on `PYTHONPATH` in the
pinned Isaac Lab checkout. Use stock train/play scripts with callback
`locomotion.hexapod.register` and task `Hexapod-Flat-Direct-v0` or
`Hexapod-Rough-Direct-v0`. For blind walking over stairs, pits, boxes and slopes,
use callback `locomotion.hexapod.terrain.register` and task
`Hexapod-Rough-v22-Direct-v0` (`hexapod/terrain/`): a 10-level terrain
curriculum, a swing-clearance reward and an optional command-speed curriculum.
Terrain v2.2 gives every reset a level spawn area under all six toes; the
stage1v21 checkpoints trained on the v2.1 geometry (see `terrains_cfg.py`).
Set `env.obstacle_corridor=true` to add a walled corridor of static boxes and
pillars. The minimum gap shrinks with difficulty. The blind policy uses the
corridor to test recovery after contact with walls and obstacles.

```sh
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --external_callback locomotion.hexapod.terrain.register \
  --task Hexapod-Rough-v22-Direct-v0 --num_envs 14 env.obstacle_corridor=true
```

Keep the callback, task, environment count and override when you switch to
`play.py --checkpoint <path>`. The default curriculum places corridor tiles in
two columns. With 14 environments, the task assigns one robot to each column.
With the curriculum disabled, Isaac Lab samples tile types by weight.
Run BC with
`./isaaclab.sh -p -m locomotion.hexapod.tools.bc_clone` and the
[original recipe](https://github.com/Cornell-Physical-Intelligence/hexapod-cupi/blob/969ea5bc942df3122b2662650f29acd11644a41c/hexapod/METHOD.md#3-how-to-reproduce-inside-the-container)
overrides. Use the common evaluator for acceptance.
`locomotion.hexapod.tools.make_simple_collision` writes a gitignored variant of the
approved USD with one primitive collider per link; `HEXAPOD_USD` selects it for this
task alone. It has no standing admission. Read the
[throughput study](../../site/assets/collision_simplification_20261015_001/README.md).

## Step 7: domain randomization declaration

[`robots/randomization.py`](robots/randomization.py) declares `table2_v1` for
[issue #67](https://github.com/Cornell-Physical-Intelligence/hexapod-cupi/issues/67):
one field per Table II row with its status, this project's range, the draw
granularity and the reason. `declaration("table2_v1")` returns the canonical
JSON and its SHA-256, `730cad982ddac064cdd36090fd3d770a1b38a6f81aa03bba0ce792bba84b6a5c`.
Run identities, packs and admission bind that hash; `none` declares the nominal
properties and draws nothing. No row is excluded. The ranges, the push schedule
and the declaration text are frozen as of 2026-11-08, after the five-seed
surrogate comparison under #67; `test_randomization.py` pins this hash and the
grid hash below. A range change takes a new declaration name. Where an engine
departs from the declaration text, the notes below record it.

| Table II row | Paper | Project range | Draw | Status |
| --- | --- | --- | --- | --- |
| Joint stiffness | 0.8–1.2 × 100 | 0.8–1.2 × the explicit servo Kp 12 | one factor per replica | kept |
| Joint damping | 0.8–1.2 × 2 | 0.8–1.2 × the 18 named KD values | one factor per replica | kept |
| Joint position | 0.6–1.4 × nominal | additive reset-pose offset: coxa ±0.12, femur ±0.12, tibia ±0.16 rad | per joint | adapted |
| Link mass | 0.9–1.1 × nominal | 0.9–1.1 × each ledger mass, inertia scaled with it | per link | kept |
| Payload mass | 0–5 kg | 0–1.464 kg, the paper's share of a 7.466 kg robot | per replica | adapted |
| Payload position | ±0.15 m | X and Y ±0.15 m; Z fixed 0.04 m above the base origin | per replica | kept |
| Foot friction | 0.1–2.5 | 0.1–2.5 effective coefficient on the six toe caps; shafts and hulls keep 1.0 | per replica | kept |
| Motor strength | 0.8–1.2 | 0.8–1.2 × the speed-dependent ceiling, capped at 1.6 N·m | per joint | kept |

- **Joint position.** The paper scales the default pose at reset. The six coxa
  yaw joints have a 0.0 rad nominal angle, so a factor never moves them. Each
  joint adds an offset instead: 0.4 × |nominal| keeps the paper's extent on the
  femur (0.3 rad) and tibia (0.4 rad), and the coxa takes the femur half-width.
  Every offset stays inside the named travel limits, so nothing is clipped. The
  reset root height places the lowest drawn toe at the nominal 5 mm clearance.
  The actor's pose reference, the held target and the executed-action feature
  keep the nominal pose.
- **Payload.** A point mass on the base link changes its mass, centre of mass
  and parallel-axis inertia; no body is added, so the 19-body topology stays.
  The 0.04 m height is a declared deck assumption above the base centre of mass.
- **Motor strength under the cap.** The ceiling becomes
  `min(factor × curve(speed), 1.6 N·m)`. The nominal curve exceeds 1.6 N·m
  below 450 rpm, so a factor of 1.2 changes nothing below about 456 rpm, and a
  factor of 0.8 lowers the cap to 1.28 N·m everywhere. The row is asymmetric.
  The saturation counter and the over-rating reward terms keep their nominal
  1.6 N·m reference. `randomization.motor_force` applies a draw's gain and
  strength to the unchanged `robots/rs05.py` law.
- **Foot friction.** MuJoCo takes the larger of the two geom coefficients, so
  the surrogate sets a randomized replica's floor coefficient to zero and its
  toe caps carry the draw; tibia shafts and hulls keep 1.0. The native tibia is
  one SDF collision shape for the fork and the foot, so native writes the draw
  to every shape of the six tibia links. PhysX multiplies that material by the
  floor material 1.0. Toe contacts get the drawn value in both engines; a
  native shaft contact also gets it, and evaluation already counts a shaft
  contact as a non-toe floor contact.
- **Gains.** Both factors act through the explicit motor law. The implicit
  PhysX drive and the MuJoCo joint damping stay at zero.
- **Pushes, adapted.** Section V-B applies velocity perturbations at
  one-second intervals for robustness evaluation and gives no training
  schedule. Training applies a force at the base centre of mass, so it adds no
  torque: the first push 1–10 s after a reset, then every 5–10 s, each 0.2 s
  (10 controls) at 0–15 N with a uniform heading in the body XY plane and no
  vertical component. 15 N over 0.2 s changes the velocity of this robot by
  0.40 m/s, half the paper's 0.803 m/s tolerance. The six privileged values are
  the body-frame XYZ force in N, then the XYZ torque in N·m, each the mean over
  the eight physics steps of the control; they read zero outside a push and
  after a reset.
- **Draws.** Uniform. Each replica owns one generator seeded from the run
  seed, the replica index and the declaration hash. A reset redraws that
  replica alone and advances no task or learner generator. The 0.040 rad /
  20 ms limiter, the 0.35 rad action scale and the 1.6 N·m cap stay fixed.

The surrogate applies these draws under `--randomization table2_v1`
([surrogate guide](surrogate/README.md)). The native environment applies
every draw and runs the push schedule on the surrogate's timeline, so each
replica's generator yields the same draws in both engines across resets and
pushes. It reads each written value back: the tibia materials, the link
masses, centres of mass and link-axis tensors, the reset pose and root height,
and the push wrench before each physics step. The reset root height comes from
the surrogate's toe-cap points, so both engines lift the root by the same rule.
No Isaac run has exercised these writes yet (#67). This declaration admits
nothing.

Native training and standing diagnostic packs select the declaration with
`--randomization table2_v1` on `locomotion.spark.prepare`. The run identity
and `PACK.json` record the name, hash and canonical declaration. The
randomized diagnostic records the initial motor draw. The standing scorer
reconstructs that draw from the declaration, seed and replica order and checks
each 400 Hz torque sample with the existing limits. A randomized training run
requires matching one-robot and batch standing acquisitions under that
declaration and the same model, source and input hashes.

The nominal option omits the `randomization` key. Both options bind the current
physics source hashes, so the source change requires fresh standing admission.
Evaluation and noise probes run the nominal robot. Evaluation records the
checkpoint's training declaration as `checkpoint_randomization`.

`grid_declaration("table2_v1_grid")` declares the fixed-condition screen of
issue #67, SHA-256
`7d631f12e8abefd8141f0dc515eaa446b90b5563315fe41ea608db0ab2822882`. It crosses
foot friction 0.1, 1.0 and 2.5, payload 0, 0.732 and 1.464 kg, and one motor
strength factor 0.8, 1.0 or 1.2 on all joints: 27 cells. The payload sits
centred at the 0.04 m deck height, pushes stay off and every other property
keeps its nominal value. A cell holds across resets. The nominal cell steps as
the nominal robot bit for bit.

## Verification

Keep the numeric oracles in `tests/fixtures/baseline/` and the gates intact.
`test_frozen_baseline_parity.py` and `test_recorded_trace.py` check frozen
arithmetic and a recorded native trace. `test_direct_environment.py` guards the
stock lifecycle; `test_dependency_identity.py` checks the physics closure and
the shared entry hash. `test_motor_force.py`, `test_wrapper.py`,
`test_pack_binding.py`, `test_launch.py` and `test_hexapod_*.py`
cover motors, transitions, packs and hexapod sources.

## Native admission

The physics identity hashes the import closure of `adapter.py`, `env_cfg.py`
and `env.py` in `omniwalk/`, with `admission.py` and `capture.py` in
`evaluation/`, and it names the floor. `EnvConfig.floor` selects a stock
Isaac Lab floor: the recorded two-triangle mesh built by the terrain utility
(the default), the grid ground plane or a cuboid. The recorded physics depends
on the simulator's default collider offsets on that mesh, so the default keeps
both offsets None and the recipe readback refuses a floor that carries authored
offsets or a different material. The 16 October 2026 experiments
([evidence](../../site/assets/floor_contact_20261016_001/floor_experiments.json))
show why: with the robot's 153 SDF collision shapes, the stock ground plane
fails the backward probe on one joint-speed substep whatever contact offset it
carries, a cuboid fails another probe, and the mesh with authored offsets fails
two; only the mesh with default offsets reproduces the recorded one-robot
standing report byte for byte.

On that floor source `8cce83cc` passed standing admission at one and 128
robots, and the unchanged `c48_long` checkpoint passed its 13 probes through
the parity harness with all 8,088 measurements equal to the three recorded
baselines, and again through the certified loader
([verification](../../site/assets/floor_contact_20261016_001/verification.json)).
The review fixes to the replay identity and the policy smoothing changed the
runtime sources but not the physics closure, so source `717548d5` repeated the
harness replay with the same 8,088 equal measurements. Two receipts certify
that replay and bind the same runtime bytes:
[pr84_review_20261017_001](../../site/assets/pr84_review_20261017_001/compatibility/receipt.json)
adds raw trace rescoring and recomputed contact and torque reports, and
[floor_contact_20261016_002](../../site/assets/floor_contact_20261016_002/compatibility/receipt.json)
is the one the production loader ran natively, passing the 13 probes again
([verification](../../site/assets/floor_contact_20261016_002/verification.json)).
Both bind the runtime bytes of source `717548d5`. `scripts/play.py
--checkpoint-compatibility` accepts a receipt only when the running runtime
files match the ones it binds. The 2 November 2026 campaign on the reformatted
runtime renewed the receipt
([c48_receipt_renewal_20261102_001](../../site/assets/c48_receipt_renewal_20261102_001/compatibility/receipt.json)):
standing admission at 1 and 128 robots, 13 of 13 probes through the parity
harness, and a CPU production-loader check. `tools/project_site.py check`
compares the full native pack selection with the receipt, including added and
removed files and the frozen walking requirements.
`tests/native_parity_pack.py` writes a candidate replay pack with the harness
and its pinned ranges, and `spark/pack.py` records the root review of any pack
before launch. Stage 2 is judged on the walking requirements, with visual
acceptance; the 13 probes and the 96-case scorer above are history.
