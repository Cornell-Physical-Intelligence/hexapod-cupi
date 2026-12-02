# The bm0 chain on the native simulator

`run_chain_native.sh` runs the bm0 chain (`../run_chain.sh`, recorded on the CPU MuJoCo surrogate) in
Isaac Lab on Spark's GPU. It starts from the natively trained v70 odometry policy at u1200
(`dest_v70_odom_u2000_seed20261011_20261107_001`, sha256 `4b98753b…`).

**Status:** written and unit-tested on CPU doubles. No stage has run in Isaac Lab yet. Nothing may
launch until the program lead approves the native runs and the source change (see "Before the first
run").

## Stages

| stage | what runs | where |
|---|---|---|
| 0. admission | standing diagnostics of this source (1 and 128 robots, canonical simulator), then the standing admission every later pack binds | Spark GPU, then an Isaac container for the admission |
| 1. collect | the start policy runs without learning (`train.py --collect-actor-inputs`) under four fitted axes (no delay), seeds 20261011–14; `native_inputs.py` converts each run | Spark GPU |
| 1. predictor | `scripts/delay_predictor.py merge` and `train` (120 epochs, 5 folds), unchanged | Spark CPU |
| 2. pfit1 | 2000 PPO updates from the start, predictor B in front (2 controls), all five axes, anchor 0.006, seed 20261110 | Spark GPU, in chunks |
| 3. bm0 | 1000 DAgger updates (`train.py --distill`) from pfit1, nylon + 0.75 kg body, all five axes | Spark GPU |
| 4. judge | `play.py` (main's walking-requirements judge, stage2_flat) on bm0 u1000: standard and nylon body, fitted axes off and on, seed 20261110 | Spark GPU |
| 5. record | `$HOME/NAME/chain_record.txt`: commit, hashes, judge passes | Spark |

## What the native code adds (this branch)

- `src/locomotion/robots/dynamics.py`: the fitted-axis declaration and per-row draw, shared with the
  surrogate, so a row's episode draws the same values in both simulators.
- `src/locomotion/omniwalk/fitted_dynamics.py`: applies the draws natively. The delay is a per-robot
  queue before the target. Damping is per robot in the explicit motor law. Joint friction is PhysX
  static and dynamic joint friction effort (N·m, Isaac Sim 5+). Rotor inertia is PhysX armature. Toe
  friction is a per-robot material, snapped to 64 levels of its range. Everything is read back after
  writing, and the canonical values are written back before the final recipe check. It also writes a
  declared body link (`robots/body_mass.py`, nylon + 0.75 kg) once at the first reset.
- `--randomize FIELD=VALUE` and `--body nylon_0.75` on native training and evaluation, recorded in
  the run identity. The physics config and standing admission stay the canonical ones.
- `scripts/train.py`: `--collect-actor-inputs`, `--predictor/--predict-controls` (predictor in
  front of the actor, `rl/delay_predictor.py`), `--distill` (`rl/distill.py`).
- `scripts/play.py`: builds the destination inputs of every experiment, including v70's
  `terrain_v2_odom` and the speed-scaled gait clock, as the surrogate evaluator does. Main's native
  evaluator refused those checkpoints.
- `evaluation/runner.py`: the motor-law check uses each episode's drawn damping when damping is
  randomized.
- `spark/prepare.py`: the same options for packs.

The native fitted dynamics, collection and predictor wiring follow a version written on 2026-11-11
whose standing admission never got a GPU turn (`fitted_native_standing*_20261111_002` on Spark).

## Differences from the surrogate chain

- Collection runs the training task's commands with the trainer's exploration deviation and no
  joint-speed noise, not the evaluator's 61 cases with the actor's mean. Each episode is its own fold
  "case". `COLLECT_UPDATES=14` gives about the surrogate collection's 64,000 rows per seed.
- pfit1 runs in chunks of `PFIT_CHUNK` (1000) updates, because one allocation is capped at 6 h and
  the native v70 run reached u1735 in that time. A later chunk starts from the previous chunk's last
  checkpoint, so its anchor holds that start, not the original one.
- 128 robots per training run (native training accepts 128 or 512).
- The judge is main's walking-requirements judge. The old 96-case scorer is gone on main.
- Native evaluation requires the checkpoint's training seed and exactly the source it trained on
  (`contracts/release.py`), so there is no second test seed (the surrogate judge also used 20261111),
  and every stage of one chain runs from one commit. Each of the 26 cases still draws its own fitted
  values.
- Native toe friction is written at 64 levels of its range (PhysX limits distinct materials).

## Before the first run

1. The program lead's approval of the native runs and of this source change (spark/, omniwalk/,
   scripts/ and evaluation/ files).
2. Transfer the committed branch to Spark without pushing anywhere, as for terrain_isaac (a git
   bundle), check it out in a fresh folder and `uv sync --frozen`. The driver refuses a checkout with
   uncommitted changes.
3. Smoke first:
   `nohup bash records/distilled_bm0_u1000_20261112/pipeline/native/run_chain_native.sh bm0n_smoke_YYYYMMDD --smoke > ~/bm0n_smoke.log 2>&1 &`
   It runs every stage at toy size, including the standing admission. Then the full chain under a
   fresh name. `--from STAGE` reuses finished stages of the same name.

Untested natively, and checked first by the smoke:
- PhysX takes and reads back the joint friction, armature, per-robot materials and body inertia as
  written. A write that does not read back stops the run.
- The body inertia frame: the canonical centre of mass must read back with an identity orientation.
- Distillation on CUDA.
- `play.py`'s v70 inputs.
