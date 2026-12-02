# bm0 trained and judged on the native simulator (bm0n_20261201c, 2026-12-01/02)

**Scope:** every stage ran in Isaac Lab on Spark, except the predictor fit, which ran on Spark's CPU.
This is the bm0 chain (`records/distilled_bm0_u1000_20261112`) rerun natively from the natively
trained v70 odometry policy, by `records/distilled_bm0_u1000_20261112/pipeline/native/run_chain_native.sh`
at commit `63c24e85` (this branch). Lead approval of the native runs was relayed by Julian in chat on
2026-11-30. It is a research record, not a lineage candidate.

## Result: main's walking-requirements judge, natively

`stage2_flat`, 26 cases (stand, two speeds on eight bearings, two turns, two arcs, five routes), one
robot per case, bm0 u1000 (`c5d5a526…`), seed 20261110.

| run | body | fitted values (incl. 1–2 control delay) | passed | worst drift (≤ 0.10 m) | worst tilt (≤ 1.7°) | worst stopping distance (≤ 0.05 m) | worst route end (≤ 0.12 m) |
|---|---|---|---|---|---|---|---|
| standard_canonical | standard | off | **26/26** | 0.077 m | 0.79° | 0.013 m | 0.065 m |
| own_canonical | nylon + 0.75 kg | off | **26/26** | 0.077 m | 0.75° | 0.015 m | 0.064 m |
| standard_fitted | standard | on | **26/26** | 0.072 m | 1.10° | 0.013 m | 0.062 m |
| own_fitted | nylon + 0.75 kg | on | **26/26** | 0.068 m | 0.99° | 0.011 m | 0.063 m |

Every run judged all 26 cases with no evaluation failure (about 1.5 h each). The applied torque reaches
the 1.6 N·m bound in every run, as on the surrogate: the motors' rated cap is the bound. "Fitted values
on" draws per case the five leg-stand ranges: action delay 1–2 controls, damping 0.13–0.37×, toe
friction 0.45–0.6×, joint friction and rotor inertia per joint type.

The surrogate-trained bm0 (`records/distilled_bm0_u1000_20261112`, judged on the surrogate on
2026-11-20) gave: drift 0.071 / 0.074 m with the fitted values off (standard / nylon) and 0.048 /
0.059 m with them on; tilt 0.95 / 0.88° off and 0.73 / 0.71° on. Natively, drift is about the same off
and a little higher on, and tilt is a little higher with the fitted values on.

## The chain

| stage | what | output (sha256[:16]) |
|---|---|---|
| start | native v70 odometry u1200 (`dest_v70_odom_u2000_seed20261011_20261107_001`) | 4b98753b707cc734 |
| admission | standing admission of this source, from smoke `bm0n_smoke_20261201b` (same physics sources) | inputs 969b7d7d3b20d887 |
| 1. collect | the start policy, no learning, four fitted axes (no delay), seeds 20261011–14, 14 updates × 128 robots each: 258,047 inputs in 665 episodes | c9c5db9fbf547ded (merged inputs) |
| 1. predictor | `scripts/delay_predictor.py train` (120 epochs, 5 folds by episode), Spark CPU | 944ecd110ae8286c |
| 2. pfit1 | 2000 PPO updates from the start, predictor 2 controls ahead, all five axes, anchor 0.006, seed 20261110, two chunks of 1000 | 51c4e18d9a1fe66e |
| 3. bm0 | 1000 DAgger updates from pfit1 (teacher share 0.5 → 0 over 200), nylon + 0.75 kg body, all five axes | c5d5a526bf912027 |
| 4. judge | four runs above | judgements in `judges/` |

Held-out prediction error of the predictor (all 278 inputs, pooled over the folds): 0.063 at one
control and 0.092 at two, against 0.287 / 0.314 with no prediction and 0.077 / 0.115 for a linear
predictor. Distillation brought the student's mean squared gap to the teacher from 0.0233 to 0.00018.

## Differences from the surrogate chain

- Collection runs the training task's commands with the trainer's exploration deviation (no joint-speed
  noise), not the evaluator's 61 cases; each episode is its own fold "case".
- pfit1 ran as two allocations of 1000 updates; the second chunk's anchor holds the first chunk's end.
- 128 robots per training run.
- One test seed: native evaluation binds the checkpoint's training seed and source (`contracts/release.py`),
  so the surrogate judge's second seed (20261111) has no native run. Each case still draws its own values.
- Native toe friction is written at 64 levels of its range (PhysX limits distinct materials).

## Getting here (smokes and fixes)

Three smokes (`bm0n_smoke_20261130`, `bm0n_smoke_20261201`, `bm0n_smoke_20261201b`) ran every stage at
toy size; their runs stay on Spark. They found and fixed, in this branch: the admission folder's ACL
(`5b34c9e9`); PhysX's body convention, an inertia tensor in body axes with a principal-axes pose
(`fa55268e`, `7d2ff7ec`); the evaluation actor sized without v70's destination inputs (`036e22b0`); the
training-seed rule (`be17d39e`); the between-case recipe check against drawn materials, and retries for
two one-off Isaac start failures (`63c24e85`).

## Files

| path | what |
|---|---|
| `chain_record.txt`, `chain.log` | the driver's record (every hash, the judge counts) and log |
| `predictor/` | predictor B (`predictor.pt`), its held-out report, the merged and per-seed collection records |
| `pfit1/c1`, `pfit1/c2` | each chunk's u1000 declaration, learner config and run state; `c2/checkpoint_update001000.pt` is the teacher |
| `bm0/` | bm0 u1000 checkpoint and declaration, the u500 declaration, `distillation.json`, config and state |
| `judges/<run>/` | `judgement.json` (every case's checks), `allocation.json` (the cases), `state.json` (identity) and `native_readback.json` (the drawn and restored dynamics and body) |
| `SHA256SUMS_raw_on_spark` | hashes of all 3,866 raw files: the run folders under `/srv/cupi/hexapod/runs/julian/bm0n_20261201c_*` and the driver folder (`home/bm0n_20261201c`). The read-only copy is `/srv/cupi/hexapod/runs/julian/bm0n_20261201c_record/SHA256SUMS` (sha256 `f6b06014…`). The 400 Hz captures (about 12 GB) are not in the repo. |
