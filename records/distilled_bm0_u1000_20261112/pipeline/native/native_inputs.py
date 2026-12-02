"""Turn a native collection run's actor_inputs.npz into a delay_predictor.py collection.

The native trainer's --collect-actor-inputs (src/locomotion/scripts/train.py) runs the starting
checkpoint without learning, under the fitted dynamics it was given, and writes every input its
actor read: ``inputs[t, n]`` (controls x robots x 278) and ``starts[t, n]`` (the first control of an
episode). This file cuts each robot's stream into its episodes and writes OUT/inputs.npz and
OUT/collect.json in the layout scripts/delay_predictor.py ``collect`` writes, so its ``merge`` and
``train`` steps run unchanged. Each episode is its own "case" (``native:rollout__s<seed>_r<robot>_e<k>``),
so the held-out folds are by episode; ``cases`` is one constant name so collections of one checkpoint
merge. Episodes shorter than three controls hold no training pair and are dropped.

Differences from the surrogate collection, recorded in collect.json: the rollouts are the training
task's commands with the trainer's exploration deviation, not the evaluator's 61 cases with the
actor's mean; the dynamics are the native simulator's fitted draws.

Usage: python native_inputs.py OUT RUN_DIR NAME
  RUN_DIR  the native run folder (holds actor_inputs.npz and state.json)
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

WIDTH = 278


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episodes(inputs, starts):
    """(robot, start, stop) of every episode, robot by robot, in time order."""
    out = []
    controls, robots = starts.shape
    for robot in range(robots):
        marks = list(np.flatnonzero(starts[:, robot])) + [controls]
        if marks[0] != 0:
            marks = [0] + marks
        out += [(robot, a, b) for a, b in zip(marks[:-1], marks[1:]) if b > a]
    return out


def convert(out, run, name):
    run, out = Path(run), Path(out)
    state = json.loads((run / "state.json").read_text())
    identity = state["identity"]
    recorded = state.get("actor_inputs") or {}
    if recorded.get("sha256") != sha256(run / "actor_inputs.npz"):
        raise SystemExit("actor_inputs.npz differs from the hash its run recorded")
    data = np.load(run / "actor_inputs.npz")
    inputs, starts = data["inputs"], data["starts"].astype(bool)
    if inputs.ndim != 3 or inputs.shape[2] != WIDTH or starts.shape != inputs.shape[:2]:
        raise SystemExit(f"unexpected shapes {inputs.shape} / {starts.shape}")
    seed = int(identity["seed"])
    rows, episode, step, case = [], [], [], []
    kept = 0
    for robot, a, b in episodes(inputs, starts):
        if b - a < 3:
            continue
        rows.append(inputs[a:b, robot])
        episode.append(np.full(b - a, kept))
        step.append(np.arange(b - a))
        case.append(f"native:rollout__s{seed}_r{robot:03d}_e{kept:05d}")
        kept += 1
    lengths = [len(block) for block in rows]
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "inputs.npz",
        inputs=np.concatenate(rows).astype(np.float32),
        episode=np.concatenate(episode),
        step=np.concatenate(step),
    )
    start = identity["initialized_from"]
    randomization = identity.get("dynamics_randomization")
    record = {
        "label": "policy inputs on the native fitted simulator; data for the delay predictor",
        "name": name,
        "checkpoint": start.get("checkpoint_path", ""),
        "checkpoint_sha256": start["checkpoint_sha256"],
        "seed": seed,
        "simulator": "native fitted ("
        + ("canonical" if randomization is None else "fitted ranges drawn per episode")
        + "; training-task rollouts with the trainer's exploration deviation)",
        "excluded_cases": [],
        "cases": ["native:rollout"],
        "episode_case": case,
        "episodes": kept,
        "rows": int(sum(lengths)),
        "controls_per_episode": lengths,
        "steps_contiguous": True,
        "scorer_pass": {},
        "ended_early": 0,
        "native_run": str(run),
        "native_actor_inputs_sha256": recorded["sha256"],
        "native_source_freeze_sha256": state.get("runtime_binding", {}).get("runtime_tree_sha256"),
        "dropped_short_episodes": len(episodes(inputs, starts)) - kept,
        "ranges": randomization,
        "body": identity.get("body"),
    }
    record["inputs_sha256"] = sha256(out / "inputs.npz")
    (out / "collect.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"CONVERTED {name}: {record['rows']} inputs in {kept} episodes", flush=True)
    return record


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    convert(*sys.argv[1:])
