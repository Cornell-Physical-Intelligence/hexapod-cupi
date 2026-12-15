"""Record a native video of an omniwalk checkpoint walking over the terrain v2.2 course. Diagnostic only.

The omniwalk runtime builds a flat floor, and the terrain v2.2 generator belongs to this retained experiment, which
maintained packages may not import. This tool therefore runs in two steps that exchange a file:

``course`` builds the terrain v2.2 course with Isaac Lab's ``TerrainGenerator`` and writes ``course.npz``
(vertices, faces and the spawn origin of each tile) and ``course.json`` (seed, column types and hashes). Run it in
the Isaac Lab container with this checkout's ``src`` on ``PYTHONPATH``:

  PYTHONPATH=<repo>/src ./isaaclab.sh -p <repo>/src/locomotion/hexapod/tools/terrain_video.py \\
      course --output <dir> --seed 0 --headless

``record`` runs the unchanged evaluate path of ``locomotion.scripts.play`` (validation, identity, checkpoint
binding, compatibility receipt, scene checks and actor loading) with one substitution: the recorded two-triangle
floor mesh becomes the course, translated and rotated so the chosen tile's spawn point sits at the robot's reset
origin and higher levels lie ahead of the robot (body forward is world -y). The same floor material, collider
approximation and contact view apply. The robot then holds one command for a fixed time through ``run_batch``, which
records the 400 Hz capture, ground-contact force and motor torque (``force_metrics.json``) and the video. Run it from
outside the frozen source, with that source's ``src`` on ``PYTHONPATH``, so the runtime manifest stays unchanged:

  PYTHONPATH=<attempt>/source/src python <repo>/src/locomotion/hexapod/tools/terrain_video.py \\
      record --course <dir> --course-sha256 <sha> --start stairs_inv:3 -- <locomotion.scripts.play arguments>

The accepted controller loads natively only on the runtime its compatibility receipt binds
(``configs/approved_code_version.json``), so ``<attempt>`` is a frozen copy of that commit.

Limits. The result is not judged: the walking requirements declare flat ground. The fall rule of the runtime is an
absolute root height of 0.045 m, so a descent of more than about 36 mm below the spawn platform ends the trial
(for example walking off the top of the ``stairs`` or ``slope`` tiles); the trial keeps its prefix and video. The
capture's clearance values (``minimum_non_toe_floor_m``, ``minimum_plate_height_m``) measure height above z = 0, not
above the course. The run's identity names the recorded floor; ``state.json`` adds the course under
``terrain_video``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA = "hexapod_terrain_course_v1"
RECORD_SCHEMA = "hexapod_terrain_video_v1"
COURSE_FILE, RECORD_FILE = "course.npz", "course.json"
CONTROL_DT_S = 0.02
EVALUATION_EPISODE_S = 60.0
ORIGIN_TOLERANCE_M = 1e-6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def parse_start(text, column_types, levels):
    """Return (column, level) of ``TYPE:LEVEL``, using the first column of that type."""
    name, _, level = text.partition(":")
    if name not in column_types or not level.isdigit() or not 0 <= int(level) < levels:
        raise ValueError(
            f"Start must be TYPE:LEVEL with TYPE in {sorted(set(column_types))} and LEVEL in 0..{levels - 1}"
        )
    return column_types.index(name), int(level)


def place_course(vertices, origin):
    """Move ``origin`` to (0, 0, 0) and rotate -90 degrees about z, so +x (higher levels) becomes -y (body forward)."""
    v = np.asarray(vertices, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    return np.stack((v[:, 1], -v[:, 0], v[:, 2]), axis=1)


def hold_case(name, command, seconds):
    """One fixed-command trial in the shape both the certified and the current ``run_batch`` accept."""
    controls = round(seconds / CONTROL_DT_S)
    if not 1 <= controls or controls * CONTROL_DT_S >= EVALUATION_EPISODE_S:
        raise ValueError(f"Hold must be shorter than the {EVALUATION_EPISODE_S:.0f} s evaluation episode")
    if len(command) != 3 or not all(math.isfinite(x) for x in command):
        raise ValueError("Command needs three finite values")
    return {"case_id": name, "profile": "terrain_hold", "controls": controls, "command": list(command)}


def load_course(directory, expected_sha256):
    """Read the course and check its bytes against the declared hash and the course record."""
    directory = Path(directory)
    record = json.loads((directory / RECORD_FILE).read_text())
    digest = sha(directory / COURSE_FILE)
    if record.get("schema") != SCHEMA or digest != expected_sha256 or record.get("course_sha256") != digest:
        raise ValueError("Terrain course bytes or record differ from the declared hash")
    with np.load(directory / COURSE_FILE, allow_pickle=False) as data:
        course = {name: data[name] for name in ("vertices", "faces", "origins")}
    rows, cols = record["levels"], len(record["column_types"])
    if course["origins"].shape != (rows, cols, 3) or course["faces"].ndim != 2 or course["faces"].shape[1] != 3:
        raise ValueError("Terrain course arrays differ from the course record")
    if not np.isfinite(course["vertices"]).all() or not np.isfinite(course["origins"]).all():
        raise ValueError("Terrain course contains a nonfinite value")
    return record, course


def build_course(argv):
    """Write the terrain v2.2 course and its record."""
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Write the terrain v2.2 course for record.", allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    try:
        from isaaclab.terrains import TerrainGenerator

        import locomotion.hexapod.terrain.terrains_cfg as terrains

        cfg = terrains.make_hexapod_terrains_cfg()
        cfg.seed = args.seed
        # Some height-field terrains draw from the global NumPy generator.
        np.random.seed(args.seed)
        generator = TerrainGenerator(cfg=cfg, device="cpu")
        mesh = generator.terrain_mesh
        np.savez_compressed(
            args.output / COURSE_FILE,
            vertices=np.asarray(mesh.vertices, dtype=np.float64),
            faces=np.asarray(mesh.faces, dtype=np.int64),
            origins=np.asarray(generator.terrain_origins, dtype=np.float64),
        )
        record = {
            "schema": SCHEMA,
            "terrain": "terrain v2.2",
            "seed": args.seed,
            "levels": cfg.num_rows,
            "column_types": terrains.terrain_type_names(cfg),
            "tile_size_m": list(cfg.size),
            "course_border_m": cfg.border_width,
            "step_cap_m": terrains.STEP_CAP,
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
            "terrains_cfg_sha256": sha(terrains.__file__),
            "tool_sha256": sha(__file__),
            "course_sha256": sha(args.output / COURSE_FILE),
            "use": "diagnostic only; no requirement set declares this ground",
        }
        save(args.output / RECORD_FILE, record)
        print(json.dumps({"course": str(args.output), "course_sha256": record["course_sha256"]}), flush=True)
    finally:
        app.close()
    return 0


def record_video(argv):
    """Run the evaluate path on the placed course and record one held command with video and loads."""
    parser = argparse.ArgumentParser(description="Record a policy on the terrain course.", allow_abbrev=False)
    parser.add_argument("--course", type=Path, required=True)
    parser.add_argument("--course-sha256", required=True)
    parser.add_argument("--start", required=True, help="TYPE:LEVEL, for example stairs_inv:3")
    parser.add_argument("--forward", type=float, default=0.05, help="Forward command [m/s]")
    parser.add_argument("--left", type=float, default=0.0, help="Left command [m/s]")
    parser.add_argument("--yaw", type=float, default=0.0, help="Yaw-rate command [rad/s]")
    parser.add_argument("--seconds", type=float, default=50.0, help="Hold duration [s], under 60")
    if "--" not in argv:
        raise SystemExit("Pass the locomotion.scripts.play arguments after --")
    split = argv.index("--")
    options = parser.parse_args(argv[:split])
    course_record, course = load_course(options.course, options.course_sha256)
    column, level = parse_start(options.start, course_record["column_types"], course_record["levels"])
    origin = course["origins"][level, column]
    vertices = place_course(course["vertices"], origin)
    name = f"terrain_{course_record['column_types'][column]}_level{level}"
    case = hold_case(name, (options.forward, options.left, options.yaw), options.seconds)

    from locomotion.scripts import cli, play

    # Isaac Lab's AppLauncher.add_app_launcher_args calls parse_known_args() on sys.argv, which still holds this
    # tool's own options; give it the play command line alone.
    sys.argv = [sys.argv[0], *argv[split + 1 :]]
    args = play.parse_args(argv[split + 1 :])
    declaration = {
        "schema": RECORD_SCHEMA,
        "diagnostic_only": True,
        "judged": False,
        "course_sha256": options.course_sha256,
        "course_record": course_record,
        "start": {"type": course_record["column_types"][column], "level": level, "column": column},
        "tile_origin_m": origin.tolist(),
        "placement": "course translated by -tile_origin, then rotated -90 deg about z; higher levels ahead (-y)",
        "case": case,
        "tool_sha256": sha(__file__),
        "fall_height_rule": "runtime absolute root height 0.045 m",
        "clearance_reference": "z = 0, the spawn platform; not the course surface",
    }
    stock_create_env = cli.create_env

    def create_env(args, cfg, metadata):
        import isaaclab.terrains.utils as terrain_utils
        import trimesh

        if cfg.floor != "isaaclab_mesh" or cfg.num_envs != 1:
            raise ValueError("The course replaces the recorded mesh floor of a single-robot evaluation")
        stock_floor, used = terrain_utils.create_prim_from_mesh, []

        def course_floor(prim_path, mesh, **kwargs):
            if prim_path == "/Ground" and not used:
                used.append(len(mesh.faces))
                mesh = trimesh.Trimesh(vertices=vertices, faces=course["faces"], process=False)
            return stock_floor(prim_path, mesh, **kwargs)

        terrain_utils.create_prim_from_mesh = course_floor
        try:
            env = stock_create_env(args, cfg, metadata)
        finally:
            terrain_utils.create_prim_from_mesh = stock_floor
        if used != [2]:
            raise RuntimeError("The environment did not build its recorded floor through the stock mesh utility")
        if float(env.origins[0].abs().max()) > ORIGIN_TOLERANCE_M:
            raise RuntimeError("The single robot's reset origin is not the course spawn point")
        dress_scene(env, vertices)
        return env

    def body(env, session):
        from locomotion.amp.features import extract_features
        from locomotion.evaluation.camera import NativePolicyCamera
        from locomotion.evaluation.runner import run_batch

        state = session.state
        state["terrain_video"] = declaration
        config = cli.learner_config(args, session.identity, state)
        policy = play.evaluation_policy(
            env, args, config, session.identity, session.checkpoint_record, session.compatibility
        )
        env.render = NativePolicyCamera(env)
        remaining = max(0.001, args.max_wall_seconds - (time.monotonic() - session.started))
        report = run_batch(
            env,
            policy,
            [case],
            args.output / "terrain",
            args.geometry_extrema,
            checkpoint_sha256=args.checkpoint_sha256,
            source_sha256=declaration["tool_sha256"],
            seed=args.seed,
            video_case_id=case["case_id"],
            progress=cli.print_progress,
            max_wall_seconds=remaining,
            motion_features=extract_features,
        )
        root = env.current["root"][0].cpu().tolist()
        state["terrain_video"]["result"] = {
            "controls": report["controls"],
            "requested_controls": case["controls"],
            "failure": report["failure"],
            "failure_kind": report["failure_kind"],
            "video_frames": report["video_frames"],
            "final_root_xyz_m": root[:3],
            "forward_progress_m": -root[1],
            "force_metrics": report.get("force_metrics"),
        }
        save(args.output / "terrain_video.json", state["terrain_video"])

    cli.create_env = create_env
    try:
        return cli.run(args, "evaluate", body)
    finally:
        cli.create_env = stock_create_env


def dress_scene(env, vertices):
    """Visual-only changes: hide the flat meter grid, shade the course by height and add a low sun for edges."""
    from pxr import Gf, UsdGeom, UsdLux, Vt

    stage = env.sim.stage
    grid = stage.GetPrimAtPath("/PolicyVideoGrid")
    if grid.IsValid():
        UsdGeom.Imageable(grid).MakeInvisible()
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Ground/mesh"))
    z = vertices[:, 2]
    near = np.abs(vertices[:, :2]).max(axis=1) < 6.0
    low, high = (np.percentile(z[near], (1, 99)) if near.any() else (z.min(), z.max()))
    t = np.clip((z - low) / max(high - low, 1e-6), 0.0, 1.0)[:, None]
    colors = (1 - t) * np.array([0.16, 0.20, 0.26]) + t * np.array([0.78, 0.70, 0.52])
    color = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
    color.Set(Vt.Vec3fArray.FromNumpy(colors.astype(np.float32)))
    sun = UsdLux.DistantLight.Define(stage, "/TerrainVideoSun")
    sun.CreateIntensityAttr(2500.0)
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(55.0, 0.0, 35.0))
    save(
        env.output / "terrain_video_scene.json",
        {"grid_hidden": grid.IsValid(), "course_colour": "height", "sun": True, "robot_physics_changed": False},
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("course", "record"):
        raise SystemExit("Usage: terrain_video.py {course,record} ...")
    return (build_course if argv[0] == "course" else record_video)(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
