"""Checks on the sensor head against the robot CAD: what the camera sees, what blocks the lidar, and clearances.

Usage: python check_head.py <candidate.urdf> <stance.json> <sensor_head out dir> <dir with mount_study.py> <vendor_cad dir>
The head sits at the +Y end of the body, so the study runs with +Y as the walking direction (the robot is symmetric end to end).
"""

import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, sys.argv[4])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mount_study as ms  # noqa: E402
from gait_plus_y import live_fraction, poses_toward_plus_y, sample  # noqa: E402
from hexmodel import Model, load_stl  # noqa: E402

PARTS = ("plate", "lidar", "camera", "screws", "cable_metal", "cable_livox", "cable_usb")
EL = np.arange(-7, 52.01, 0.5)  # the elevations lidar_blockage samples


def camera_view(label, poses, feet0, cam, lens, pitch):
    h = float(lens[2])
    buf = ms.camera_buffers(lens, poses)
    row, _ = ms.evaluate(
        [(0.0, float(lens[1]), 0)], h, cam, pitch, poses, feet0, {(0.0, float(lens[1]), h): buf}
    )
    live = live_fraction(cam, lens, pitch, buf, feet0)
    res = dict(
        front_patch_seen_live=dict(
            flat=round(live[0], 3), relief_3cm=round(live[1], 3), relief_6cm=round(live[2], 3)
        ),
        spare_min_depth_cm=dict(
            flat=round(100 * (row["usable_minz_0cm"] - cam["minz"]), 1),
            relief_3cm=round(100 * (row["usable_minz_3cm"] - cam["minz"]), 1),
            relief_6cm=round(100 * (row["usable_minz_6cm"] - cam["minz"]), 1),
        ),
        near_m=round(row["near_m"], 3),
        far_m=round(row["far_m"], 3),
        seen_before_landing=dict(
            front=row["front_cov"], middle=row["mid_cov"], rear=row["rear_cov"]
        ),
        walked_blind_m=dict(
            front=row["front_blind_m"], middle=row["mid_blind_m"], rear=row["rear_blind_m"]
        ),
    )
    print("camera,", label, json.dumps(res))
    return res


def blockage_summary(blocked):
    bands = {
        "-7 to -4 deg": (EL < -4),
        "-4 to 0 deg": (EL >= -4) & (EL < 0),
        "0 to +52 deg": (EL >= 0),
    }
    out = dict(
        share_of_view=round(float(blocked.mean()), 4),
        azimuths_touched_of_360=int(blocked.any(1).sum()),
        highest_blocked_elevation_deg=float(EL[np.nonzero(blocked.any(0))[0]].max())
        if blocked.any()
        else None,
        share_by_band={k: round(float(blocked[:, sel].mean()), 4) for k, sel in bands.items()},
    )
    return out


def main():
    urdf, stance, head_dir = sys.argv[1:4]
    info = json.load(open(os.path.join(head_dir, "sensor_head.json")))
    m = Model(urdf_path=urdf, stance_path=stance)
    up = np.array([0, 0, m.root_height])
    head = {
        n: sample(load_stl(os.path.join(head_dir, "render_meshes", n + ".stl")) * 1e-3, 0.001) + up
        for n in PARTS
    }
    print("head sample points:", {k: len(v) for k, v in head.items()})
    poses, feet0 = poses_toward_plus_y(m)
    out = {}

    # ---- camera: the front footholds, with and without the head's own parts in the way -----------------------
    cam = ms.CAMERAS["Gemini 336"]
    lens = np.array([0.0, info["lens"]["y"] / 1000, info["lens"]["above_ground"] / 1000])
    pitch = info["lens"]["pitch_down_deg"]
    others = np.concatenate([head[n] for n in PARTS if n != "camera"])
    out["camera"] = {
        "robot alone": camera_view("robot alone", poses, feet0, cam, lens, pitch),
        "with the head in place": camera_view(
            "with the head",
            [dict(p, points=np.concatenate([p["points"], others])) for p in poses],
            feet0,
            cam,
            lens,
            pitch,
        ),
    }

    # ---- lidar: share of the -7..+52 degree view blocked at any gait sample -----------------------------------
    origin = np.array([0.0, info["lidar_axis_y"] / 1000, info["lidar_origin_above_ground"] / 1000])
    alone = ms.lidar_blockage(poses, origin)
    with_head = ms.lidar_blockage(
        poses, origin, np.concatenate([head[n] for n in PARTS if n not in ("lidar", "cable_metal")])
    )
    highest = {}
    for n in ("camera", "plate", "cable_livox", "cable_usb"):
        d = head[n] - origin
        highest[n] = round(
            float(np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))).max()), 2
        )
    out["lidar"] = dict(
        origin_m=np.round(origin, 4).tolist(),
        robot_alone=blockage_summary(alone),
        with_head=blockage_summary(with_head),
        added_by_head=round(float((with_head & ~alone).mean()), 4),
        highest_elevation_seen_from_lidar_deg=highest,
    )
    print("lidar:", json.dumps(out["lidar"]))

    # ---- clearances to the robot while it walks, and over the full hip swing -----------------------------------
    trees = {n: cKDTree(head[n]) for n in ("camera", "lidar", "plate", "screws")}
    gait = {n: 1e9 for n in trees}
    for p in poses:
        legs = np.concatenate([v for k, v in p["by_link"].items() if k != "body"])
        for n, t in trees.items():
            gait[n] = min(gait[n], float(t.query(legs)[0].min()))
    body = poses[0]["by_link"]["body"]
    lim = {
        j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
        for j in ET.parse(urdf).getroot().findall("joint")
        if j.find("limit") is not None
    }
    sweep = {n: (1e9, None) for n in trees}
    for leg in m.LEGS:
        yaw, femur, tibia = m.leg_joints(leg)
        for a in np.linspace(*lim[yaw], 13):
            for lift in (0.0, np.radians(25)):  # nominal leg, and femur raised
                q = dict(m.q_nominal)
                q[yaw], q[femur] = a, m.q_nominal[femur] - lift
                pts = np.concatenate(
                    [
                        v.astype(np.float64) + up
                        for k, v in m.posed_points(
                            q, 0.002, links=[f"{leg}_coxa", f"{leg}_femur", f"{leg}_tibia"]
                        ).items()
                    ]
                )
                for n, t in trees.items():
                    dmin = float(t.query(pts)[0].min())
                    if dmin < sweep[n][0]:
                        sweep[n] = (
                            dmin,
                            f"{leg} hip at {np.degrees(a):+.0f} deg"
                            + (", femur raised 25 deg" if lift else ""),
                        )
    out["clearance_mm"] = dict(
        to_legs_while_walking={n: round(1e3 * v, 1) for n, v in gait.items()},
        to_legs_over_full_hip_swing={
            n: dict(mm=round(1e3 * v[0], 1), at=v[1]) for n, v in sweep.items()
        },
        camera_to_body=round(1e3 * float(trees["camera"].query(body)[0].min()), 1),
        between_head_parts={
            f"{a} to {b}": round(1e3 * float(cKDTree(head[a]).query(head[b])[0].min()), 1)
            for a, b in (
                ("cable_livox", "plate"),
                ("cable_usb", "plate"),
                ("cable_usb", "cable_livox"),
                ("cable_usb", "camera"),
            )
        },
    )
    print("clearances:", json.dumps(out["clearance_mm"]))
    json.dump(out, open(os.path.join(head_dir, "check_head.json"), "w"), indent=1)

    # ---- solid interference between the plate, the sensors and the screws -----------------------------------
    import cadquery as cq
    import sensor_head as sh

    plate = sh.build_plate()
    lidar = sh.place_lidar(
        cq.importers.importStep(os.path.join(sys.argv[5], "livox_mid-360-asm.stp"))
    )
    camera, _ = sh.place_camera(
        cq.importers.importStep(os.path.join(sys.argv[5], "orbbec_gemini-336_asm_v2.0.stp"))
    )
    mount_screws, small_screws = sh.hardware()
    overlaps = {}
    for a_name, a, b_name, b in (
        ("plate", plate, "lidar", lidar),
        ("plate", plate, "camera", camera),
        ("mount screws", mount_screws, "camera", camera),
        ("mount screws", mount_screws, "lidar", lidar),
        ("lidar", lidar, "camera", camera),
    ):
        try:
            vol = round(a.intersect(b).val().Volume(), 3)
        except Exception as e:
            vol = f"boolean failed: {e}"
        overlaps[f"{a_name} and {b_name}"] = vol
        print(f"{a_name} and {b_name} overlap volume (mm3): {vol}")
    out["overlap_volume_mm3"] = overlaps
    json.dump(out, open(os.path.join(head_dir, "check_head.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
