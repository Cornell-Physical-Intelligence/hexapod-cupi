"""Single-camera and custom-stereo options, and lidar position, on the approved hexapod CAD.

Usage: python single_camera_study.py <robot_dir> <out_dir>
"""

from __future__ import annotations

import json
import os
import sys

import mount_study as ms
import numpy as np
from hexmodel import Model

HEIGHTS = (0.16, 0.18, 0.20, 0.22, 0.24)
HFOVS = (90, 100, 110, 120, 130, 140)
BASELINES = (0.02, 0.05, 0.075)
NAMED = {  # single-device candidates; min depth is the figure for the resolution named in the README
    "Luxonis OAK-D Pro W (640x400)": dict(h=127, v=79.5, minz=0.13, base=0.075),
    "Luxonis OAK-D Pro W (1280x800)": dict(h=127, v=79.5, minz=0.25, base=0.075),
    "RealSense D585 Pro (ships 2027)": dict(h=120, v=100, minz=0.15, base=0.05),
    "Gemini 345Lg": dict(h=104, v=87, minz=0.19, base=0.088),
    "Gemini 336": dict(h=90, v=65, minz=0.10, base=0.05),
}


def vfov(h):  # 16:10 imager behind a rectilinear (rectified) view
    return min(float(np.degrees(2 * np.arctan(np.tan(np.radians(h / 2)) * 0.625))), 100.0)


def main():
    robot_dir, out_dir = sys.argv[1], sys.argv[2]
    m = Model(robot_dir)
    poses = ms.build_poses(m)
    feet0 = {
        leg: ms.to_study(np.array(f), m.root_height)
        for leg, f in zip(m.LEGS, m.stance["neutral_feet_body_m"])
    }
    rig = [(0.0, ms.NOSE_FWD, 0)]
    buffers = {
        (0.0, ms.NOSE_FWD, h): ms.camera_buffers(np.array([0.0, ms.NOSE_FWD, h]), poses)
        for h in HEIGHTS
    }

    def best(cam, h, key="usable_minz_6cm"):
        rows = [
            dict(pitch=p, **ms.evaluate(rig, h, cam, p, poses, feet0, buffers)[0])
            for p in ms.PITCHES
        ]
        return rows

    out = dict(grid=[], named=[], lidar=[])
    print(
        "A. One camera on the nose centreline: largest workable min depth (m) with a 6 cm rock, by lens height and horizontal view"
    )
    for base in BASELINES:
        print(
            f"   baseline {base * 1000:.0f} mm        "
            + "  ".join(f"{h:>5.2f}" for h in HEIGHTS)
            + "   <- lens height (m)"
        )
        for hf in HFOVS:
            cam = dict(h=hf, v=vfov(hf), minz=0.0, base=base)
            vals = []
            for h in HEIGHTS:
                rows = best(cam, h)
                vals.append(max(r["usable_minz_6cm"] for r in rows))
                out["grid"].append(
                    dict(
                        base=base,
                        hfov=hf,
                        vfov=cam["v"],
                        height=h,
                        usable_6cm=vals[-1],
                        usable_flat=max(r["usable_minz_0cm"] for r in rows),
                    )
                )
            print(
                f"   HFOV {hf:3d} (V {cam['v']:5.1f})  "
                + "  ".join(f"{v:5.3f}" if v > 0 else "    -" for v in vals)
            )
    print(
        "\nB. Named single cameras: margin over their min depth with a 6 cm rock (cm), pitch, view ahead of lens (m), feet seen"
    )
    for name, cam in NAMED.items():
        for h in HEIGHTS:
            rows = best(cam, h)
            ok = [r for r in rows if r["usable_minz_6cm"] >= cam["minz"]]
            if not ok:
                b = max(rows, key=lambda r: r["usable_minz_6cm"])
                print(
                    f"   {name:34s} h {h:.2f}: does not hold with a rock (flat margin {100 * (max(r['usable_minz_0cm'] for r in rows) - cam['minz']):+.0f} cm)"
                )
                out["named"].append(
                    dict(
                        name=name,
                        height=h,
                        ok=False,
                        margin_flat=max(r["usable_minz_0cm"] for r in rows) - cam["minz"],
                    )
                )
                continue
            b = max(
                ok,
                key=lambda r: (
                    round(min(r["usable_minz_6cm"] - cam["minz"], 0.06), 2),
                    r["far_m"] or 0,
                ),
            )
            print(
                f"   {name:34s} h {h:.2f}: margin {100 * (b['usable_minz_6cm'] - cam['minz']):+5.1f} (flat {100 * (b['usable_minz_0cm'] - cam['minz']):+5.1f}) pitch {b['pitch']:2d} "
                f"view {b['near_m']:.2f}-{b['far_m']:.2f} feet {b['foot_seen_frac']:.1f} OK pitches {ok[0]['pitch']}-{ok[-1]['pitch']}"
            )
            out["named"].append(
                dict(
                    name=name,
                    height=h,
                    ok=True,
                    pitch=b["pitch"],
                    margin_rock=b["usable_minz_6cm"] - cam["minz"],
                    margin_flat=b["usable_minz_0cm"] - cam["minz"],
                    near=b["near_m"],
                    far=b["far_m"],
                    feet=b["foot_seen_frac"],
                    ok_pitches=[ok[0]["pitch"], ok[-1]["pitch"]],
                )
            )
    print(
        "\nC. Lidar optical origin: lowest height (m) with a fully clear field of view, by position along the centreline"
    )
    print("   (robot alone | with one camera body at the nose, lens 0.20 m | with one at 0.24 m)")
    for fwd in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15):
        res = []
        for cam_h in (None, 0.20, 0.24):
            extra = (
                None
                if cam_h is None
                else ms.box_points(np.array([0.0, ms.NOSE_FWD, cam_h]), (0.124, 0.029, 0.044))
            )
            clear = None
            for ho in np.arange(0.20, 0.361, 0.01):
                if ms.lidar_blockage(poses, np.array([0.0, fwd, ho]), extra).mean() < 1e-6:
                    clear = round(float(ho), 2)
                    break
            res.append(clear)
        out["lidar"].append(dict(fwd=fwd, robot=res[0], cam020=res[1], cam024=res[2]))
        print(f"   lidar {fwd:+.2f} m from centre: {res[0]} | {res[1]} | {res[2]}")
    json.dump(out, open(os.path.join(out_dir, "single_camera.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
