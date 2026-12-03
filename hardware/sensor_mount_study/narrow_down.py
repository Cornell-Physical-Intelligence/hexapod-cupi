"""Narrow the sensor layout on a given CAD: one depth camera, or two ordinary cameras as a stereo pair, plus the lidar.

Usage: python narrow_down.py <model.urdf> <stance.json> <out_dir>
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mount_study as ms  # noqa: E402
from hexmodel import Model  # noqa: E402

SPARE = 0.05  # required spare minimum depth with a 6 cm rock under the foothold (m)
HEIGHTS = [round(h, 2) for h in np.arange(0.16, 0.301, 0.02)]
DEPTH_CAMERAS = {
    "Orbbec Gemini 336": dict(
        h=90, v=65, minz=0.10, base=0.050, projector=True, sealed="dust only", grams=99
    ),
    "Orbbec Gemini 336L": dict(
        h=90, v=65, minz=0.17, base=0.095, projector=True, sealed="IP65", grams=135
    ),
    "Orbbec Gemini 345Lg": dict(
        h=104, v=87, minz=0.19, base=0.088, projector=True, sealed="IP67", grams=223
    ),
    "Orbbec Gemini 305": dict(
        h=88, v=65, minz=0.07, base=0.018, projector=False, sealed="none stated", grams=68
    ),
    "RealSense D405": dict(
        h=87, v=58, minz=0.07, base=0.018, projector=False, sealed="none", grams=60
    ),
    "RealSense D435i": dict(
        h=87, v=58, minz=0.195, base=0.050, projector=True, sealed="none", grams=75
    ),
    "Luxonis OAK-D Pro W": dict(
        h=127, v=79.5, minz=0.20, base=0.075, projector=True, sealed="none", grams=None
    ),
    "RealSense D455": dict(
        h=87, v=58, minz=0.35, base=0.095, projector=True, sealed="none", grams=116
    ),
}
# Two ordinary cameras as a stereo pair. Matching searches 20 % of the image width, so the closest measurable depth is
# 2.5 x baseline / tan(HFOV / 2). Noise uses a 960 px wide rectified image and 0.25 px matching error.
STEREO_HFOV = (90, 100, 110, 120, 130, 140)
STEREO_BASE = (0.03, 0.04, 0.05, 0.06, 0.08, 0.10)
SEARCH_SHARE, WIDTH_PX, MATCH_PX = 0.20, 960, 0.25


def vfov(h):  # 16:10 imager behind a rectified view
    return min(float(np.degrees(2 * np.arctan(np.tan(np.radians(h / 2)) * 0.625))), 100.0)


def stereo_cam(hf, base):
    t = np.tan(np.radians(hf / 2))
    return dict(
        h=hf, v=vfov(hf), base=base, minz=base / (2 * SEARCH_SHARE * t), focal_px=WIDTH_PX / (2 * t)
    )


def main():
    urdf, stance, out_dir = sys.argv[1:4]
    m = Model(urdf_path=urdf, stance_path=stance)
    poses = ms.build_poses(m)
    feet0 = {
        leg: ms.to_study(np.array(f), m.root_height)
        for leg, f in zip(m.LEGS, m.stance["neutral_feet_body_m"])
    }
    deck_top = float(np.percentile(poses[0]["by_link"]["body"][:, 2], 99.5))
    rig = [(0.0, ms.NOSE_FWD, 0)]
    buffers = {
        (0.0, ms.NOSE_FWD, h): ms.camera_buffers(np.array([0.0, ms.NOSE_FWD, h]), poses)
        for h in HEIGHTS
    }

    def sweep(cam, h):
        return [
            dict(pitch=p, **ms.evaluate(rig, h, cam, p, poses, feet0, buffers)[0])
            for p in ms.PITCHES
        ]

    def choose(cam):
        """Lowest lens height with the required spare; at that height, the pitch that sees farthest while keeping it."""
        for h in HEIGHTS:
            ok = [r for r in sweep(cam, h) if r["usable_minz_6cm"] - cam["minz"] >= SPARE]
            if ok:
                b = max(ok, key=lambda r: (r["far_m"] or 0, r["usable_minz_6cm"]))
                return dict(
                    height=h,
                    pitch=b["pitch"],
                    spare_rock=b["usable_minz_6cm"] - cam["minz"],
                    spare_flat=b["usable_minz_0cm"] - cam["minz"],
                    near=b["near_m"],
                    far=b["far_m"],
                    feet=b["foot_seen_frac"],
                    patch_z=b["usable_minz_6cm"],
                    pitches=[ok[0]["pitch"], ok[-1]["pitch"]],
                    mid_blind=b["mid_blind_m"],
                    rear_blind=b["rear_blind_m"],
                )
        return None

    out = dict(
        model=os.path.basename(urdf),
        deck_top_m=deck_top,
        spare_required_m=SPARE,
        depth=[],
        stereo=[],
        lidar=[],
    )
    print(
        f"model {out['model']}: deck top {deck_top:.3f} m above ground; required spare with a 6 cm rock: {SPARE * 100:.0f} cm\n"
    )
    print("A. ONE DEPTH CAMERA on the nose centreline: lowest lens height that keeps the spare")
    for name, cam in DEPTH_CAMERAS.items():
        c = choose(cam)
        out["depth"].append(dict(name=name, **{k: v for k, v in cam.items()}, pick=c))
        if c:
            print(
                f"   {name:22s} lens {c['height']:.2f} m, {c['pitch']:2d} deg down (works {c['pitches'][0]}-{c['pitches'][1]}), spare {c['spare_flat'] * 100:+.1f} flat / {c['spare_rock'] * 100:+.1f} rock, "
                f"sees {c['near']:.2f}-{c['far']:.2f} m, feet {c['feet']:.1f}, projector {cam['projector']}, {cam['sealed']}"
            )
        else:
            print(
                f"   {name:22s} never keeps {SPARE * 100:.0f} cm of spare up to a 0.30 m lens height"
            )

    print(
        "\nB. TWO ORDINARY CAMERAS AS A STEREO PAIR: lowest lens height per design ('-' = not by 0.30 m), then depth noise at the foothold / at 1 m (mm)"
    )
    print("   baseline (mm):        " + "".join(f"{int(b * 1000):>16d}" for b in STEREO_BASE))
    best = None
    for hf in STEREO_HFOV:
        cells = []
        for base in STEREO_BASE:
            cam = stereo_cam(hf, base)
            c = choose(cam)
            if c:
                n_patch = 1e3 * c["patch_z"] ** 2 * MATCH_PX / (cam["focal_px"] * base)
                n_1m = 1e3 * MATCH_PX / (cam["focal_px"] * base)
                cells.append(f"{c['height']:.2f} {n_patch:4.1f}/{n_1m:4.1f}")
                rec = dict(
                    hfov=hf,
                    base=base,
                    minz=cam["minz"],
                    focal_px=cam["focal_px"],
                    noise_patch_mm=n_patch,
                    noise_1m_mm=n_1m,
                    **c,
                )
                out["stereo"].append(rec)
                key = (c["height"], n_1m)
                if best is None or key < best[0]:
                    best = (key, rec)
            else:
                cells.append("-")
                out["stereo"].append(dict(hfov=hf, base=base, minz=cam["minz"], height=None))
        print(f"   rectified HFOV {hf:3d} deg: " + "".join(f"{c:>16s}" for c in cells))
    b = best[1]
    out["stereo_pick"] = b
    print(
        f"   -> lowest mount, then least noise: HFOV {b['hfov']} deg, baseline {b['base'] * 1000:.0f} mm, closest depth {b['minz']:.3f} m, lens {b['height']:.2f} m, {b['pitch']} deg down, "
        f"spare {b['spare_flat'] * 100:+.1f} / {b['spare_rock'] * 100:+.1f} cm, sees {b['near']:.2f}-{b['far']:.2f} m, feet {b['feet']:.1f}, noise {b['noise_patch_mm']:.1f} mm at the foothold, {b['noise_1m_mm']:.1f} mm at 1 m"
    )

    print("\nC. LIDAR: lowest optical-origin height (m) with nothing on the robot in its view")

    def lowest_clear(fwd, extra):
        lo, hi = 0.18, 0.45
        if ms.lidar_blockage(poses, np.array([0.0, fwd, hi]), extra).mean() > 1e-6:
            return None
        while hi - lo > 0.0051:
            mid = round((lo + hi) / 2, 3)
            if ms.lidar_blockage(poses, np.array([0.0, fwd, mid]), extra).mean() > 1e-6:
                lo = mid
            else:
                hi = mid
        return float(np.ceil(hi * 100 - 1e-6) / 100)

    depth_pick = next(d for d in out["depth"] if d["name"] == "Orbbec Gemini 336")["pick"]
    options = {"one Gemini 336": depth_pick["height"], "stereo pair": b["height"]}
    antennas = {
        "no antenna": None,
        "antenna top 3 cm above the deck": 0.03,
        "6 cm": 0.06,
        "10 cm": 0.10,
    }
    for where, fwd in (("over the Jetson, 0.125 m behind centre", -0.125), ("body centre", 0.0)):
        for oname, cam_h in options.items():
            row = {}
            for aname, ah in antennas.items():
                pts = [ms.box_points(np.array([0.0, ms.NOSE_FWD, cam_h]), (0.10, 0.04, 0.04))]
                if ah:
                    pts.append(
                        ms.box_points(
                            np.array([0.0, 0.125, deck_top + ah / 2]), (0.12, 0.12, ah), seed=3
                        )
                    )
                row[aname] = lowest_clear(fwd, np.concatenate(pts))
            out["lidar"].append(
                dict(where=where, fwd=fwd, camera=oname, camera_height=cam_h, clear=row)
            )
            print(
                f"   lidar {where}; {oname} at {cam_h:.2f} m: "
                + ", ".join(f"{k}: {v}" for k, v in row.items())
            )
    json.dump(out, open(os.path.join(out_dir, "narrow_down.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
