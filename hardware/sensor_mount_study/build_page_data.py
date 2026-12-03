"""Build the study page: collect its numbers and map masks, shrink the two renders, and fill the template.

Usage: python build_page_data.py <model.urdf> <stance.json> <sensor_mount_study out dir> <sensor_head dir> <page dir>
Run narrow_down.py here and sensor_head.py, build_all.py, check_head.py, low_profile_study.py and render_head.py in sensor_head first.
Writes data.json, hero.jpg, side.jpg, detail.jpg and foothold-camera-study.html into <page dir>.
The page shows the robot walking Jetson end first (+Y), which is the front the team set on 22 November 2026.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, sys.argv[4])
import mount_study as ms  # noqa: E402
from gait_plus_y import live_fraction, poses_toward_plus_y, sample  # noqa: E402
from hexmodel import Model, load_stl  # noqa: E402

X_HALF, Y_LO, Y_HI, UP = 0.5, -0.42, 1.25, 3
NOSE = 0.245  # lens position of the first version, 20 mm ahead of the body's front face
SWEEP_PITCHES = (25, 35, 45, 55)


def mask_png(mask: np.ndarray) -> str:
    """Boolean ground mask -> base64 PNG whose alpha is the mask, cropped, forward up."""
    ix = (ms.XS >= -X_HALF - 1e-9) & (ms.XS <= X_HALF + 1e-9)
    iy = (ms.YS >= Y_LO - 1e-9) & (ms.YS <= Y_HI + 1e-9)
    m = mask[np.ix_(iy, ix)][::-1, ::-1]
    m = np.kron(m, np.ones((UP, UP), bool))
    rgba = np.zeros(m.shape + (4,), np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = np.where(m, 255, 0)
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    return base64.b64encode(buf.getvalue()).decode()


def main():
    urdf, stance, study_out, head_dir, page_dir = sys.argv[1:6]
    os.makedirs(page_dir, exist_ok=True)
    head = json.load(open(os.path.join(head_dir, "out", "sensor_head.json")))
    check = json.load(open(os.path.join(head_dir, "out", "check_head.json")))
    positions = json.load(open(os.path.join(head_dir, "out", "low_profile_study.json")))
    cables = json.load(open(os.path.join(head_dir, "out", "cables.json")))
    narrow = json.load(open(os.path.join(study_out, "narrow_down.json")))
    m = Model(urdf_path=urdf, stance_path=stance)
    up = np.array([0, 0, m.root_height])
    deck = head["plate_top_above_ground"] / 1000 - head["plate_top_above_deck"] / 1000
    poses, feet0 = poses_toward_plus_y(m)
    head_pts = np.concatenate(
        [
            sample(
                load_stl(os.path.join(head_dir, "out", "render_meshes", n + ".stl")) * 1e-3, 0.001
            )
            + up
            for n in ("plate", "lidar", "screws", "cable_metal", "cable_livox", "cable_usb")
        ]
    )
    poses_head = [dict(p, points=np.concatenate([p["points"], head_pts])) for p in poses]
    G = np.stack([ms.GX, ms.GY, np.zeros_like(ms.GX)], -1)
    k_left, k_right = (
        ms.K // 2 - 1,
        ms.K - 1,
    )  # each half is drawn one sample before its front foot lands
    left_half = ms.GX >= 0

    def silhouette(k):
        mask = np.zeros(ms.GX.shape, bool)
        p = poses[k]["points"]
        iy = np.clip(((p[:, 1] - ms.YS[0]) / ms.CELL).round().astype(int), 0, len(ms.YS) - 1)
        ix = np.clip(((p[:, 0] - ms.XS[0]) / ms.CELL).round().astype(int), 0, len(ms.XS) - 1)
        mask[iy, ix] = True
        return mask

    sil = mask_png(np.where(left_half, silhouette(k_left), silhouette(k_right)))
    g336 = ms.CAMERAS["Gemini 336"]
    st = next(r for r in narrow["stereo"] if r["hfov"] == 120 and abs(r["base"] - 0.06) < 1e-9)
    stereo = dict(
        h=120,
        v=float(np.degrees(2 * np.arctan(np.tan(np.radians(60)) * 0.625))),
        minz=st["minz"],
        base=0.06,
    )
    built = (
        head["lens"]["y"] / 1000,
        head["lens"]["above_ground"] / 1000,
        head["lens"]["pitch_down_deg"],
    )
    specs = [
        ("This head", g336, built[0], built[1], built[2], "Built", poses_head, None),
        ("Same camera at the nose tip", g336, NOSE, built[1], built[2], None, poses, None),
        ("First version, on 80 mm posts", g336, NOSE, 0.240, 45, None, poses, None),
        (
            "Stereo pair at the nose tip",
            stereo,
            NOSE,
            st["height"],
            st["pitch"],
            None,
            poses,
            [[0.03, NOSE], [-0.03, NOSE]],
        ),
    ]
    panels = []
    for title, cam, fwd, h, pitch, tag, ps, show in specs:
        lens = np.array([0.0, fwd, h])
        buf = ms.camera_buffers(lens, ps)
        row, vis = ms.evaluate([(0.0, fwd, 0)], h, cam, pitch, ps, feet0, {(0.0, fwd, h): buf})
        live = live_fraction(cam, lens, pitch, buf, feet0)
        valid = np.where(left_half, vis[k_left], vis[k_right])
        inside, zc = ms.frustum(G, lens, pitch, cam)
        close = (
            inside
            & (zc < cam["minz"])
            & ~np.where(left_half, buf["occ"][0][k_left], buf["occ"][0][k_right])
            & ~valid
        )
        panels.append(
            dict(
                title=title,
                tag=tag,
                height=h,
                above_deck_mm=round(1e3 * (h - deck), 1),
                fwd=fwd,
                pitch=pitch,
                lenses=show or [[0.0, fwd]],
                live=[round(v, 3) for v in live],
                spare_flat=round(row["usable_minz_0cm"] - cam["minz"], 3)
                if row["usable_minz_0cm"] > 0
                else None,
                near=row["near_m"],
                valid=mask_png(valid),
                close=mask_png(close),
                robot=sil,
            )
        )
        print(
            title,
            {k: v for k, v in panels[-1].items() if k not in ("valid", "close", "robot")},
            flush=True,
        )

    # ---- how low the lens can go: best pitch at each height, set back and at the nose tip ------------------------
    chart = {}
    for key, fwd in (("back", built[0]), ("nose", NOSE)):
        pts = []
        for h in np.round(np.arange(0.160, 0.2601, 0.01), 3):
            lens = np.array([0.0, fwd, float(h)])
            buf = ms.camera_buffers(lens, poses)
            best = max(
                ((live_fraction(g336, lens, p, buf, feet0), p) for p in SWEEP_PITCHES),
                key=lambda t: (t[0][2], t[0][1], t[0][0]),
            )
            pts.append(
                [round(1e3 * (float(h) - deck), 1)] + [round(v, 3) for v in best[0]] + [best[1]]
            )
        chart[key] = pts
        print("chart", key, pts, flush=True)
    chart["built"] = dict(mm=panels[0]["above_deck_mm"], live=panels[0]["live"], pitch=built[2])
    chart["first"] = dict(mm=panels[2]["above_deck_mm"], live=panels[2]["live"], pitch=45)

    # ---- what lowering the lidar costs: the robot's own shadow in its view ----------------------------------------
    origin_y = head["lidar_axis_y"] / 1000
    el = np.arange(-7, 52.01, 0.5)
    lidar = []
    for ho in (head["lidar_origin_above_ground"] / 1000, 0.23, 0.25, 0.27, 0.2905):
        blocked = ms.lidar_blockage(poses, np.array([0.0, origin_y, ho]))
        lidar.append(
            dict(
                h=round(ho, 4),
                above_deck_mm=round(1e3 * (ho - deck)),
                share=round(float(blocked.mean()), 4),
                highest=float(el[np.nonzero(blocked.any(0))[0]].max()) if blocked.any() else None,
            )
        )
        print("lidar", lidar[-1], flush=True)

    td = feet0["lf"] + np.array([0, ms.STRIDE / 2 + ms.STEP, 0])
    keep = (
        "flat_size",
        "plate_mass_g",
        "plate_area_mm2",
        "bends",
        "tab_length",
        "lens",
        "lidar_axis_y",
        "lidar_origin_above_ground",
        "heights_above_deck",
        "heights_above_ground",
        "plate_top_above_deck",
        "camera_housing_mm",
        "side_panel",
        "flange",
        "clearances",
        "rules",
    )
    data = dict(
        panels=panels,
        chart=chart,
        lidar=lidar,
        positions=positions,
        head={k: head[k] for k in keep},
        check=check,
        cables={k: v for k, v in cables.items() if k != "overlap_mm3"},
        foothold=[float(td[0]), float(td[1])],
        patch_r=ms.PATCH_R,
        extent=dict(xh=X_HALF, y0=Y_LO, y1=Y_HI),
        deck=round(deck, 4),
    )
    json.dump(data, open(os.path.join(page_dir, "data.json"), "w"))

    for name, src in (
        ("hero", "render_hero.png"),
        ("side", "render_side.png"),
        ("detail", "render_detail.png"),
    ):
        im = Image.open(os.path.join(head_dir, "out", "renders", src)).convert("RGB")
        im = im.resize((1400, round(1400 * im.height / im.width)), Image.LANCZOS)
        im.save(os.path.join(page_dir, name + ".jpg"), quality=84, optimize=True)
    page = open(os.path.join(HERE, "page_template.html")).read()
    assert page.count("/*__DATA__*/null") == 1
    dst = os.path.join(page_dir, "foothold-camera-study.html")
    open(dst, "w").write(page.replace("/*__DATA__*/null", json.dumps(data)))
    print(
        "wrote",
        dst,
        os.path.getsize(dst) // 1024,
        "KB;",
        {
            n: os.path.getsize(os.path.join(page_dir, n)) // 1024
            for n in ("hero.jpg", "side.jpg", "detail.jpg", "data.json")
        },
    )


if __name__ == "__main__":
    main()
