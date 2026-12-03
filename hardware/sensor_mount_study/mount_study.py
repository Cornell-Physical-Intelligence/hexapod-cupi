"""Foothold-visibility sweep for nose depth cameras, and lidar self-occlusion, on the approved hexapod CAD.

Study frame: x = left, y = forward, z = up, origin on the ground under the body origin.
Method: sample the posed CAD surface at ~1 mm, splat it into an angular range buffer around each sensor,
then test ground cells against that buffer (occlusion), the camera frustum (both stereo imagers) and min depth.

Usage: python mount_study.py <robot_dir> <out_dir> [--selftest]
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from hexmodel import Model

# ---- candidate cameras: depth FOV (deg), min depth along the optical axis (m), stereo baseline (m), body W x H x D (m)
CAMERAS = {
    "Gemini 305": dict(
        h=88, v=65, minz=0.07, base=0.018, grams=68, projector=False, box=(0.042, 0.042, 0.023)
    ),
    "RealSense D405": dict(
        h=87, v=58, minz=0.07, base=0.018, grams=60, projector=False, box=(0.042, 0.042, 0.023)
    ),
    "Gemini 336": dict(
        h=90, v=65, minz=0.10, base=0.050, grams=99, projector=True, box=(0.090, 0.025, 0.031)
    ),
    "Gemini 336L": dict(
        h=90, v=65, minz=0.17, base=0.095, grams=135, projector=True, box=(0.124, 0.029, 0.028)
    ),
    "Gemini 345Lg": dict(
        h=104, v=87, minz=0.19, base=0.088, grams=223, projector=True, box=(0.124, 0.029, 0.044)
    ),
    "RealSense D435i": dict(
        h=87, v=58, minz=0.195, base=0.050, grams=75, projector=True, box=(0.090, 0.025, 0.025)
    ),
    "RealSense D455": dict(
        h=87, v=58, minz=0.35, base=0.095, grams=116, projector=True, box=(0.124, 0.026, 0.029)
    ),
}
NOSE_FWD, BOOM_FWD = 0.245, 0.305  # the front face of the body is 0.225 m ahead of the body origin
HEIGHTS = [round(h, 2) for h in np.arange(0.14, 0.321, 0.02)]
PITCHES = list(range(15, 91, 5))  # degrees below horizontal
PAIR_OFFSET = 0.035  # lateral offset of each camera in a two-camera rig (m)
RIGS = [
    dict(name="single, nose", cams=[(0.0, NOSE_FWD, 0)], heights=HEIGHTS),
    dict(name="single, boom +6 cm", cams=[(0.0, BOOM_FWD, 0)], heights=[0.20, 0.24, 0.28]),
] + [
    dict(
        name=f"pair, yawed ±{y}°",
        cams=[(PAIR_OFFSET, NOSE_FWD, y), (-PAIR_OFFSET, NOSE_FWD, -y)],
        heights=[h for h in HEIGHTS if h <= 0.26],
    )
    for y in (20, 30, 40)
]

# ---- gait used to pose the legs: tripod, stance travel STRIDE per step, K samples per cycle --------------------
STRIDE, LIFT, K = 0.08, 0.03, 8
STEP = 2 * STRIDE / K  # body advance per sample (m)
TRIPOD_A = ("lf", "rm", "lr")  # swings during samples 0..K/2, touches down at K/2
PATCH_R = 0.03  # touchdown patch radius (m)
LOOKBACK = 1.2  # how far back along the walk a patch may have been seen (m)
RELIEF = (
    0.0,
    0.03,
    0.06,
)  # ground raised under the touchdown patch (rock / step / body riding low), m
LIVE_STEPS = 2  # "live" = seen within the last LIVE_STEPS samples (4 cm of travel) before touchdown

# ---- grids -----------------------------------------------------------------------------------------------------
CELL = 0.005
XS = np.arange(-0.6, 0.6 + 1e-9, CELL)
YS = np.arange(-0.5, 1.7 + 1e-9, CELL)
GX, GY = np.meshgrid(XS, YS)  # (ny, nx)
BIN = np.deg2rad(0.4)
NLON, NLAT = 900, 450
SPACING = 0.001


def to_study(p_body: np.ndarray, root_h: float) -> np.ndarray:
    return np.stack([p_body[..., 0], -p_body[..., 1], p_body[..., 2] + root_h], axis=-1)


def gait_pose(m: Model, k: int):
    """Joint angles and toe positions (study frame) at gait sample k."""
    feet = dict(zip(m.LEGS, np.array(m.stance["neutral_feet_body_m"])))
    q, toes = {}, {}
    for leg in m.LEGS:
        kk = k if leg in TRIPOD_A else (k + K // 2) % K
        if kk <= K // 2:
            s = kk / (K // 2)
            fwd, lift = -STRIDE / 2 + STRIDE * s, LIFT * np.sin(np.pi * s)
        else:
            s = (kk - K // 2) / (K // 2)
            fwd, lift = STRIDE / 2 - STRIDE * s, 0.0
        target = feet[leg] + np.array([0.0, -fwd, lift])
        q3, res, ok = m.ik(leg, target)
        if not ok or res > 1e-5:
            raise RuntimeError(
                f"IK failed for {leg} at sample {k}: residual {res:.2e}, within limits {ok}"
            )
        q.update(dict(zip(m.leg_joints(leg), q3)))
        toes[leg] = to_study(target, m.root_height)
    return q, toes


def build_poses(m: Model):
    poses = []
    for k in range(K):
        q, toes = gait_pose(m, k)
        by_link = {
            link: to_study(p.astype(np.float64), m.root_height)
            for link, p in m.posed_points(q, SPACING).items()
        }
        tips = {
            leg: by_link[f"{leg}_tibia"][by_link[f"{leg}_tibia"][:, 2] < toes[leg][2] + 0.03]
            for leg in ("lf", "rf")
        }
        poses.append(
            dict(
                points=np.concatenate(list(by_link.values())), toes=toes, tips=tips, by_link=by_link
            )
        )
    return poses


def _minfilt(a: np.ndarray, hw: int) -> np.ndarray:
    out = a.copy()
    for s in range(1, hw + 1):
        out[:, s:] = np.minimum(out[:, s:], a[:, :-s])
        out[:, :-s] = np.minimum(out[:, :-s], a[:, s:])
    b = out.copy()
    for s in range(1, hw + 1):
        b[s:, :] = np.minimum(b[s:, :], out[:-s, :])
        b[:-s, :] = np.minimum(b[:-s, :], out[s:, :])
    return b


def _bins(d: np.ndarray):
    r = np.linalg.norm(d, axis=-1)
    lat = np.arcsin(np.clip(d[..., 0] / np.maximum(r, 1e-9), -1, 1))
    lon = np.arctan2(-d[..., 2], d[..., 1])
    i = ((lon + np.pi) / BIN).astype(np.int64) % NLON
    j = np.clip(((lat + np.pi / 2) / BIN).astype(np.int64), 0, NLAT - 1)
    return r, lat, j, i


def range_buffer(points: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Nearest robot surface range per direction bin, splatted wide enough that 1 mm samples leave no holes."""
    r, lat, j, i = _bins(points - C)
    need = SPACING / np.maximum(r * np.cos(lat), 1e-4) / BIN  # sample spacing in bins
    zb = np.full((NLAT, NLON), np.inf, np.float32)
    for hw, lo, hi in [
        (1, -1.0, 1.0),
        (2, 1.0, 2.0),
        (4, 2.0, 4.0),
        (8, 4.0, 8.0),
        (16, 8.0, np.inf),
    ]:
        sel = (need > lo) & (need <= hi)
        if sel.any():
            layer = np.full((NLAT, NLON), np.inf, np.float32)
            np.minimum.at(layer, (j[sel], i[sel]), r[sel].astype(np.float32))
            zb = np.minimum(zb, _minfilt(layer, hw))
    return zb


def occluded(zb: np.ndarray, targets: np.ndarray, C: np.ndarray, eps: float = 0.005) -> np.ndarray:
    r, _, j, i = _bins(targets - C)
    return zb[j, i] < r - eps


def frustum(targets: np.ndarray, C: np.ndarray, pitch_deg: float, cam: dict, yaw_deg: float = 0.0):
    """(inside both stereo imagers' view, depth along the optical axis). Pitch is down from horizontal, yaw is toward +x."""
    t, y = np.deg2rad(pitch_deg), np.deg2rad(yaw_deg)
    axis = np.array([np.sin(y) * np.cos(t), np.cos(y) * np.cos(t), -np.sin(t)])
    lateral = np.array([np.cos(y), -np.sin(y), 0.0])
    up = np.array([np.sin(y) * np.sin(t), np.cos(y) * np.sin(t), np.cos(t)])
    d = targets - C
    zc, xc, yc = d @ axis, d @ lateral, d @ up
    zs = np.maximum(zc, 1e-9)
    inside = (
        (zc > 0)
        & (np.abs(yc) <= zs * np.tan(np.deg2rad(cam["v"] / 2)))
        & (np.abs(xc) <= zs * np.tan(np.deg2rad(cam["h"] / 2)) - cam["base"] / 2)
    )
    return inside, zc


def selftest():
    C = np.array([0.0, 0.0, 0.25])
    rng = np.random.default_rng(1)
    n = 200_000
    rr, th = 0.05 * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
    disc = np.stack(
        [rr * np.cos(th) + 0.03, rr * np.sin(th) + 0.10, np.full(n, 0.10)], 1
    )  # r = 5 cm disc at z = 0.10
    G = np.stack([GX, GY, np.zeros_like(GX)], -1)
    shadow = occluded(range_buffer(disc, C), G, C)
    scale = 0.25 / 0.15
    exact = np.pi * (0.05 * scale) ** 2
    print(
        f"selftest: shadow area {shadow.sum() * CELL**2:.5f} m^2 vs exact {exact:.5f} "
        f"({100 * (shadow.sum() * CELL**2 / exact - 1):+.1f}%), centre ({GX[shadow].mean():.3f}, {GY[shadow].mean():.3f}) "
        f"vs exact ({0.03 * scale:.3f}, {0.10 * scale:.3f})"
    )


def patch_cells(td):
    return np.nonzero((GX - td[0]) ** 2 + (GY - td[1]) ** 2 <= PATCH_R**2)


def evaluate(rig_cams, h, cam, pitch, poses, feet0, buffers):
    """All metrics for one rig (list of (lateral, forward, yaw)) at lens height h, one camera model, one pitch."""
    G = np.stack([GX, GY, np.zeros_like(GX)], -1)
    shift, jmax = int(round(STEP / CELL)), int(LOOKBACK / STEP)
    Cs = [np.array([lat, fwd, h]) for lat, fwd, _ in rig_cams]
    yaws = [y for _, _, y in rig_cams]
    row = {}
    # A. live view of the front touchdown patches just before the foot lands. For each patch cell take the largest
    #    optical-axis depth at which it was in view and unoccluded during the last LIVE_STEPS samples; the 5th
    #    percentile is the largest min depth a camera may have and still measure 95 % of the patch.
    for ri, dz in enumerate(RELIEF):
        need = []
        views = [
            (frustum(G + np.array([0, 0, dz]), C, pitch, cam, yw), buffers[tuple(C)]["occ"][ri])
            for C, yw in zip(Cs, yaws)
        ]
        for leg in ("lf", "rf"):
            ktd = K // 2 if leg in TRIPOD_A else 0
            iy, ix = patch_cells(feet0[leg] + np.array([0, STRIDE / 2, 0]))
            best = np.full(len(iy), -1.0)
            for j in range(1, LIVE_STEPS + 1):
                yy, kk = iy + j * shift, (ktd - j) % K
                for (inside, zc), occ in views:
                    ok = inside[yy, ix] & ~occ[kk][yy, ix]
                    best = np.maximum(best, np.where(ok, zc[yy, ix], -1.0))
            need.append(float(np.percentile(best, 5, method="lower")))
        row[f"usable_minz_{int(dz * 100)}cm"] = max(min(need), 0.0)
    # B. flat ground with this camera's real min depth: every foot's patch seen before landing (map memory)?
    vis = np.zeros((K,) + GX.shape, bool)
    for C, yw in zip(Cs, yaws):
        inside, zc = frustum(G, C, pitch, cam, yw)
        vis |= (inside & (zc >= cam["minz"]))[None] & ~buffers[tuple(C)]["occ"][0]
    for group, legs in (("front", ("lf", "rf")), ("mid", ("lm", "rm")), ("rear", ("lr", "rr"))):
        cov, blind = [], []
        for leg in legs:
            ktd = K // 2 if leg in TRIPOD_A else 0
            iy, ix = patch_cells(feet0[leg] + np.array([0, STRIDE / 2, 0]))
            last = np.full(len(iy), np.inf)
            for j in range(1, jmax + 1):
                yy = iy + j * shift
                ok = yy < len(YS)
                seen = np.zeros(len(iy), bool)
                seen[ok] = vis[(ktd - j) % K, yy[ok], ix[ok]]
                last = np.where(np.isinf(last) & seen, j * STEP, last)
            cov.append(np.isfinite(last).mean())
            blind.append(
                float(np.median(last[np.isfinite(last)])) if np.isfinite(last).any() else None
            )
        row[f"{group}_cov"] = float(min(cov))
        row[f"{group}_blind_m"] = None if None in blind else max(blind)
    # C. are the front feet themselves visible while on the ground?
    fv = []
    for leg in ("lf", "rf"):
        for k in range(K):
            kk = k if leg in TRIPOD_A else (k + K // 2) % K
            if 0 < kk < K // 2:
                continue  # in the air
            tip = poses[k]["tips"][leg]
            seen = np.zeros(len(tip), bool)
            for C, yw in zip(Cs, yaws):
                ins, z = frustum(tip, C, pitch, cam, yw)
                r, _, jj, ii = _bins(tip - C)
                seen |= ins & (z >= cam["minz"]) & (buffers[tuple(C)]["zb"][k][jj, ii] >= r - 0.008)
            fv.append(float(seen.mean()))
    row["foot_visible_surface"] = float(np.mean(fv))
    row["foot_seen_frac"] = float(np.mean(np.array(fv) >= 0.10))
    # D. extent of the valid view (static, sample 0): centreline near/far, and half-width across the touchdown line
    col = vis[0][:, len(XS) // 2]
    fwd0 = rig_cams[0][1]
    row["near_m"] = float(YS[col][0] - fwd0) if col.any() else None
    row["far_m"] = float(YS[col][-1] - fwd0) if col.any() else None
    line = vis.all(0)[int(round((feet0["lf"][1] + STRIDE / 2 + STEP - YS[0]) / CELL))]
    half = 0.0
    mid = len(XS) // 2
    for o in range(1, mid):
        if not (line[mid + o] and line[mid - o]):
            break
        half = o * CELL
    row["half_width_at_touchdown_m"] = half
    td = feet0["lf"] + np.array([0, STRIDE / 2 + STEP, 0])
    rng = float(np.linalg.norm(td - Cs[0]))
    _, zpatch = frustum(td[None], Cs[0], pitch, cam, yaws[0])
    fpx = 640 / np.tan(np.deg2rad(cam["h"] / 2))  # focal length at 1280 px wide
    row.update(
        patch_range_m=rng,
        patch_incidence_deg=float(np.rad2deg(np.arcsin(h / rng))),
        patch_sigma_mm=float(1e3 * max(zpatch[0], 0) ** 2 * 0.08 / (fpx * cam["base"])),
    )
    return row, vis


def camera_buffers(C, poses):
    G = np.stack([GX, GY, np.zeros_like(GX)], -1)
    zb = [range_buffer(p["points"], C) for p in poses]
    occ = [np.stack([occluded(z, G + np.array([0, 0, dz]), C) for z in zb]) for dz in RELIEF]
    return dict(zb=zb, occ=occ)


def box_points(centre, size, n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    return centre + (rng.random((n, 3)) - 0.5) * np.array(size)


def lidar_blockage(poses, origin, extra=None):
    """Share of the Mid-360 field of view (-7..+52 deg, all azimuths) blocked by the robot at any gait sample."""
    az = np.deg2rad(np.arange(0, 360, 1.0))[:, None]
    el = np.deg2rad(np.arange(-7, 52.01, 0.5))[None, :]
    d = np.stack(
        [
            np.sin(az) * np.cos(el),
            np.cos(az) * np.cos(el),
            np.broadcast_to(np.sin(el), (len(az), el.shape[1])),
        ],
        -1,
    )
    _, _, j, i = _bins(d)
    blocked = np.zeros(d.shape[:2], bool)
    for p in poses:
        pts = p["points"] if extra is None else np.concatenate([p["points"], extra])
        blocked |= np.isfinite(range_buffer(pts, origin)[j, i])
    return blocked


def main():
    robot_dir, out_dir = sys.argv[1], sys.argv[2]
    if "--selftest" in sys.argv:
        selftest()
    m = Model(robot_dir)
    t0 = time.time()
    poses = build_poses(m)
    feet0 = {
        leg: to_study(np.array(f), m.root_height)
        for leg, f in zip(m.LEGS, m.stance["neutral_feet_body_m"])
    }
    print(
        f"posed {K} gait samples, {len(poses[0]['points']):,} surface points each ({time.time() - t0:.0f}s)",
        flush=True,
    )
    rows, buffers = [], {}
    for rig in RIGS:
        cams = (
            CAMERAS
            if rig["name"].startswith("single")
            else {k: v for k, v in CAMERAS.items() if v["minz"] <= 0.17}
        )
        for h in rig["heights"]:
            for lat, fwd, _ in rig["cams"]:
                key = (lat, fwd, h)
                if key not in buffers:
                    buffers[key] = camera_buffers(np.array(key), poses)
            for cname, cam in cams.items():
                for pitch in PITCHES:
                    row, _ = evaluate(rig["cams"], h, cam, pitch, poses, feet0, buffers)
                    rows.append(
                        dict(
                            rig=rig["name"],
                            camera=cname,
                            height=h,
                            pitch=pitch,
                            n_cameras=len(rig["cams"]),
                            **row,
                        )
                    )
        print(f"  {rig['name']}: done ({time.time() - t0:.0f}s)", flush=True)
    # ---- lidar: lowest optical-origin height with a clear field of view, with and without a nose camera ----
    lidar = []
    for ho in np.arange(0.18, 0.361, 0.02):
        o = np.array([0.0, 0.0, ho])
        entry = dict(
            origin_height=round(float(ho), 2), robot_only=float(lidar_blockage(poses, o).mean())
        )
        for cname, cam_h in (
            ("Gemini 336", 0.24),
            ("Gemini 345Lg", 0.24),
            ("Gemini 305 pair", 0.24),
        ):
            if cname.endswith("pair"):
                spec = CAMERAS["Gemini 305"]
                extra = np.concatenate(
                    [
                        box_points(np.array([s * PAIR_OFFSET, NOSE_FWD, cam_h]), spec["box"])
                        for s in (1, -1)
                    ]
                )
            else:
                extra = box_points(np.array([0.0, NOSE_FWD, cam_h]), CAMERAS[cname]["box"])
            entry[f"with {cname} at {cam_h} m"] = float(lidar_blockage(poses, o, extra).mean())
        lidar.append(entry)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(
        dict(
            stride_m=STRIDE,
            lift_m=LIFT,
            samples=K,
            patch_radius_m=PATCH_R,
            live_travel_m=LIVE_STEPS * STEP,
            cameras=CAMERAS,
            rows=rows,
            lidar=lidar,
        ),
        open(os.path.join(out_dir, "sweep.json"), "w"),
        indent=1,
    )
    print(f"wrote sweep.json ({len(rows)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
