"""Gait samples with the Jetson end (+Y) leading, for the sensor-head checks. The robot is symmetric end to end,
so the mount study's gait is reused with the leg roles swapped."""

import mount_study as ms
import numpy as np

RENAME = {
    "lr": "lf",
    "rr": "rf",
    "lf": "lr",
    "rf": "rr",
    "lm": "lm",
    "rm": "rm",
}  # legs as seen when +Y is forward


def sample(tri, spacing, seed=0):
    rng = np.random.default_rng(seed)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    want = area / spacing**2
    n = np.floor(want).astype(int) + (rng.random(len(tri)) < (want - np.floor(want)))
    idx = np.repeat(np.arange(len(tri)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])


def poses_toward_plus_y(m):
    feet = dict(zip(m.LEGS, np.array(m.stance["neutral_feet_body_m"])))
    up = np.array([0, 0, m.root_height])
    poses = []
    for k in range(ms.K):
        q, toes = {}, {}
        for leg in m.LEGS:
            new = RENAME[leg]
            kk = k if new in ms.TRIPOD_A else (k + ms.K // 2) % ms.K
            if kk <= ms.K // 2:
                s = kk / (ms.K // 2)
                fwd, lift = -ms.STRIDE / 2 + ms.STRIDE * s, ms.LIFT * np.sin(np.pi * s)
            else:
                s = (kk - ms.K // 2) / (ms.K // 2)
                fwd, lift = ms.STRIDE / 2 - ms.STRIDE * s, 0.0
            target = feet[leg] + np.array([0.0, fwd, lift])
            q3, res, ok = m.ik(leg, target)
            assert ok and res < 1e-5, (leg, k, res, ok)
            q.update(dict(zip(m.leg_joints(leg), q3)))
            toes[new] = target + up
        by_link = {
            link: p.astype(np.float64) + up for link, p in m.posed_points(q, ms.SPACING).items()
        }
        tips = {
            RENAME[leg]: by_link[f"{leg}_tibia"][
                by_link[f"{leg}_tibia"][:, 2] < toes[RENAME[leg]][2] + 0.03
            ]
            for leg in ("lr", "rr")
        }
        poses.append(
            dict(
                points=np.concatenate(list(by_link.values())), toes=toes, tips=tips, by_link=by_link
            )
        )
    feet0 = {RENAME[leg]: feet[leg] + up for leg in m.LEGS}
    return poses, feet0


def live_fraction(cam, lens, pitch, buf, feet0):
    """Share of each front touchdown patch measured (in view, unoccluded, beyond the camera's minimum depth) during the
    last LIVE_STEPS samples before the foot lands, for each ground relief in mount_study.RELIEF. Worst of the two feet."""
    G = np.stack([ms.GX, ms.GY, np.zeros_like(ms.GX)], -1)
    shift = int(round(ms.STEP / ms.CELL))
    out = []
    for ri, dz in enumerate(ms.RELIEF):
        inside, zc = ms.frustum(G + np.array([0, 0, dz]), lens, pitch, cam)
        worst = 1.0
        for leg in ("lf", "rf"):
            ktd = ms.K // 2 if leg in ms.TRIPOD_A else 0
            iy, ix = ms.patch_cells(feet0[leg] + np.array([0, ms.STRIDE / 2, 0]))
            seen = np.zeros(len(iy), bool)
            for j in range(1, ms.LIVE_STEPS + 1):
                yy, kk = iy + j * shift, (ktd - j) % ms.K
                seen |= inside[yy, ix] & ~buf["occ"][ri][kk][yy, ix] & (zc[yy, ix] >= cam["minz"])
            worst = min(worst, float(seen.mean()))
        out.append(worst)
    return out
