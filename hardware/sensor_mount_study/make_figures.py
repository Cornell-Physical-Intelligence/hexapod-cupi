"""Figures for the mount study. Usage: python make_figures.py <robot_dir> <out_dir>   (run mount_study.py first)"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mount_study as ms
import numpy as np
from hexmodel import Model
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch

SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
BLUE, ORANGE, AQUA = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
)  # categorical slots 1-3 (validated, all-pairs, light surface)
plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def fig_requirement(sweep, out):
    rows = sweep["rows"]

    def curve(rig, cam):
        hs = sorted({r["height"] for r in rows if r["rig"] == rig and r["camera"] == cam})
        ys = np.array(
            [
                max(
                    r["usable_minz_6cm"]
                    for r in rows
                    if r["rig"] == rig and r["camera"] == cam and r["height"] == h
                )
                for h in hs
            ]
        )
        keep = ys > 0
        return np.array(hs)[keep], ys[keep]

    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=160)
    fig.subplots_adjust(left=0.085, right=0.76, top=0.74, bottom=0.11)
    for y, name in [
        (0.35, "RealSense D455"),
        (0.19, "Gemini 345Lg, D435i"),
        (0.17, "Gemini 336L"),
        (0.10, "Gemini 336"),
        (0.07, "Gemini 305, D405"),
    ]:
        ax.axhline(y, color=AXIS, lw=1, zorder=1)
        ax.text(
            0.326,
            y,
            f"{name}  {y:.2f} m",
            va="center",
            ha="left",
            fontsize=9,
            color=INK2,
            clip_on=False,
        )
    h1, y1 = curve(
        "single, nose", "Gemini 345Lg"
    )  # 104 deg lens: the widest single view, defines the single-camera line
    h90, _ = curve("single, nose", "Gemini 336")
    h2, y2 = curve("pair, yawed ±20°", "Gemini 336")
    ax.plot(
        h1,
        y1,
        color=BLUE,
        lw=2,
        marker="o",
        ms=5,
        mfc=BLUE,
        mec=SURFACE,
        mew=1.2,
        zorder=3,
        label="One camera on the centreline",
    )
    ax.plot(
        h2,
        y2,
        color=ORANGE,
        lw=2,
        marker="o",
        ms=5,
        mfc=ORANGE,
        mec=SURFACE,
        mew=1.2,
        zorder=3,
        label="Two cameras, each yawed 20° outward",
    )
    ax.annotate(
        "Two cameras",
        (h2[3], y2[3]),
        xytext=(0.168, 0.262),
        fontsize=9.5,
        color=INK,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
    )
    ax.annotate(
        "One camera",
        (h1[-2], y1[-2]),
        xytext=(0.287, 0.222),
        fontsize=9.5,
        color=INK,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
    )
    ax.annotate(
        "a 104° lens first sees\nboth patches at 0.20 m",
        (h1[0], y1[0]),
        xytext=(0.166, 0.118),
        fontsize=9,
        color=INK2,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
    )
    i90 = int(np.argmin(np.abs(h1 - h90[0])))
    ax.annotate(
        "a 90° lens first sees\nboth patches at 0.24 m",
        (h1[i90], y1[i90]),
        xytext=(0.246, 0.118),
        fontsize=9,
        color=INK2,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
    )
    ax.axvline(0.159, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(0.1605, 0.012, "deck top", fontsize=9, color=INK2, va="bottom")
    ax.set_xlim(0.135, 0.325)
    ax.set_ylim(0, 0.38)
    ax.set_xticks(np.arange(0.14, 0.321, 0.02))
    ax.set_yticks(np.arange(0, 0.36, 0.05))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Lens height above ground (m)")
    ax.set_ylabel("Largest workable minimum depth (m)")
    fig.legend(
        loc="upper left",
        bbox_to_anchor=(0.012, 0.835),
        ncol=2,
        frameon=False,
        fontsize=9.5,
        handlelength=1.6,
        columnspacing=2.2,
    )
    fig.text(
        0.02,
        0.955,
        "A camera can watch the front footholds only if its minimum depth sits below the curve",
        fontsize=13,
        fontweight="bold",
        color=INK,
        ha="left",
    )
    fig.text(
        0.02,
        0.875,
        "Largest minimum depth that still measures 95% of both front touchdown patches during the last 4 cm before landing,\n"
        "with the ground there 6 cm higher than nominal. Best pitch at each height; legs posed through a tripod gait on the MKII CAD.",
        fontsize=9.5,
        color=INK2,
        ha="left",
        linespacing=1.35,
    )
    fig.savefig(os.path.join(out, "fig1_min_depth_vs_height.png"))
    plt.close(fig)


def fig_maps(m, out):
    poses = ms.build_poses(m)
    feet0 = {
        leg: ms.to_study(np.array(f), m.root_height)
        for leg, f in zip(m.LEGS, m.stance["neutral_feet_body_m"])
    }
    G = np.stack([ms.GX, ms.GY, np.zeros_like(ms.GX)], -1)
    # Each half of the map is drawn at the instant that side's front foot is one sample (2 cm) from landing.
    k_left, k_right = ms.K // 2 - 1, ms.K - 1
    left_half = ms.GX >= 0

    def silhouette(k):
        mask = np.zeros(ms.GX.shape, bool)
        p = poses[k]["points"]
        iy = np.clip(((p[:, 1] - ms.YS[0]) / ms.CELL).round().astype(int), 0, len(ms.YS) - 1)
        ix = np.clip(((p[:, 0] - ms.XS[0]) / ms.CELL).round().astype(int), 0, len(ms.XS) - 1)
        mask[iy, ix] = True
        return mask

    sil = np.where(left_half, silhouette(k_left), silhouette(k_right))
    panels = [
        (
            "Two Gemini 336",
            "lens 0.18 m, yawed ±20°, 40° down",
            "Gemini 336",
            [(ms.PAIR_OFFSET, ms.NOSE_FWD, 20), (-ms.PAIR_OFFSET, ms.NOSE_FWD, -20)],
            0.18,
            40,
        ),
        (
            "One Gemini 336",
            "lens 0.24 m, 55° down",
            "Gemini 336",
            [(0.0, ms.NOSE_FWD, 0)],
            0.24,
            55,
        ),
        (
            "One Gemini 345Lg",
            "lens 0.24 m, 55° down",
            "Gemini 345Lg",
            [(0.0, ms.NOSE_FWD, 0)],
            0.24,
            55,
        ),
        (
            "One RealSense D455",
            "lens 0.24 m, 30° down",
            "RealSense D455",
            [(0.0, ms.NOSE_FWD, 0)],
            0.24,
            30,
        ),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 6.9), dpi=160, sharey=True)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.735, bottom=0.085, wspace=0.07)
    ext = [
        ms.XS[0] - ms.CELL / 2,
        ms.XS[-1] + ms.CELL / 2,
        ms.YS[0] - ms.CELL / 2,
        ms.YS[-1] + ms.CELL / 2,
    ]
    for ax, (title, sub, cname, rig, h, pitch) in zip(axes, panels):
        cam = ms.CAMERAS[cname]
        buffers = {
            (lat, fwd, h): ms.camera_buffers(np.array([lat, fwd, h]), poses) for lat, fwd, _ in rig
        }
        row, vis = ms.evaluate(rig, h, cam, pitch, poses, feet0, buffers)
        valid = np.where(left_half, vis[k_left], vis[k_right])
        close = np.zeros_like(valid)
        for lat, fwd, yaw in rig:
            C = np.array([lat, fwd, h])
            inside, zc = ms.frustum(G, C, pitch, cam, yaw)
            occ = buffers[(lat, fwd, h)]["occ"][0]
            close |= inside & (zc < cam["minz"]) & ~np.where(left_half, occ[k_left], occ[k_right])
        close &= ~valid
        layer = np.zeros(valid.shape, int)
        layer[valid] = 1
        layer[close] = 2
        layer[sil] = 3
        ax.imshow(
            np.ma.masked_equal(layer, 0),
            origin="lower",
            extent=ext,
            interpolation="nearest",
            vmin=1,
            vmax=3,
            cmap=ListedColormap(["#a9c8ee", "#f6b99f", "#b9b8b1"]),
            zorder=1,
        )
        for leg in ("lf", "rf"):
            td = feet0[leg] + np.array([0, ms.STRIDE / 2 + ms.STEP, 0])
            ax.add_patch(Circle((td[0], td[1]), ms.PATCH_R, fill=False, ec=INK, lw=1.4, zorder=4))
        for lat, fwd, _ in rig:
            ax.plot([lat], [fwd], marker="s", ms=4.5, color=INK, zorder=5)
        ok = row["usable_minz_6cm"] >= cam["minz"]
        verdict = (
            f"Min-depth margin with a 6 cm rock: {100 * (row['usable_minz_6cm'] - cam['minz']):+.0f} cm"
            if ok
            else "Footholds fall inside the blind zone"
        )
        ax.set_title(f"{title}\n", fontsize=11, fontweight="bold", color=INK, loc="left", pad=16)
        ax.text(0.0, 1.045, sub, transform=ax.transAxes, fontsize=9.5, color=INK2, ha="left")
        ax.text(0.0, 1.008, verdict, transform=ax.transAxes, fontsize=9.5, color=INK, ha="left")
        ax.set_xlim(0.5, -0.5)  # robot's left on the left of the page
        ax.set_ylim(-0.42, 1.25)
        ax.set_aspect("equal")
        ax.set_xticks([0.25, 0, -0.25])
        ax.set_xticklabels(["0.25", "0", "0.25"])
        ax.set_xlabel("left   ·   lateral (m)   ·   right", fontsize=9)
        ax.set_yticks(np.arange(-0.25, 1.26, 0.25))
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Distance ahead of body centre (m)")
    td = feet0["lf"] + np.array([0, ms.STRIDE / 2 + ms.STEP, 0])
    axes[0].annotate(
        "next front\nfootholds",
        (td[0] + 0.03, td[1] + 0.012),
        xytext=(0.47, 0.50),
        fontsize=9,
        color=INK,
        ha="left",
        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8),
    )
    axes[0].annotate(
        "lenses",
        (ms.PAIR_OFFSET, ms.NOSE_FWD),
        xytext=(-0.30, 0.12),
        fontsize=9,
        color=INK,
        ha="left",
        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8),
    )
    fig.legend(
        handles=[
            Patch(fc="#a9c8ee", label="Valid depth"),
            Patch(fc="#f6b99f", label="In view but closer than the camera's minimum depth"),
            Patch(fc="#b9b8b1", label="Robot, seen from above"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.042, 0.905),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        handlelength=1.2,
        columnspacing=2.2,
    )
    fig.text(
        0.05,
        0.962,
        "Two short-range cameras angled outward cover both front footholds from deck height; one camera has to sit high and look steeply down",
        fontsize=13,
        fontweight="bold",
        color=INK,
        ha="left",
    )
    fig.text(
        0.05,
        0.925,
        "Ground each rig measures on flat ground, from the MKII CAD. Each half is drawn at the instant its front foot is 2 cm from landing; circles mark where that foot lands.",
        fontsize=9.5,
        color=INK2,
        ha="left",
    )
    fig.savefig(os.path.join(out, "fig2_coverage_maps.png"))
    plt.close(fig)


if __name__ == "__main__":
    robot_dir, out_dir = sys.argv[1], sys.argv[2]
    fig_requirement(json.load(open(os.path.join(out_dir, "sweep.json"))), out_dir)
    fig_maps(Model(robot_dir), out_dir)
    print("wrote figures to", out_dir)
