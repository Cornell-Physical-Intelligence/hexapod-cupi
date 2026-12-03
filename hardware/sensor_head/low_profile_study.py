"""How low can one Gemini 336 sit and still see the front footholds? Compares mount points at the Jetson end.

Usage: python low_profile_study.py <candidate.urdf> <stance.json> <dir with mount_study.py> <out.json>
"Live" means measured during the last 4 cm of travel before the foot lands (in view, not hidden by the robot, beyond the
camera's minimum depth). The patch is a 6 cm circle where the foot will land; relief raises the ground under it.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[3])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mount_study as ms  # noqa: E402
from gait_plus_y import live_fraction, poses_toward_plus_y  # noqa: E402
from hexmodel import Model  # noqa: E402

BODY_FRONT = 0.225  # the hip lobes reach this far ahead of the body origin (m)
DECK = 0.1593  # deck top above ground (m)
CANDIDATES = [  # label, lens ahead of the body origin (m), lens above ground (m), pitches (deg down)
    ("tall mount on 80 mm posts (first version)", 0.245, 0.240, (45,)),
    ("nose tip, at deck height", 0.245, 0.160, (45,)),
    ("under a folded lip at the nose", 0.240, 0.123, (35,)),
    ("set back over the deck's end rim (built)", 0.200, 0.1745, (25,)),
    ("same, steeper pitch", 0.200, 0.1745, (35, 45)),
    ("same, 15 mm higher", 0.200, 0.190, (25, 45)),
    ("set back 10 mm less", 0.210, 0.1745, (25,)),
    ("set back 10 mm more", 0.190, 0.1745, (25,)),
]


def main():
    m = Model(urdf_path=sys.argv[1], stance_path=sys.argv[2])
    poses, feet0 = poses_toward_plus_y(m)
    cam = ms.CAMERAS["Gemini 336"]
    rows = []
    for label, fwd, h, pitches in CANDIDATES:
        lens = np.array([0.0, fwd, h])
        buf = ms.camera_buffers(lens, poses)
        for pitch in pitches:
            row, _ = ms.evaluate([(0.0, fwd, 0)], h, cam, pitch, poses, feet0, {(0.0, fwd, h): buf})
            live = live_fraction(cam, lens, pitch, buf, feet0)
            r = dict(
                mount=label,
                lens_ahead_of_origin_m=fwd,
                lens_above_ground_m=h,
                lens_above_deck_mm=round(1e3 * (h - DECK), 1),
                pitch_deg=pitch,
                front_patch_seen_live=dict(
                    flat=round(live[0], 3),
                    relief_3cm=round(live[1], 3),
                    relief_6cm=round(live[2], 3),
                ),
                spare_min_depth_flat_cm=round(100 * (row["usable_minz_0cm"] - cam["minz"]), 1),
                view_starts_ahead_of_body_m=round(fwd + row["near_m"] - BODY_FRONT, 3),
                view_ends_ahead_of_body_m=round(fwd + row["far_m"] - BODY_FRONT, 3),
                front_walked_blind_m=row["front_blind_m"],
            )
            rows.append(r)
            print(
                f"{label[:44]:44s} lens {1e3 * (h - DECK):+6.1f} mm vs deck, pitch {pitch:2d} | live {live[0]:.2f} / {live[1]:.2f} / {live[2]:.2f} | "
                f"spare {r['spare_min_depth_flat_cm']:+6.1f} cm | view {r['view_starts_ahead_of_body_m']:.2f}..{r['view_ends_ahead_of_body_m']:.2f} m ahead of the body",
                flush=True,
            )
    json.dump(rows, open(sys.argv[4], "w"), indent=1)


if __name__ == "__main__":
    main()
