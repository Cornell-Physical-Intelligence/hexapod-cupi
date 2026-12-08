"""Checks on the candidate URDF: structure, joints identical to the approved URDF, physical inertias, and the mount study re-run.

Usage: python check_candidate.py <candidate.urdf> <approved robot_dir> <dir with hexmodel.py and mount_study.py>
"""

import json
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

cand, approved, study = sys.argv[1:4]
sys.path.insert(0, study)
import mount_study as ms  # noqa: E402
from hexmodel import Model  # noqa: E402

a = Model(approved)
ra, rc = ET.parse(a.urdf_path).getroot(), ET.parse(cand).getroot()
ja = {j.get("name"): ET.tostring(j) for j in ra.findall("joint")}
jc = {j.get("name"): ET.tostring(j) for j in rc.findall("joint")}


def norm(b):
    return b"".join(b.split())


print(
    "joints identical to the approved URDF:",
    len(ja) == len(jc) == 18 and all(norm(ja[k]) == norm(jc[k]) for k in ja),
)
total, bad, missing = 0.0, [], 0
for link in rc.findall("link"):
    i = link.find("inertial")
    m_ = float(i.find("mass").get("value"))
    total += m_
    t = i.find("inertia")
    I = np.array(  # noqa: E741
        [
            [float(t.get("ixx")), float(t.get("ixy")), float(t.get("ixz"))],
            [float(t.get("ixy")), float(t.get("iyy")), float(t.get("iyz"))],
            [float(t.get("ixz")), float(t.get("iyz")), float(t.get("izz"))],
        ]
    )
    e = np.linalg.eigvalsh(I)
    if e.min() <= 0 or e[0] + e[1] < e[2]:
        bad.append(link.get("name"))
    for mesh in link.iter("mesh"):
        if not os.path.exists(os.path.join(os.path.dirname(cand), mesh.get("filename"))):
            missing += 1
print(
    f"links {len(rc.findall('link'))}, total mass {total:.4f} kg, non-physical inertias {bad}, missing mesh files {missing}, visuals {len(list(rc.iter('visual')))}"
)

tmp = tempfile.mkdtemp(prefix="cand_model_")
rd = os.path.join(tmp, "robot", "cand")
os.makedirs(rd)
shutil.copy(os.path.join(approved, "stance.json"), rd)
json.dump(
    {"urdf": {"path": os.path.abspath(cand)}},
    open(os.path.join(tmp, "robot", "active_model.json"), "w"),
)
for label, robot_dir in (("approved", approved), ("candidate", rd)):
    m = Model(robot_dir)
    feet = np.array(m.stance["neutral_feet_body_m"])
    err = max(
        np.linalg.norm(m.toe(leg, [m.q_nominal[n] for n in m.leg_joints(leg)]) - feet[i])
        for i, leg in enumerate(m.LEGS)
    )
    poses = ms.build_poses(m)
    feet0 = {
        leg: ms.to_study(np.array(f), m.root_height)
        for leg, f in zip(m.LEGS, m.stance["neutral_feet_body_m"])
    }
    body = poses[0]["by_link"]["body"]
    tib = poses[0]["by_link"]["lf_tibia"]
    out = {
        "toe FK error mm": round(err * 1e3, 4),
        "deck top m": round(float(body[:, 2].max()), 4),
        "belly m": round(float(body[:, 2].min()), 4),
        "lowest point of lf tibia m": round(float(tib[:, 2].min()), 4),
        "highest leg point m": round(
            float(
                max(
                    max(v[:, 2].max() for k, v in p["by_link"].items() if k != "body")
                    for p in poses
                )
            ),
            4,
        ),
    }
    for name, cam, rig, h, pitch in [
        ("one Gemini 336 at 0.24 m, 45 deg", "Gemini 336", [(0.0, ms.NOSE_FWD, 0)], 0.24, 45),
        (
            "two Gemini 336 at 0.18 m, yaw 20, 40 deg",
            "Gemini 336",
            [(ms.PAIR_OFFSET, ms.NOSE_FWD, 20), (-ms.PAIR_OFFSET, ms.NOSE_FWD, -20)],
            0.18,
            40,
        ),
    ]:
        buffers = {
            (lat, fwd, h): ms.camera_buffers(np.array([lat, fwd, h]), poses) for lat, fwd, _ in rig
        }
        row, _ = ms.evaluate(rig, h, ms.CAMERAS[cam], pitch, poses, feet0, buffers)
        out[name] = (
            f"spare {100 * (row['usable_minz_0cm'] - ms.CAMERAS[cam]['minz']):+.1f} cm flat, {100 * (row['usable_minz_6cm'] - ms.CAMERAS[cam]['minz']):+.1f} cm with a rock; feet seen {row['foot_seen_frac']:.1f}"
        )
    out["lidar at centre, blocked share by origin height"] = {
        ho: round(float(ms.lidar_blockage(poses, np.array([0.0, 0.0, ho])).mean()), 4)
        for ho in (0.22, 0.24, 0.26)
    }
    print(label, json.dumps(out, indent=1))
shutil.rmtree(tmp)
