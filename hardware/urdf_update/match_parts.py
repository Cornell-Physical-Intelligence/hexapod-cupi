"""Match the new STEP's part instances to the approved model's parts by position and volume.

Usage: python match_parts.py <robot_dir> <inventory.json> <out.json> <dir with hexmodel.py>
A new part that sits where an approved part sat, with the same volume, inherits that part's link and mass.
"""

from __future__ import annotations

import collections
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys.argv[4])
from hexmodel import Model, load_stl  # noqa: E402
from mass_props import mesh_props, quat_matrix  # noqa: E402

POS_TOL, VOL_TOL = 0.0006, 0.03  # 0.6 mm, 3 %


def main():
    robot_dir, inv_path, out_path = sys.argv[1:4]
    m = Model(robot_dir)
    d = json.load(open(f"{robot_dir}/model_rs05_mass_corrected.json"))
    inv = json.load(open(inv_path))
    q_cad = {
        j["name"]: j["cad_value"] for j in d["joints"]
    }  # the pose the legs hold in the CAD export
    assert set(q_cad) == set(m.joints), "joint names differ between model.json and the URDF"
    T_link = m.fk(q_cad)
    cache = {}
    old = []
    for p in d["parts"]:
        if p["mesh"] not in cache:
            cache[p["mesh"]] = mesh_props(load_stl(f"{robot_dir}/meshes/{p['mesh']}"))
        v, c, _ = cache[p["mesh"]]
        Tl = T_link[p["link"]]
        cw = Tl[:3, :3] @ (quat_matrix(p["quaternion_xyzw"]) @ c + np.array(p["xyz"])) + Tl[:3, 3]
        old.append(dict(id=p["id"], name=p["name"], link=p["link"], mass=p["mass"], volume=v, c=cw))
    new = []
    for i, inst in enumerate(inv["instances"]):
        s = inv["shapes"][inst["shape"]]
        T = np.array(inst["T"])
        new.append(
            dict(
                i=i,
                name=inst["path"][-1],
                path=inst["path"],
                volume=s["volume"],
                c=T[:3, :3] @ np.array(s["com"]) + T[:3, 3],
            )
        )
    oc = np.array([o["c"] for o in old])
    nc = np.array([n["c"] for n in new])
    print(
        "old centroid range:",
        oc.min(0).round(3),
        oc.max(0).round(3),
        "| new:",
        nc.min(0).round(3),
        nc.max(0).round(3),
    )
    ov = np.array([o["volume"] for o in old])
    used = np.zeros(len(old), bool)
    for n in new:
        dist = np.linalg.norm(oc - n["c"], axis=1)
        ok = (
            (dist < POS_TOL)
            & ~used
            & (np.abs(ov - n["volume"]) <= VOL_TOL * np.maximum(ov, 1e-12) + 1e-10)
        )
        if ok.any():
            j = int(np.argmin(np.where(ok, dist, np.inf)))
            used[j] = True
            n.update(
                match=old[j]["id"],
                link=old[j]["link"],
                mass=old[j]["mass"],
                old_name=old[j]["name"],
            )
    matched = [n for n in new if "match" in n]
    print(
        f"matched {len(matched)} of {len(new)} new instances; approved parts left unmatched: {int((~used).sum())} of {len(old)}"
    )
    print(
        f"matched mass {sum(n['mass'] for n in matched):.4f} kg of approved CAD mass {sum(o['mass'] for o in old):.4f} kg"
    )

    def grp(s):
        return re.sub(r"\s*<\d+>$", "", s)

    print("\nNEW parts with no approved counterpart (count, volume each cm3, name | parent):")
    un = collections.defaultdict(lambda: [0, 0.0, ""])
    for n in new:
        if "match" not in n:
            k = (grp(n["name"])[:60], grp(n["path"][-2])[:40] if len(n["path"]) > 1 else "")
            un[k][0] += 1
            un[k][1] += n["volume"]
    solid_total = sum(v[1] for k, v in un.items() if k[0] == "SOLID")
    for k, v in sorted(un.items(), key=lambda kv: -kv[1][1]):
        if k[0] == "SOLID":
            continue
        print(f"  {v[0]:4d}  {v[1] / v[0] * 1e6:9.3f}  {k[0]:60s} | {k[1]}")
    print(
        f"  Jetson dev kit bodies named SOLID: {sum(v[0] for k, v in un.items() if k[0] == 'SOLID')} parts, {solid_total * 1e6:.1f} cm3 in total"
    )
    print("\nAPPROVED parts with no counterpart in the new STEP (count, mass each g, name, links):")
    gone = collections.defaultdict(lambda: [0, 0.0, collections.Counter()])
    for o, u in zip(old, used):
        if not u:
            k = re.sub(r"_\d+$", "", o["name"])[:60]
            gone[k][0] += 1
            gone[k][1] += o["mass"]
            gone[k][2][o["link"].split("_")[-1]] += 1
    for k, v in sorted(gone.items(), key=lambda kv: -kv[1][1]):
        print(f"  {v[0]:4d}  {v[1] / v[0] * 1e3:8.3f}  {k:60s} {dict(v[2])}")
    json.dump(
        dict(
            new=[
                {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in n.items()}
                for n in new
            ],
            unmatched_old=[o["id"] for o, u in zip(old, used) if not u],
        ),
        open(out_path, "w"),
    )


if __name__ == "__main__":
    main()
