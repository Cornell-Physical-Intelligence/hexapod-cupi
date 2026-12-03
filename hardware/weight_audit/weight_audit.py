"""Part-by-part mass audit of the approved hexapod model: mass, mesh volume and implied density per part.

Usage: python weight_audit.py <path>/robot/hexapod_mkii_updated_v1 <path>/sensor_mount_study   (the second path holds hexmodel.py)
"""

import collections
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[2])
from hexmodel import load_stl

R = sys.argv[1]
d = json.load(open(f"{R}/model_rs05_mass_corrected.json"))
parts = d["parts"]


def volume(mesh):
    t = load_stl(f"{R}/meshes/{mesh}")
    return abs(float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)), t


vol = {}
groups = collections.OrderedDict()
for p in parts:
    if p["mesh"] not in vol:
        vol[p["mesh"]] = volume(p["mesh"])
    import re

    key = re.sub(r"^mesh_\d+_", "", p["mesh"]).replace(".stl", "")
    g = groups.setdefault((key, p["mesh"]), dict(n=0, mass=0.0, links=collections.Counter()))
    g["n"] += 1
    g["mass"] += p["mass"]
    g["links"][p["link"].split("_")[-1]] += 1


def is_motor(name):
    return any(
        k in name.lower() for k in ("fl46blw10", "00mini", "eb46", "gr_2202", "6706", "121000022")
    )


def is_bearing(name):
    return any(name.lower().startswith(k) for k in ("cirpattern", "revolve", "mirror"))


def is_fastener(name):
    return any(k in name.lower() for k in ("screw", "standoff__", "pem_", "nut", "m3_", "m4_"))


rows = []
for (name, mesh), g in groups.items():
    v = vol[mesh][0]
    unit = g["mass"] / g["n"]
    cat = (
        "motor (vendor)"
        if is_motor(name)
        else "bearing 6803"
        if is_bearing(name)
        else "fastener"
        if is_fastener(name)
        else "structure"
    )
    rows.append(
        (
            cat,
            name,
            g["n"],
            unit * 1e3,
            v * 1e6,
            (unit / v) if v > 1e-12 else float("nan"),
            g["mass"],
            dict(g["links"]),
        )
    )
tot = collections.Counter()
cnt = collections.Counter()
for r in rows:
    tot[r[0]] += r[6]
    cnt[r[0]] += r[2]
print(
    "category totals:",
    {k: (cnt[k], round(v, 4)) for k, v in tot.items()},
    "| sum",
    round(sum(tot.values()), 4),
    "| model raw",
    round(d["raw_cad_total_mass_kg"], 4),
    "| corrected",
    round(d["total_mass_kg"], 4),
)
print(
    f"\n{'category':15s} {'part':44s} {'n':>4s} {'unit g':>8s} {'vol cm3':>8s} {'kg/m3':>7s} {'total kg':>8s}  links"
)
for r in sorted(rows, key=lambda r: (r[0] != "structure", r[0], -r[6])):
    if True:
        print(
            f"{r[0]:15s} {r[1][:52]:52s} {r[2]:4d} {r[3]:8.2f} {r[4]:8.2f} {r[5]:7.0f} {r[6]:8.4f}  {r[7]}"
        )


# one motor: vendor parts on lf_femur, extent along the joint axis (link z) and radially
def quat_R(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


for link in ("lf_coxa", "lf_femur", "lf_tibia", "body"):
    mp = [p for p in parts if p["link"] == link and is_motor(p["name"])]
    if not mp:
        print(link, "no motor parts")
        continue
    pts = np.concatenate(
        [
            vol[p["mesh"]][1].reshape(-1, 3) @ quat_R(p["quaternion_xyzw"]).T + np.array(p["xyz"])
            for p in mp
        ]
    )
    ext = pts.max(0) - pts.min(0)
    print(
        f"{link}: {len(mp)} vendor motor parts, CAD mass {sum(p['mass'] for p in mp) * 1e3:.1f} g, vendor volume {sum(vol[p['mesh']][0] for p in mp) * 1e6:.1f} cm3, bbox extents (mm) {np.round(ext * 1e3, 1).tolist()}"
    )
adds = d["mass_additions"]
print(
    "mass additions:",
    len(adds),
    "x",
    round(adds[0]["mass_kg"] * 1e3, 2),
    "g on links",
    collections.Counter(a["link"].split("_")[-1] for a in adds),
)
print("links mass:", {entry["name"]: round(entry["mass"], 4) for entry in d["links"][:4]})
