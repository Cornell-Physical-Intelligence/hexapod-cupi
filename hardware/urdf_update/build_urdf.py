"""Rebuild the hexapod URDF's masses and geometry from a new STEP export, keeping the approved joints.

Usage: python build_urdf.py <approved robot_dir> <inventory.json> <materials.json> <out_dir> <dir with hexmodel.py>

Steps: locate every link's frame in the STEP from parts whose own frames did not change; give each STEP part a link
(inherit it from the approved part it coincides with, otherwise by rule); give it a mass (inherited, or volume x
density from materials.json); add the motor correction so each motor weighs its nominal mass; sum per link; write a
URDF with the approved joints, new inertials and one visual per part.
"""

from __future__ import annotations

import collections
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys.argv[5])
from hexmodel import Model, load_stl  # noqa: E402
from mass_props import aggregate, mesh_props, quat_matrix  # noqa: E402

POS_TOL, VOL_TOL = 0.0006, 0.03  # a part "coincides" within 0.6 mm and 3 % of volume
# Parts whose own frame is unchanged since the approved export. FIRST JOINT TOP is not one: it is mounted flipped now.
ANCHORS = {
    "coxa": [
        ("FIRST JOINT BOTTOM PLATE", "first_joint_bottom_plate"),
        ("FIRST JOINT SPACER", "first_joint_spacer"),
    ],
    "femur": [
        ("FEMUR FIRST STAGE", "femur_first_stage"),
        ("TIBIA ATTACHMENT PLATE", "tibia_attatchment_plate"),
    ],
    "tibia": [("TIBIA", "_tibia.stl")],
}
NAME_RULES = {
    "TIBIA": "tibia",
    "FIRST JOINT TOP": "coxa",
    "FIRST JOINT BOTTOM PLATE": "coxa",
    "FIRST JOINT SPACER": "coxa",
    "FEMUR FIRST STAGE": "femur",
    "TIBIA ATTACHMENT PLATE": "femur",
    '3/16" ID 13/16" L NYLON LOOP CLAMP': "femur",
}
BODY_ASSEMBLIES = ("BODY SUBASSY", "JETSON SUBASSY", "BATTERY HOLDER SUBASSY")
SUBASSEMBLY_RULES = {
    "FEMUR FIRST STAGE SUBASSY": "femur",
    "COXA BOTTOM SUBASSY": "coxa",
    "TIBIA SUBASSY": "tibia",
}  # one rigid body each
OUTPUT_GROUP = "1_1_30_GR-2202_ASM"  # the motor's output-side sub-assembly


def base(s: str) -> str:
    return re.sub(r"\s*<\d+>$", "", s)


def pose(q, xyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_matrix(q)
    T[:3, 3] = xyz
    return T


def rpy_of(R: np.ndarray):
    sy = -R[2, 0]
    if abs(sy) < 1 - 1e-12:
        return (
            float(np.arctan2(R[2, 1], R[2, 2])),
            float(np.arcsin(sy)),
            float(np.arctan2(R[1, 0], R[0, 0])),
        )
    return float(np.arctan2(-R[1, 2], R[1, 1])), float(np.arcsin(np.clip(sy, -1, 1))), 0.0


def is_fastener(n: str) -> bool:
    return n.startswith(("M3 ", "M4 ", "PEM "))


def is_bearing_body(n: str) -> bool:
    return n.startswith(("CirPattern", "Revolve", "Mirror"))


def box_distance(p_local: np.ndarray, bbox) -> float:
    lo, hi = np.array(bbox[0]), np.array(bbox[1])
    return float(np.linalg.norm(np.maximum(np.maximum(lo - p_local, p_local - hi), 0.0)))


def main():
    robot_dir, inv_path, mat_path, out_dir = sys.argv[1:5]
    m = Model(robot_dir)
    old = json.load(open(f"{robot_dir}/model_rs05_mass_corrected.json"))
    inv = json.load(open(inv_path))
    mat = json.load(open(mat_path))
    shapes = inv["shapes"]
    log = []

    def say(*a):
        return (print(*a), log.append(" ".join(str(x) for x in a)))

    # ---- approved parts: placement and centre of mass in their link frames --------------------------------------
    mesh_cache = {}
    old_parts = collections.defaultdict(list)
    for p in old["parts"]:
        if p["mesh"] not in mesh_cache:
            mesh_cache[p["mesh"]] = mesh_props(load_stl(f"{robot_dir}/meshes/{p['mesh']}"))
        v, c, _ = mesh_cache[p["mesh"]]
        T = pose(p["quaternion_xyzw"], p["xyz"])
        old_parts[p["link"]].append(
            dict(
                id=p["id"],
                name=p["name"],
                mesh=p["mesh"],
                mass=p["mass"],
                volume=v,
                c=T[:3, :3] @ c + T[:3, 3],
                T=T,
                used=False,
            )
        )

    # ---- new instances ----------------------------------------------------------------------------------------
    new = []
    for i, inst in enumerate(inv["instances"]):
        s = shapes[inst["shape"]]
        T = np.array(inst["T"])
        names = [base(x) for x in inst["path"]]
        new.append(
            dict(
                i=i,
                name=names[-1],
                names=names,
                path=inst["path"],
                ipath=inst["ipath"],
                shape=inst["shape"],
                T=T,
                volume=s["volume"],
                c=T[:3, :3] @ np.array(s["com"]) + T[:3, 3],
                merged=inst.get("merged"),
                top=names[1] if len(names) > 1 else names[0],
            )
        )

    # ---- which CAD leg is which URDF leg: nearest hip ----------------------------------------------------------
    legs = sorted({n["path"][1] for n in new if n["top"] == "LEG SUBASSY"})
    hip = {leg: m.joints[f"{leg}_coxa_yaw"]["T"][:3, 3] for leg in m.LEGS}
    leg_of = {}
    for L in legs:
        c = next(n["c"] for n in new if n["path"][1] == L and n["name"] == "FIRST JOINT TOP")
        leg_of[L] = min(hip, key=lambda k: np.linalg.norm(hip[k][:2] - c[:2]))
    assert sorted(leg_of.values()) == sorted(m.LEGS), leg_of
    say("CAD leg -> URDF leg:", {k: v for k, v in leg_of.items()})

    # ---- link frames in the STEP's world ------------------------------------------------------------------------
    # Anchor parts give each link's orientation, hence the joint angle the CAD is posed at. The frames themselves are
    # then built from the approved joints at those angles, so every part is expressed relative to the approved joints.
    T_world = {"body": np.eye(4)}
    T_match = {"body": np.eye(4)}  # where the approved parts of each link would sit in this STEP
    q_cad, worst_anchor, worst_joint, worst_along, worst_tilt = {}, 0.0, 0.0, 0.0, 0.0
    for L, leg in leg_of.items():
        parent = "body"
        for seg, anchors in ANCHORS.items():
            link = f"{leg}_{seg}"
            jn = f"{leg}_{seg}_{'yaw' if seg == 'coxa' else 'pitch'}"
            frames = []
            for new_name, old_key in anchors:
                ni = [n for n in new if n["path"][1] == L and n["name"] == new_name]
                oi = [o for o in old_parts[link] if old_key in o["mesh"]]
                assert len(ni) == 1 and len(oi) == 1, (link, new_name, len(ni), len(oi))
                frames.append(ni[0]["T"] @ np.linalg.inv(oi[0]["T"]))
            for F in frames[1:]:
                dR = F[:3, :3].T @ frames[0][:3, :3]
                worst_anchor = max(
                    worst_anchor,
                    float(np.linalg.norm(F[:3, 3] - frames[0][:3, 3])),
                    float(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))) * 0.1,
                )
            base_T = T_world[parent] @ m.joints[jn]["T"]
            rel = np.linalg.inv(base_T) @ frames[0]
            q = float(np.arctan2(rel[1, 0], rel[0, 0]))
            Rz = np.eye(4)
            Rz[:3, :3] = [[np.cos(q), -np.sin(q), 0], [np.sin(q), np.cos(q), 0], [0, 0, 1]]
            worst_joint = max(
                worst_joint, float(np.linalg.norm(rel[:2, 3]))
            )  # offset across the joint axis
            worst_along = max(
                worst_along, float(abs(rel[2, 3]))
            )  # offset along it, which does not move the axis
            worst_tilt = max(worst_tilt, float(np.degrees(np.arccos(np.clip(rel[2, 2], -1, 1)))))
            T_world[link] = base_T @ Rz
            T_match[link] = frames[0]
            q_cad[jn] = q
            parent = link
    say(
        f"link frames: two independent anchor parts agree within {worst_anchor * 1e3:.3f} mm (rotation counted at a 0.1 m arm)"
    )
    say(
        f"joints: every joint axis in the STEP lies within {worst_joint * 1e3:.3f} mm of the approved axis, tilted by at most {worst_tilt:.4f} deg; "
        f"parts sit up to {worst_along * 1e3:.2f} mm further along their pitch axes than before"
    )
    say(
        f"CAD pose on lf: coxa {np.degrees(q_cad['lf_coxa_yaw']):+.2f}, femur {np.degrees(q_cad['lf_femur_pitch']):+.2f}, tibia {np.degrees(q_cad['lf_tibia_pitch']):+.2f} deg"
    )
    assert worst_joint < 2e-4 and worst_tilt < 0.02 and worst_anchor < 2e-4, (
        "joint axes moved: kinematics changed, stop"
    )

    # ---- link assignment --------------------------------------------------------------------------------------
    def try_inherit(n, link):
        Ti = np.linalg.inv(T_match[link])
        c = Ti[:3, :3] @ n["c"] + Ti[:3, 3]
        best = None
        for o in old_parts[link]:
            if (
                o["used"]
                or abs(o["volume"] - n["volume"]) > VOL_TOL * max(o["volume"], 1e-12) + 1e-10
            ):
                continue
            dist = float(np.linalg.norm(o["c"] - c))
            if dist < POS_TOL and (best is None or dist < best[0]):
                best = (dist, o)
        return best[1] if best else None

    for n in new:
        if n["top"] in BODY_ASSEMBLIES:
            cands = ["body"]
        elif n["top"] == "LEG SUBASSY":
            leg = leg_of[n["path"][1]]
            n["leg"] = leg
            cands = [f"{leg}_coxa", f"{leg}_femur", f"{leg}_tibia", "body"]
        else:
            raise SystemExit(f"unknown top-level assembly {n['top']}")
        for link in cands:
            o = try_inherit(n, link)
            if o:
                o["used"] = True
                n.update(
                    link=link,
                    how="inherited",
                    old_id=o["id"],
                    mass=o["mass"] * (n["volume"] / o["volume"] if o["volume"] > 0 else 1.0),
                )
                break
        else:
            if n["top"] in BODY_ASSEMBLIES:
                n.update(link="body", how="body assembly")

    # motors: identify each motor instance, its housing-side link and output-side link
    motors = {}
    for n in new:
        if "RobStride 05 QDD 5.5N.m" in n["names"]:
            k = n["names"].index("RobStride 05 QDD 5.5N.m")
            key = tuple(
                n["ipath"][:k]
            )  # ipath has one entry fewer than path at the root, so this is the motor component
            mo = motors.setdefault(
                tuple(n["ipath"][: k + 1]),
                dict(
                    parts=[],
                    leg=n["leg"],
                    sub="coxa" if "COXA SUBASSY" in n["names"] else "femur",
                    flange_key=tuple(n["ipath"][:k]),
                ),
            )
            mo["parts"].append(n)
            n["motor"] = tuple(n["ipath"][: k + 1])
            n["output_side"] = OUTPUT_GROUP in " ".join(n["names"])
    for key, mo in motors.items():
        housing = next(p for p in mo["parts"] if p["name"] == "HOUSING")
        mo["housing"] = housing
        axis = housing["T"][:3, 2]
        if mo["sub"] == "coxa":
            mo["house_link"] = f"{mo['leg']}_coxa"
            mo["out_link"] = "body" if abs(axis[2]) > 0.9 else f"{mo['leg']}_femur"
        else:
            mo["house_link"], mo["out_link"] = f"{mo['leg']}_femur", f"{mo['leg']}_tibia"
        bearing = next(p for p in mo["parts"] if p["name"].startswith("6706__300001"))
        mo["axis_point"], mo["axis_dir"] = bearing["c"], axis / np.linalg.norm(axis)
    assert len(motors) == 18, len(motors)

    def nearest_motor(n):
        cands = [mo for mo in motors.values() if mo["leg"] == n["leg"]]

        def off_axis(mo):
            r = n["c"] - mo["axis_point"]
            return np.linalg.norm(r - (r @ mo["axis_dir"]) * mo["axis_dir"])

        return min(cands, key=off_axis)

    for n in new:
        if "link" in n:
            continue
        leg = n["leg"]
        sub = next((SUBASSEMBLY_RULES[x] for x in n["names"] if x in SUBASSEMBLY_RULES), None)
        if n["name"] in NAME_RULES:
            n.update(link=f"{leg}_{NAME_RULES[n['name']]}", how="part name")
        elif sub and "motor" not in n:
            n.update(link=f"{leg}_{sub}", how="rigid sub-assembly")
        elif "motor" in n:
            mo = motors[n["motor"]]
            n.update(
                link=mo["out_link"] if n["output_side"] else mo["house_link"], how="motor side"
            )
        elif n["name"] == "MOTOR FLANGE":
            mo = next(
                mo
                for mo in motors.values()
                if mo["flange_key"] == tuple(n["ipath"][: len(mo["flange_key"])])
            )
            n.update(link=mo["out_link"], how="motor output flange")
        elif n["name"] == "BEARING INSERT":
            n.update(link=nearest_motor(n)["out_link"], how="idler insert turns with the output")
        elif n["name"] == "MOTOR BEARING HOLDER" or is_bearing_body(n["name"]):
            n.update(link=nearest_motor(n)["house_link"], how="idler bearing on the housing side")
        elif "XT30 2+2 SLIM 90 DEG MIRROR" in n["names"]:
            mo = min(
                (mo for mo in motors.values() if mo["leg"] == leg),
                key=lambda mo: np.linalg.norm(mo["housing"]["c"] - n["c"]),
            )
            n.update(link=mo["house_link"], how="connector on the nearest motor housing")
    # fasteners left over: a screw sits in holes of the parts it clamps, so it takes the link of the part whose surface is nearest
    mesh_dir = os.path.join(out_dir, "meshes")
    tri_cache = {}

    def surface_distance(point_world, part):
        if part["shape"] not in tri_cache:
            tri_cache[part["shape"]] = (
                load_stl(os.path.join(mesh_dir, shapes[part["shape"]]["mesh"])) * 1e-3
            )
        tri = tri_cache[part["shape"]]
        Ti = np.linalg.inv(part["T"])
        p = Ti[:3, :3] @ point_world + Ti[:3, 3]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac, ap = b - a, c - a, p - a
        d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
        d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
        den = d00 * d11 - d01 * d01
        ok = den > 1e-24
        v = np.where(ok, (d11 * d20 - d01 * d21) / np.where(ok, den, 1), -1)
        w = np.where(ok, (d00 * d21 - d01 * d20) / np.where(ok, den, 1), -1)
        nrm = np.cross(ab, ac)
        plane = np.abs((ap * nrm).sum(1)) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)

        def seg(p0, p1):
            e = p1 - p0
            t = np.clip(((p - p0) * e).sum(1) / np.maximum((e * e).sum(1), 1e-30), 0, 1)
            return np.linalg.norm(p - (p0 + t[:, None] * e), axis=1)

        edge = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
        return float(np.where((v >= 0) & (w >= 0) & (v + w <= 1), plane, edge).min())

    solid = [
        n
        for n in new
        if "link" in n
        and not is_fastener(n["name"])
        and not n["merged"]
        and n["volume"] > 2e-7
        and shapes[n["shape"]].get("mesh")
    ]
    for n in new:
        if "link" in n:
            continue
        assert is_fastener(n["name"]), f"no rule for {n['name']} in {n['path']}"
        pool = [s_ for s_ in solid if s_.get("leg") == n["leg"] or s_["link"] == "body"]

        def box(s_):
            Ti = np.linalg.inv(s_["T"])
            return box_distance(Ti[:3, :3] @ n["c"] + Ti[:3, 3], shapes[s_["shape"]]["bbox"])

        near = [s_ for s_ in pool if box(s_) < 0.004]
        assert near, f"no part near fastener {n['name']} in {n['path']}"
        tgt = min(near, key=lambda s_: surface_distance(n["c"], s_))
        n.update(link=tgt["link"], how="fastener, nearest part surface", near=tgt["name"])

    # ---- masses -----------------------------------------------------------------------------------------------
    pd, kw = mat["part_density_kg_m3"], mat["keyword_density_kg_m3"]
    merged_vol = collections.Counter()
    for n in new:
        if n["merged"]:
            merged_vol[n["merged"]] += n["volume"]
    for n in new:
        if n["merged"]:
            n["density"] = mat["merged_mass_kg"][n["merged"]] / merged_vol[n["merged"]]
            n["mass"], n["mass_from"] = (
                n["density"] * n["volume"],
                "published kit mass spread by volume",
            )
        elif n["name"] in pd and "motor" not in n:
            n["density"], n["mass_from"] = pd[n["name"]], "materials.json"
            n["mass"] = n["density"] * n["volume"]
        elif "mass" in n:
            n["density"], n["mass_from"] = (
                (n["mass"] / n["volume"] if n["volume"] > 0 else 0.0),
                "approved part",
            )
        elif "motor" in n:
            n["density"], n["mass_from"] = mat["motor_body_density_kg_m3"], "motor body density"
            n["mass"] = n["density"] * n["volume"]
        elif is_bearing_body(n["name"]):
            n["density"], n["mass_from"] = mat["bearing_density_kg_m3"], "bearing steel"
            n["mass"] = n["density"] * n["volume"]
        else:
            hit = next((d for k, d in kw if k in n["name"].upper()), None)
            assert hit is not None, f"no density for {n['name']}"
            n["density"], n["mass_from"] = hit, "fastener material in its name"
            n["mass"] = n["density"] * n["volume"]

    # motor correction: bring each motor to its nominal mass with a solid cylinder at the housing
    cyl = mat["motor_correction_cylinder"]
    additions = []
    for key, mo in motors.items():
        add = mat["motor_nominal_mass_kg"] - sum(p["mass"] for p in mo["parts"])
        r, h = cyl["radius_m"], cyl["height_m"]
        I_local = np.diag([add * (3 * r * r + h * h) / 12] * 2 + [add * r * r / 2])
        T = mo["housing"]["T"]
        additions.append(
            dict(
                link=mo["house_link"],
                mass=add,
                c=T[:3, :3] @ np.array(cyl["centre_in_housing_frame_m"]) + T[:3, 3],
                I=T[:3, :3] @ I_local @ T[:3, :3].T,
            )
        )
    say(
        f"motor correction: {min(a['mass'] for a in additions) * 1e3:.2f} to {max(a['mass'] for a in additions) * 1e3:.2f} g per motor (approved model: 128.80 g)"
    )

    # ---- aggregate per link, in link frames ---------------------------------------------------------------------
    links = {}
    for link in [entry["name"] for entry in old["links"]]:
        Ti = np.linalg.inv(T_world[link])
        Rl = Ti[:3, :3]
        items = []
        for n in new:
            if n["link"] == link and n["mass"] > 0:
                Iw = (
                    n["density"]
                    * n["T"][:3, :3]
                    @ np.array(shapes[n["shape"]]["inertia"])
                    @ n["T"][:3, :3].T
                )
                items.append((n["mass"], Rl @ n["c"] + Ti[:3, 3], Rl @ Iw @ Rl.T))
        for a in additions:
            if a["link"] == link:
                items.append((a["mass"], Rl @ a["c"] + Ti[:3, 3], Rl @ a["I"] @ Rl.T))
        M, com, I = aggregate(items)  # noqa: E741
        eig = np.linalg.eigvalsh(I)
        assert eig.min() > 0 and eig[0] + eig[1] >= eig[2] - 1e-12, f"{link}: inertia not physical"
        links[link] = dict(mass=M, com=com, inertia=I)

    # ---- report -----------------------------------------------------------------------------------------------
    old_links = {entry["name"]: entry for entry in old["links"]}
    say("\nPER-LINK MASS (kg) and centre-of-mass shift (mm), approved -> new")
    for kind in ("body", "coxa", "femur", "tibia"):
        names = [k for k in links if k.endswith(kind)]
        mo_, mn = (
            np.mean([old_links[k]["mass"] for k in names]),
            np.mean([links[k]["mass"] for k in names]),
        )
        shift = max(np.linalg.norm(links[k]["com"] - np.array(old_links[k]["com"])) for k in names)
        spread = max(links[k]["mass"] for k in names) - min(links[k]["mass"] for k in names)
        say(
            f"  {kind:6s} x{len(names)}: {mo_:.4f} -> {mn:.4f}  ({(mn - mo_) * 1e3:+.1f} g each, spread across legs {spread * 1e3:.2f} g, com shift up to {shift * 1e3:.2f} mm)"
        )
    say(
        f"  body centre of mass (m): {np.round(old_links['body']['com'], 4).tolist()} -> {np.round(links['body']['com'], 4).tolist()}"
    )
    total_new, total_old = (
        sum(entry["mass"] for entry in links.values()),
        sum(entry["mass"] for entry in old["links"]),
    )
    say(f"  TOTAL: {total_old:.4f} -> {total_new:.4f} kg ({(total_new - total_old) * 1e3:+.0f} g)")
    how = collections.Counter()
    how_mass = collections.Counter()
    for n in new:
        key = (
            "inherited from the approved part it coincides with"
            if n["how"] == "inherited"
            else n["how"]
        )
        how[key] += 1
        how_mass[key] += n["mass"]
    say("\nHOW EACH PART GOT ITS LINK (instances, kg):")
    for k, c in how.most_common():
        say(f"  {c:5d}  {how_mass[k]:8.4f}  {k}")
    unused = [o for parts in old_parts.values() for o in parts if not o["used"]]
    say(
        f"approved parts with no counterpart in the new CAD: {len(unused)} ({sum(o['mass'] for o in unused):.4f} kg)"
    )
    groups = collections.defaultdict(lambda: [0, 0.0, collections.Counter(), ""])
    for n in new:
        g = groups[
            n["merged"]
            or (
                "RobStride 05 bodies"
                if "motor" in n
                else "6803 bearing bodies"
                if is_bearing_body(n["name"])
                else n["name"]
            )
        ]
        g[0] += 1
        g[1] += n["mass"]
        g[2][n["link"].split("_")[-1]] += 1
        g[3] = n["mass_from"]
    fl = collections.defaultdict(collections.Counter)
    for n in new:
        if n["how"].startswith("fastener"):
            fl[(n["name"][:44], n.get("near", "")[:28])][n["link"]] += 1
    say("\nFASTENERS PLACED BY NEAREST SURFACE (screw, nearest part: links):")
    for k, c in sorted(fl.items()):
        say(
            f"  {k[0]:44s} -> {k[1]:28s} {dict(collections.Counter(x.split('_')[-1] for x in c.elements()))}"
        )
    say("\nMASS BY PART (instances, total kg, links, basis):")
    for k, g in sorted(groups.items(), key=lambda kv: -kv[1][1]):
        say(f"  {g[0]:5d} {g[1]:8.4f}  {k[:52]:52s} {dict(g[2])}  [{g[3]}]")
    say(f"  motor corrections: 18, {sum(a['mass'] for a in additions):.4f} kg")

    # ---- write model.json and the URDF --------------------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    model = dict(
        name="hexapod_mkii_step_20261122_candidate",
        source_step=os.path.basename(inv["source"]),
        base_model=old["name"],
        total_mass_kg=total_new,
        cad_pose=q_cad,
        materials=mat,
        links=[
            dict(name=k, mass=v["mass"], com=v["com"].tolist(), inertia=v["inertia"].tolist())
            for k, v in links.items()
        ],
        mass_additions=[dict(link=a["link"], mass_kg=a["mass"]) for a in additions],
        parts=[
            dict(
                name=n["name"],
                link=n["link"],
                mass=n["mass"],
                density=n["density"],
                volume=n["volume"],
                link_basis=n["how"],
                mass_basis=n["mass_from"],
                approved_part_id=n.get("old_id"),
                mesh=shapes[n["shape"]].get("mesh"),
                merged=n["merged"],
            )
            for n in new
        ],
    )
    json.dump(model, open(os.path.join(out_dir, "model.json"), "w"), indent=1)

    root = ET.parse(m.urdf_path).getroot()
    root.set("name", model["name"])
    for child in list(root):
        if child.tag is ET.Comment:
            root.remove(child)
    root.insert(
        0,
        ET.Comment(
            f" Candidate, not approved. Joints copied unchanged from {old['name']}; inertials and visuals rebuilt from {model['source_step']} on 2026-11-22. See CHANGES.md. "
        ),
    )

    def f(x):
        return f"{x:.12g}"

    merged_done = set()
    for link_el in root.findall("link"):
        name = link_el.get("name")
        for ch in list(link_el):
            link_el.remove(ch)
        L = links[name]
        inertial = ET.SubElement(link_el, "inertial")
        ET.SubElement(inertial, "origin", xyz=" ".join(f(x) for x in L["com"]), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f(L["mass"]))
        I = L["inertia"]  # noqa: E741
        ET.SubElement(
            inertial,
            "inertia",
            ixx=f(I[0, 0]),
            ixy=f(I[0, 1]),
            ixz=f(I[0, 2]),
            iyy=f(I[1, 1]),
            iyz=f(I[1, 2]),
            izz=f(I[2, 2]),
        )
        Ti = np.linalg.inv(T_world[name])
        k = 0
        for n in new:
            if n["link"] != name:
                continue
            if n["merged"]:
                grp = next(g for g in inv["merged"] if g["name"] == n["merged"])
                if grp["mesh"] in merged_done:
                    continue
                merged_done.add(grp["mesh"])
                Tp, mesh, color = Ti, grp["mesh"], [0.2, 0.2, 0.2]
            else:
                Tp, mesh, color = (
                    Ti @ n["T"],
                    shapes[n["shape"]]["mesh"],
                    shapes[n["shape"]].get("color") or [0.5, 0.5, 0.5],
                )
            for tag in ("visual", "collision"):
                el = ET.SubElement(link_el, tag, name=f"part_{k:04d}")
                ET.SubElement(
                    el,
                    "origin",
                    xyz=" ".join(f(x) for x in Tp[:3, 3]),
                    rpy=" ".join(f(x) for x in rpy_of(Tp[:3, :3])),
                )
                ET.SubElement(
                    ET.SubElement(el, "geometry"),
                    "mesh",
                    filename=f"meshes/{mesh}",
                    scale="0.001 0.001 0.001",
                )
                if tag == "visual":
                    ET.SubElement(
                        ET.SubElement(el, "material", name=f"{name}_{k:04d}"),
                        "color",
                        rgba=" ".join(f(x) for x in color) + " 1",
                    )
            k += 1
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(
        os.path.join(out_dir, model["name"] + ".urdf"), encoding="utf-8", xml_declaration=True
    )
    open(os.path.join(out_dir, "build_log.txt"), "w").write("\n".join(log) + "\n")
    say(f"\nwrote {model['name']}.urdf, model.json, build_log.txt in {out_dir}")


if __name__ == "__main__":
    main()
