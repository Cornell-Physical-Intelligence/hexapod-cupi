"""Collect render geometry: the robot from the candidate URDF (walking stance) and the sensor head, as welded PLY meshes.

Usage: python export_scene.py <candidate.urdf> <stance.json> <sensor_head out dir> <scene dir> <dir with hexmodel.py>
Units: metres, body frame (Z up, origin 0.0978 m above ground).
"""

import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[5])
from hexmodel import Model, load_stl  # noqa: E402

GROUPS = [  # first match wins, on the mesh file name
    (
        "robot_nylon",
        (
            "top_enclosure",
            "bottom_enclosure",
            "battery_holder",
            "battery_strap",
            "first_joint_spacer",
            "jetson_mount",
            "nylon_loop",
        ),
    ),
    (
        "robot_aluminium",
        (
            "top_plate",
            "bottom_plate",
            "body_side_panel",
            "first_joint_top",
            "first_joint_bottom",
            "femur_first_stage",
            "tibia_attachment",
            "motor_flange",
            "motor_bearing_holder",
            "bearing_insert",
        ),
    ),
    ("robot_tibia", ("tibia_",)),
    ("robot_steel", ("m3_", "m4_", "pem_", "cirpattern", "revolve", "mirror", "3_16")),
    ("robot_dark", ("",)),  # motors, connectors, battery, Jetson
]


JETSON = {  # render material -> the material groups Onshape's Jetson model carries
    "jetson_pcb_black": ("carrier_board_black",),
    "jetson_pcb_green": ("green_board",),
    "jetson_black": (
        "black_plastic_and_chips",
        "black_anodised_aluminium",
        "black_anodised_aluminium_fan",
        "kit_plastic_base",
        "kit_wifi_antennas",
        "kit_wifi_antenna_cables",
        "jetson_header_strip",
        "dark_grey_plastic",
    ),
    "jetson_grey": ("grey", "grey_2", "warm_grey"),
    "jetson_steel": ("steel_small_parts", "steel_shells", "bright_steel", "kit_base_screws"),
    "jetson_gold": (
        "gold",
        "gold_contacts",
        "copper_brass",
        "jetson_header_pins",
        "kit_wifi_antenna_connectors",
    ),
    "jetson_white": ("white_plastic", "ivory_plastic"),
}


def write_ply(path, tri):
    """Binary PLY with welded vertices, so the renderer can smooth-shade curved faces."""
    v = tri.reshape(-1, 3).astype(np.float32)
    key = np.round(v.astype(np.float64) * 2e5).astype(np.int64)  # weld at 5 micrometres
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    verts, faces = v[idx], inv.reshape(-1, 3).astype(np.int32)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[ok]
    with open(path, "wb") as f:
        f.write(
            (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
                f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
            ).encode()
        )
        f.write(verts.astype("<f4").tobytes())
        rec = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"], rec["i"] = 3, faces
        f.write(rec.tobytes())
    return len(verts), len(faces)


def main():
    urdf, stance, head_dir, scene = sys.argv[1:5]
    os.makedirs(scene, exist_ok=True)
    m = Model(urdf_path=urdf, stance_path=stance)
    T = m.fk(m.q_nominal)
    jetson_dir = os.path.join(os.path.dirname(os.path.abspath(head_dir)), "robot_cad", "jetson")
    real_jetson = os.path.exists(os.path.join(jetson_dir, "jetson.json"))
    acc = {g: [] for g, _ in GROUPS}
    cache = {}
    for link, items in m.visuals.items():
        for path, Tv, scale in items:
            name = os.path.basename(path).lower()
            if real_jetson and "jetson_orin_nano_super_dev_kit_box" in name:
                continue  # the URDF carries the kit as a box; the scene uses the real one
            group = next(
                g
                for g, keys in GROUPS
                if any(name.startswith(k) or (k and k in name) for k in keys)
            )
            if path not in cache:
                cache[path] = load_stl(path)
            tri = cache[path] * scale
            Tw = T[link] @ Tv
            acc[group].append((tri @ Tw[:3, :3].T + Tw[:3, 3]).astype(np.float32))
    for g, parts in acc.items():
        if parts:
            nv, nf = write_ply(os.path.join(scene, g + ".ply"), np.concatenate(parts))
            print(f"{g:16s} {nf:9,d} triangles")
    if real_jetson:
        for mat, groups in JETSON.items():
            tris = [
                load_stl(os.path.join(jetson_dir, f"jetson_{g}.stl")) * 1e-3
                for g in groups
                if os.path.exists(os.path.join(jetson_dir, f"jetson_{g}.stl"))
            ]
            if tris:
                nv, nf = write_ply(os.path.join(scene, mat + ".ply"), np.concatenate(tris))
                print(f"{mat:16s} {nf:9,d} triangles")
    for stale in ("head_posts.ply", "head_washers.ply", "head_cover.ply"):
        if os.path.exists(os.path.join(scene, stale)):
            os.remove(os.path.join(scene, stale))
    for name in ("plate", "lidar", "camera", "screws", "cable_metal", "cable_livox", "cable_usb"):
        tri = load_stl(os.path.join(head_dir, "render_meshes", name + ".stl")) * 1e-3
        nv, nf = write_ply(os.path.join(scene, "head_" + name + ".ply"), tri)
        print(f"head_{name:11s} {nf:9,d} triangles")
    print("ground plane z =", -m.root_height)


if __name__ == "__main__":
    main()
