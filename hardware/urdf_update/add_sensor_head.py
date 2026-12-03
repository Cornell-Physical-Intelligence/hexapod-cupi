"""Add the sensor head to the candidate URDF: plate, Mid-360, Gemini 336, screws and cables.

Usage: python add_sensor_head.py <candidate.urdf> <sensor_head/out> <output.urdf>

The parts join the body link with their CAD meshes and mass, so the 19 links with mass and the
18 moving joints stay as they are. Two massless links on fixed joints, mid360 and gemini_336,
mark the sensor frames. Mass and inertia come from the full meshes. Their copies beside the output
stay within MAX_FACES, vertex-clustered when larger. A JSON record is written.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
from mass_props import aggregate, mesh_props

ORIGIN_ABOVE_GROUND_MM = 97.8
MAX_FACES = 200_000  # constraint: MuJoCo's STL decoder rejects a mesh with more faces
PARTS = (
    dict(
        name="sensor_head_plate",
        mesh="plate.stl",
        density=2680.0,
        collision=True,
        rgba="0.78 0.79 0.8 1",
        basis="5052 aluminium at 2680 kg/m3 times the mesh volume",
    ),
    dict(
        name="sensor_head_mid360",
        mesh="lidar.stl",
        mass=0.265,
        collision=True,
        rgba="0.12 0.12 0.13 1",
        basis="Livox's 265 g, spread evenly over the CAD volume",
    ),
    dict(
        name="sensor_head_gemini_336",
        mesh="camera.stl",
        mass=0.099,
        collision=True,
        rgba="0.16 0.16 0.17 1",
        basis="Orbbec's 99 g, spread evenly over the CAD volume",
    ),
    dict(
        name="sensor_head_screws",
        mesh="screws.stl",
        density=8040.0,
        collision=False,
        rgba="0.6 0.6 0.62 1",
        basis="18-8 stainless at 8040 kg/m3 times the mesh volume",
    ),
    dict(
        name="sensor_head_mid360_cable",
        mesh="cable_livox.stl",
        density=1500.0,
        collision=False,
        rgba="0.08 0.08 0.08 1",
        basis="assumed 1500 kg/m3 times the mesh volume",
    ),
    dict(
        name="sensor_head_mid360_plug",
        mesh="cable_metal.stl",
        density=1500.0,
        collision=False,
        rgba="0.6 0.6 0.62 1",
        basis="assumed 1500 kg/m3 times the mesh volume",
    ),
    dict(
        name="sensor_head_gemini_336_cable",
        mesh="cable_usb.stl",
        density=1500.0,
        collision=False,
        rgba="0.08 0.08 0.08 1",
        basis="assumed 1500 kg/m3 times the mesh volume",
    ),
)


def read_stl(path: str) -> np.ndarray:
    """Binary STL -> (n, 3, 3) triangle vertices."""
    with open(path, "rb") as f:
        f.seek(80)
        n = int(np.frombuffer(f.read(4), "<u4")[0])
        rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        return np.frombuffer(f.read(n * rec.itemsize), rec, count=n)["v"].astype(np.float64)


def cluster_vertices(tri: np.ndarray, cell: float) -> np.ndarray:
    """Merge the vertices in each grid cell of the given size; drop the faces that collapse or repeat."""
    pts = tri.reshape(-1, 3)
    keys = np.floor((pts - pts.min(axis=0)) / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    count = np.bincount(inverse).astype(np.float64)
    centre = np.stack([np.bincount(inverse, pts[:, k]) for k in range(3)], axis=1) / count[:, None]
    faces = inverse.reshape(-1, 3)
    faces = faces[
        (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    ]
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return centre[faces[np.sort(first)]]


def limit_faces(tri: np.ndarray, limit: int) -> np.ndarray:
    """The mesh unchanged if it fits the limit, else vertex-clustered on the finest grid that fits."""
    if len(tri) <= limit:
        return tri
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
    cell = 0.5 * float(np.sqrt(area / limit))
    best = cluster_vertices(tri, cell)
    if len(best) <= limit:
        coarse, fine = cell, cell / 1.5
        for _ in range(40):
            if len(out := cluster_vertices(tri, fine)) > limit:
                break
            coarse, fine, best = fine, fine / 1.5, out
        else:
            return best
    else:
        fine, coarse = cell, cell * 1.5
        while len(best := cluster_vertices(tri, coarse)) > limit:
            fine, coarse = coarse, coarse * 1.5
    for _ in range(8):
        middle = 0.5 * (fine + coarse)
        if len(out := cluster_vertices(tri, middle)) <= limit:
            coarse, best = middle, out
        else:
            fine = middle
    return best


def write_stl(path: str, tri: np.ndarray) -> None:
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    rec = np.zeros(len(tri), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = normal, tri
    with open(path, "wb") as f:
        f.write(b"add_sensor_head.py: vertex-clustered copy".ljust(80, b" "))
        f.write(np.uint32(len(tri)).tobytes())
        f.write(rec.tobytes())


def sensor_frames(head: dict) -> list[dict]:
    """The two sensor frames in the body frame, from the numbers sensor_head.py recorded."""
    lens = head["lens"]
    return [
        dict(
            name="mid360",
            xyz=[
                0.0,
                head["lidar_axis_y"] * 1e-3,
                (head["lidar_origin_above_ground"] - ORIGIN_ABOVE_GROUND_MM) * 1e-3,
            ],
            rpy=[0.0, 0.0, 0.0],
            meaning="Mid-360 optical origin on its axis; axes parallel to the body frame",
        ),
        dict(
            name="gemini_336",
            xyz=[0.0, lens["y"] * 1e-3, (lens["above_ground"] - ORIGIN_ABOVE_GROUND_MM) * 1e-3],
            rpy=[-math.radians(lens["pitch_down_deg"]), 0.0, 0.0],
            meaning="centre of the Gemini 336 front window; +Y is the view direction, "
            f"{lens['pitch_down_deg']:g} deg below level; +X parallel to body +X",
        ),
    ]


def part_properties(part: dict, tri_mm: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass (kg), centre of mass (m) and inertia about it (kg m2) of one part, in the body frame."""
    volume, com, unit_inertia = mesh_props(tri_mm * 1e-3)
    density = part["density"] if "density" in part else part["mass"] / volume
    return density * volume, com, density * unit_inertia


def read_inertial(link: ET.Element) -> tuple[float, np.ndarray, np.ndarray]:
    el = link.find("inertial")
    i = {k: float(v) for k, v in el.find("inertia").attrib.items()}
    tensor = np.array(
        [
            [i["ixx"], i["ixy"], i["ixz"]],
            [i["ixy"], i["iyy"], i["iyz"]],
            [i["ixz"], i["iyz"], i["izz"]],
        ]
    )
    com = np.array([float(v) for v in el.find("origin").get("xyz").split()])
    return float(el.find("mass").get("value")), com, tensor


def write_inertial(link: ET.Element, mass: float, com: np.ndarray, tensor: np.ndarray) -> None:
    def text(x):
        return f"{x:.12g}"

    el = link.find("inertial")
    el.find("origin").set("xyz", " ".join(text(x) for x in com))
    el.find("mass").set("value", text(mass))
    for key, (r, c) in dict(
        ixx=(0, 0), ixy=(0, 1), ixz=(0, 2), iyy=(1, 1), iyz=(1, 2), izz=(2, 2)
    ).items():
        el.find("inertia").set(key, text(tensor[r, c]))


def add_mesh(link: ET.Element, tag: str, name: str, filename: str, rgba: str | None) -> None:
    el = ET.SubElement(link, tag, name=name)
    ET.SubElement(el, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(
        ET.SubElement(el, "geometry"), "mesh", filename=filename, scale="0.001 0.001 0.001"
    )
    if rgba:
        ET.SubElement(ET.SubElement(el, "material", name=name), "color", rgba=rgba)


def check_against_design(head: dict, meshes: dict[str, np.ndarray], plate_mass: float) -> None:
    """Stop if the meshes are not the ones sensor_head.json describes."""
    tops = head["heights_above_ground"]
    for mesh, key in (("lidar.stl", "lidar_top"), ("camera.stl", "camera_top")):
        top = meshes[mesh][:, :, 2].max() + ORIGIN_ABOVE_GROUND_MM
        if abs(top - tops[key]) > 0.1:
            raise ValueError(f"{mesh} top is {top:.2f} mm above ground, design says {tops[key]}")
    if abs(plate_mass * 1e3 - head["plate_mass_g"]) > 0.5:
        raise ValueError(f"plate is {plate_mass * 1e3:.1f} g, design says {head['plate_mass_g']}")


def main() -> None:
    source, head_dir, target = sys.argv[1:4]
    name = os.path.splitext(os.path.basename(target))[0]
    mesh_dir = os.path.join(os.path.dirname(os.path.abspath(target)), "meshes")
    head = json.load(open(os.path.join(head_dir, "sensor_head.json")))
    tree = ET.parse(source, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    root = tree.getroot()
    body = root.find("link[@name='body']")
    mass_before = sum(float(m.get("value")) for m in root.iter("mass"))
    body_before = read_inertial(body)

    meshes = {
        p["mesh"]: read_stl(os.path.join(head_dir, "render_meshes", p["mesh"])) for p in PARTS
    }
    items, record = [body_before], []
    for part in PARTS:
        mass, com, inertia = part_properties(part, meshes[part["mesh"]])
        items.append((mass, com, inertia))
        filename = "sensor_head_" + part["mesh"]
        if len(meshes[part["mesh"]]) <= MAX_FACES:
            shutil.copyfile(
                os.path.join(head_dir, "render_meshes", part["mesh"]),
                os.path.join(mesh_dir, filename),
            )
        else:
            write_stl(
                os.path.join(mesh_dir, filename), limit_faces(meshes[part["mesh"]], MAX_FACES)
            )
        add_mesh(body, "visual", part["name"], "meshes/" + filename, part["rgba"])
        if part["collision"]:
            add_mesh(body, "collision", part["name"], "meshes/" + filename, None)
        record.append(
            dict(
                name=part["name"],
                mesh="meshes/" + filename,
                mass_kg=round(mass, 6),
                centre_of_mass_m=[round(float(v), 5) for v in com],
                collision=part["collision"],
                mass_basis=part["basis"],
            )
        )
    check_against_design(head, meshes, record[0]["mass_kg"])

    mass, com, inertia = aggregate(items)
    eig = np.linalg.eigvalsh(inertia)
    if eig.min() <= 0 or eig[0] + eig[1] < eig[2] - 1e-12:
        raise ValueError("body inertia is not physical")
    write_inertial(body, mass, com, inertia)

    frames = sensor_frames(head)
    for frame in frames:
        ET.SubElement(root, "link", name=frame["name"])
        joint = ET.SubElement(root, "joint", name="body_to_" + frame["name"], type="fixed")
        ET.SubElement(joint, "parent", link="body")
        ET.SubElement(joint, "child", link=frame["name"])
        ET.SubElement(
            joint,
            "origin",
            xyz=" ".join(f"{v:.12g}" for v in frame["xyz"]),
            rpy=" ".join(f"{v:.12g}" for v in frame["rpy"]),
        )

    root.set("name", name)
    for child in root:
        if child.tag is ET.Comment:
            child.text = (
                child.text.rstrip()
                + " Sensor head added by add_sensor_head.py: plate, Mid-360, Gemini 336, screws "
                "and cables in the body link; frames mid360 and gemini_336 on fixed joints. "
            )
            break
    ET.indent(root, space="  ")
    tree.write(target, encoding="utf-8", xml_declaration=True)

    summary = dict(
        name=name,
        base_urdf=os.path.basename(source),
        base_urdf_sha256=hashlib.sha256(open(source, "rb").read()).hexdigest(),
        total_mass_kg=dict(
            before=round(mass_before, 6), after=round(mass_before + mass - body_before[0], 6)
        ),
        body=dict(
            mass_kg=dict(before=round(body_before[0], 6), after=round(mass, 6)),
            centre_of_mass_m=dict(
                before=[round(float(v), 5) for v in body_before[1]],
                after=[round(float(v), 5) for v in com],
            ),
        ),
        sensor_head_mass_kg=round(mass - body_before[0], 6),
        sensor_head_parts=record,
        frames=frames,
        frame_convention="body frame: Z up, origin 97.8 mm above the ground in the walking "
        "stance; the sensor head faces +Y, the Jetson end",
    )
    json.dump(summary, open(os.path.splitext(target)[0] + ".json", "w"), indent=1)
    total = summary["total_mass_kg"]
    print(f"{name}: {total['before']:.3f} -> {total['after']:.3f} kg")
    for row in record:
        print(f"  {row['name']:30s} {row['mass_kg'] * 1e3:7.1f} g  {row['mass_basis']}")


if __name__ == "__main__":
    main()
