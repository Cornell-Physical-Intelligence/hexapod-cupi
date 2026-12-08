"""Record the lidar's and the camera's mass properties from their meshes, so the URDF builds without those meshes.

Usage: python sensor_mass_properties.py <sensor_head/out>
Reads render_meshes/lidar.stl and camera.stl, which build_all.py writes after fetch_vendor_cad.py, checks their tops
against sensor_head.json and writes sensor_mass_properties.json in the same directory: the SHA-256 of
sensor_head.json and, per part, mass (kg), centre of mass (m) and inertia about it (kg m2), in the body frame.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

from add_sensor_head import ORIGIN_ABOVE_GROUND_MM, PARTS, part_properties, read_stl

TOPS = {"lidar.stl": "lidar_top", "camera.stl": "camera_top"}


def record(head_dir: str) -> dict:
    raw = open(os.path.join(head_dir, "sensor_head.json"), "rb").read()
    head = json.loads(raw)
    parts = {}
    for part in (p for p in PARTS if "shape" in p):
        tri = read_stl(os.path.join(head_dir, "render_meshes", part["mesh"]))
        top = tri[:, :, 2].max() + ORIGIN_ABOVE_GROUND_MM
        design = head["heights_above_ground"][TOPS[part["mesh"]]]
        if abs(top - design) > 0.1:
            raise ValueError(
                f"{part['mesh']} top is {top:.2f} mm above ground, design says {design}"
            )
        mass, com, inertia = part_properties(part, tri)
        parts[part["name"]] = dict(
            mass_kg=mass, centre_of_mass_m=com.tolist(), inertia_kg_m2=inertia.tolist()
        )
    return dict(sensor_head_json_sha256=hashlib.sha256(raw).hexdigest(), parts=parts)


def main() -> None:
    head_dir = sys.argv[1]
    properties = record(head_dir)
    with open(os.path.join(head_dir, "sensor_mass_properties.json"), "w") as f:
        json.dump(properties, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
