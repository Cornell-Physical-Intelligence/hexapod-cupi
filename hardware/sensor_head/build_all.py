"""Build the whole sensor head: plate, sensors, screws and both cables.

Usage: python build_all.py <out_dir> <vendor_cad_dir>
Runs after sensor_head.py (which writes the plate, its flat pattern and the modified side panel). Writes the full
assembly (STEP), cables.json and one STL per part for rendering and checks.
"""

import json
import os
import sys

import cadquery as cq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cables  # noqa: E402
import robot_parts as rp  # noqa: E402
import sensor_head as sh  # noqa: E402


def overlap(a, b):
    try:
        return round(a.intersect(b).val().Volume(), 3)
    except Exception as e:
        return f"boolean failed: {e}"


def main():
    out, vendor = sys.argv[1], sys.argv[2]
    plate = sh.build_plate()
    lidar, camera, _ = sh.load_sensors(vendor)
    mount_screws, small_screws = sh.hardware()
    cable_parts, cable_info = cables.build()
    screws = cables.group(mount_screws, small_screws)

    robot = {
        n: rp.placed(n)
        for n in (
            "TOP ENCLOSURE",
            "TOP PLATE",
            "BATTERY HOLDER",
            "LIPO 2000MAH 13S 48.1V BATTERY PACK",
            "JETSON MOUNT TOP",
            "JETSON MOUNT BASE",
        )
    }
    for i in range(len(rp.matrices("BODY SIDE PANEL LONG"))):
        robot[f"long side panel {i + 1}"] = rp.placed("BODY SIDE PANEL LONG", i)
    for i in range(len(rp.matrices("BODY SIDE PANEL SHORT"))):
        robot[f"short side panel {i + 1}"] = rp.placed("BODY SIDE PANEL SHORT", i)
    for i in range(len(rp.matrices("BATTERY STRAP"))):
        robot[f"battery strap {i + 1}"] = rp.placed("BATTERY STRAP", i)
    cable_info["overlap_mm3"] = {
        f"{c} in {n}": overlap(part, r)
        for c, part in (
            ("livox cable", cable_parts["cable_livox"]),
            ("usb cable", cable_parts["cable_usb"]),
        )
        for n, r in list(robot.items()) + [("sensor plate", plate)]
    }
    cable_info["overlap_mm3"].update(
        {f"sensor plate in {n}": overlap(plate, r) for n, r in robot.items()}
    )
    json.dump(cable_info, open(os.path.join(out, "cables.json"), "w"), indent=1)
    print("overlaps:", {k: v for k, v in cable_info["overlap_mm3"].items() if v})

    asm = cq.Assembly(name="sensor_head")
    asm.add(plate, name="plate", color=cq.Color(0.1, 0.1, 0.11))
    asm.add(lidar, name="livox_mid_360", color=cq.Color(0.08, 0.08, 0.09))
    asm.add(camera, name="orbbec_gemini_336", color=cq.Color(0.15, 0.15, 0.16))
    asm.add(screws, name="screws", color=cq.Color(0.1, 0.1, 0.1))
    asm.add(cable_parts["cable_metal"], name="livox_m12_nut", color=cq.Color(0.7, 0.7, 0.72))
    asm.add(
        cable_parts["cable_livox"], name="livox_splitter_cable", color=cq.Color(0.05, 0.05, 0.05)
    )
    asm.add(cable_parts["cable_usb"], name="orbbec_usb_cable", color=cq.Color(0.05, 0.05, 0.05))
    asm.save(os.path.join(out, "sensor_head_assembly.step"))
    mesh = os.path.join(out, "render_meshes")
    os.makedirs(mesh, exist_ok=True)
    for stale in ("posts.stl", "washers.stl", "cover.stl"):
        if os.path.exists(os.path.join(mesh, stale)):
            os.remove(os.path.join(mesh, stale))
    parts = dict(
        plate=(plate, 0.02, 0.1),
        lidar=(lidar, 0.05, 0.25),
        camera=(camera, 0.05, 0.25),
        screws=(screws, 0.02, 0.15),
        cable_metal=(cable_parts["cable_metal"], 0.02, 0.15),
        cable_livox=(cable_parts["cable_livox"], 0.03, 0.2),
        cable_usb=(cable_parts["cable_usb"], 0.03, 0.2),
    )
    for name, (obj, tol, ang) in parts.items():
        cq.exporters.export(
            obj, os.path.join(mesh, name + ".stl"), tolerance=tol, angularTolerance=ang
        )
    print("wrote the assembly and render meshes to", out)


if __name__ == "__main__":
    main()
