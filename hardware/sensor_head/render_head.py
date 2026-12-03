"""Render the sensor head on the robot with Blender's Cycles (bpy module).

Usage: python render_head.py <scene dir with .ply meshes> <out dir> [samples] [width]
Environment: VIEWS=hero,detail,... picks views; FINISH=black (default) or clear picks the plate finish;
COVER=off leaves the plastic cover out, to show the plate and the cables; HEAD=off leaves the whole sensor head out.
"""

import math
import os
import sys
import time

import bpy
from mathutils import Vector

scene_dir, out_dir = sys.argv[1], sys.argv[2]
SAMPLES = int(sys.argv[3]) if len(sys.argv) > 3 else 128
WIDTH = int(sys.argv[4]) if len(sys.argv) > 4 else 1800
GROUND_Z = -0.0978
t0 = time.time()

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name, color, metallic=0.0, roughness=0.5, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = roughness
    if coat and "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.08
    return m


FINISH = os.environ.get("FINISH", "black")
PLATE = {"black": ((0.022, 0.023, 0.026), 0.85, 0.42), "clear": ((0.78, 0.79, 0.81), 1.0, 0.40)}[
    FINISH
]  # Type II anodise

MATS = {
    "head_plate": material("plate_" + FINISH, *PLATE),
    "head_lidar": material("lidar_black", (0.012, 0.012, 0.014), 0.0, 0.22, coat=0.6),
    "head_camera": material("camera_grey", (0.07, 0.072, 0.078), 0.85, 0.36),
    "head_posts": material("post_black", (0.015, 0.015, 0.017), 0.9, 0.33),
    "head_washers": material("washer_steel", (0.55, 0.56, 0.58), 1.0, 0.3),
    "head_screws": material("screw_black", (0.02, 0.02, 0.022), 0.8, 0.4),
    "head_cover": material("cover_plastic", (0.040, 0.042, 0.047), 0.0, 0.50),
    "head_cable_livox": material("cable_rubber", (0.010, 0.010, 0.011), 0.0, 0.42),
    "head_cable_usb": material("cable_usb", (0.012, 0.012, 0.014), 0.0, 0.38),
    "head_cable_metal": material("m12_nut", (0.62, 0.63, 0.65), 1.0, 0.28),
    "robot_nylon": material("nylon_charcoal", (0.035, 0.037, 0.042), 0.0, 0.62),
    "robot_tibia": material("tibia_charcoal", (0.03, 0.032, 0.036), 0.0, 0.58),
    "robot_aluminium": material("robot_aluminium", (0.62, 0.63, 0.65), 1.0, 0.45),
    "robot_steel": material("steel", (0.50, 0.51, 0.53), 1.0, 0.32),
    "robot_dark": material("motor_dark", (0.045, 0.047, 0.055), 0.6, 0.42),
    "jetson_pcb_black": material("pcb_black", (0.012, 0.014, 0.013), 0.0, 0.42, coat=0.3),
    "jetson_pcb_green": material("pcb_green", (0.010, 0.110, 0.045), 0.0, 0.40, coat=0.3),
    "jetson_black": material("jetson_black", (0.018, 0.018, 0.020), 0.0, 0.45),
    "jetson_grey": material("jetson_grey", (0.22, 0.22, 0.23), 0.0, 0.5),
    "jetson_steel": material("jetson_steel", (0.62, 0.63, 0.65), 1.0, 0.30),
    "jetson_gold": material("jetson_gold", (0.83, 0.62, 0.22), 1.0, 0.30),
    "jetson_white": material("jetson_white", (0.75, 0.74, 0.70), 0.0, 0.5),
}

COVER = os.environ.get("COVER", "on") != "off"
HEAD = os.environ.get("HEAD", "on") != "off"
for name, mat in MATS.items():
    path = os.path.join(scene_dir, name + ".ply")
    if (
        not os.path.exists(path)
        or (name == "head_cover" and not COVER)
        or (name.startswith("head_") and not HEAD)
    ):
        continue
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(filepath=path)
    obj = (set(bpy.data.objects) - before).pop()  # the importer's selection is not reliable
    obj.name = name
    me = obj.data
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    try:
        me.set_sharp_from_angle(angle=math.radians(32))
    except Exception as e:  # older API: leave flat-shaded edges alone
        print("auto smooth unavailable:", e)
    me.materials.append(mat)
print(f"imported meshes in {time.time() - t0:.0f}s", flush=True)


# seamless backdrop: floor that curves up behind the robot, turned to face each view
def backdrop():
    prof = [(-8.0, 0.0), (1.4, 0.0)]
    r, n = 1.6, 24
    prof += [
        (1.4 + r * math.sin(a), r - r * math.cos(a))
        for a in (math.pi / 2 * i / n for i in range(1, n + 1))
    ]
    prof.append((1.4 + r, 9.0))
    verts = [(d, side, GROUND_Z + z) for d, z in prof for side in (-12.0, 12.0)]
    faces = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(prof) - 1)]
    me = bpy.data.meshes.new("backdrop")
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new("backdrop", me)
    scene.collection.objects.link(ob)
    me.materials.append(material("backdrop", (0.36, 0.38, 0.42), 0.0, 0.55))
    return ob


floor = backdrop()

world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.55, 0.60, 0.68, 1.0)
bg.inputs["Strength"].default_value = 0.35


def area_light(name, loc, target, power, size, color=(1, 1, 1)):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new(name, data)
    scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


area_light("key", (0.9, 1.1, 1.3), (0, 0.15, 0.05), 130, 1.0, (1.0, 0.96, 0.90))
area_light("fill", (-1.2, 0.6, 0.6), (0, 0.15, 0.05), 28, 1.8, (0.85, 0.92, 1.0))
area_light("rim", (-0.5, -1.0, 0.9), (0, 0.15, 0.08), 110, 0.7)
area_light("top", (0.0, 0.3, 1.4), (0, 0.15, 0.05), 45, 2.0)

cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = "GPU"
    print("devices:", [(d.name, d.type) for d in prefs.devices], flush=True)
except Exception as e:
    print("GPU not available, using CPU:", e, flush=True)
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass
scene.view_settings.exposure = -0.75

VIEWS = {  # name: (camera position, look-at, focal length mm, aspect)
    "hero": ((0.72, 0.95, 0.50), (0.0, 0.08, 0.015), 50, 1.6),
    "detail": ((0.42, 0.54, 0.26), (0.0, 0.135, 0.072), 58, 1.5),
    "side": ((1.05, 0.150, 0.085), (0.0, 0.150, 0.045), 100, 1.6),
    "top": ((0.0, 0.0, 1.45), (0.0, -0.0005, 0.05), 105, 0.72),
    "inside": ((0.30, -0.36, 0.52), (0.0, 0.06, 0.03), 50, 1.5),
    "bay": ((0.17, -0.11, 0.33), (0.015, 0.085, 0.0), 58, 1.5),
    "jetson": ((0.21, -0.03, 0.34), (0.0, 0.122, 0.005), 62, 1.5),
    "front": ((0.0, 1.15, 0.20), (0.0, 0.0, 0.03), 60, 1.9),
}
only = os.environ.get("VIEWS")
for name, (loc, target, focal, aspect) in VIEWS.items():
    if only and name not in only.split(","):
        continue
    cam.location = loc
    floor.rotation_euler = (
        0,
        0,
        math.atan2(target[1] - loc[1], target[0] - loc[0]),
    )  # the curve sits behind the robot
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    cam_data.lens = focal
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, int(WIDTH / aspect)
    scene.render.filepath = os.path.join(
        out_dir,
        f"render_{name}{'' if FINISH == 'black' else '_' + FINISH}{'_robot' if not HEAD else ('' if COVER else '_open')}.png",
    )
    t1 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"rendered {name} in {time.time() - t1:.0f}s -> {scene.render.filepath}", flush=True)
print(f"done in {time.time() - t0:.0f}s")
