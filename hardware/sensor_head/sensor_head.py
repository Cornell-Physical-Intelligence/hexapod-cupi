"""Low-profile sensor head for the MKII hexapod: one 5052 plate carrying a Livox Mid-360 and an Orbbec Gemini 336.

The plate is a yoke: a spine as wide as the camera, with the lidar on it and its front end turned up to carry the
camera, and one strap each side that crosses the deck ring square to the side wall and folds down outside it. Each
strap bolts into two new PEM nuts in the wall of a long front side panel. Nothing on the top or bottom plates changes.

Usage: python sensor_head.py <out_dir> <vendor_cad_dir>
All dimensions in millimetres, in the robot's body frame: X lateral, Y toward the Jetson end (the front), Z up, origin 97.8 mm above ground.
Writes the formed plate and the modified side panel (STEP), the plate's flat pattern (DXF with bend lines) and sensor_head.json.
"""

from __future__ import annotations

import json
import math
import os
import sys

import cadquery as cq
import ezdxf
import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.gp import gp_Pnt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_parts as rp  # noqa: E402

# ---- SendCutSend, 5052 H32, 0.125 in (their published bend table and 5052 design rules) -------------------------
T = 3.175  # thickness
R_IN = 3.175  # effective inside bend radius
K = 0.44  # K-factor
DIE = 16.0  # die width (0.630 in): cut features stay at least DIE / 2 from a bend centreline
MIN_FLANGE = 12.09  # minimum formed flange (0.476 in)
MIN_CUT = T  # smallest hole or slot width
EDGE = 2 * T  # hole edge to part edge

# ---- robot ------------------------------------------------------------------------------------------------------
ORIGIN_ABOVE_GROUND = 97.8
DECK_TOP = 61.5  # top face of the nylon top enclosure
PANEL = rp.matrices("BODY SIDE PANEL LONG")[
    rp.instance_at("BODY SIDE PANEL LONG", 1, 1)
]  # the right front long panel
PANEL_WALL_Y = -28.0  # panel frame: outer face of its wall; the flanges run in to y = 0
WALL_N = PANEL[:3, :3] @ np.array(
    [0.0, -1.0, 0.0]
)  # outward normal of that wall, in the body frame
WALL_U = PANEL[:3, :3] @ np.array([1.0, 0.0, 0.0])  # along the wall, toward the front

# ---- new PEM nuts in the walls of the long panels (the only change to the robot) ----------------------------------
NUT_X = (6.0, 26.0)  # panel frame, along the wall; repeated at -x so one panel fits both sides
NUT_Z = 15.0  # panel frame, above the wall's mid height: as high as the panel's own bend allows
NUT_HOLE = 4.22  # hole for an M3 self-clinching nut (PEM S-M3)

# ---- sensors ----------------------------------------------------------------------------------------------------
LENS_Y, LENS_ABOVE_GROUND, PITCH = (
    200.0,
    174.5,
    25.0,
)  # from low_profile_study.py: set back over the deck's end rim
CAM_BACK_Z, CAM_FRONT_Z, CAM_HALF_H = (
    -18.65,
    12.0,
    12.51,
)  # Gemini 336 housing: back face, front window, half height
CAM_M3_X = 22.5  # two M3 threads on the back, 45 mm apart
CAM_USB = (-34.2, 0.0, -13.33)  # camera frame: where the USB-C plug's body starts, pointing -x
LIDAR_BASE_Y, LIDAR_ORIGIN_UP = (
    -25.93,
    47.0,
)  # Mid-360 CAD frame: underside; optical origin above underside
LIDAR_FRONT, LIDAR_REAR = 32.4, 40.3  # body ahead of its axis; connector behind it
LIDAR_PLUG = (32.4, -11.67)  # Mid-360 CAD frame: face the M12 plug seats on (x), connector axis (y)
LIDAR_HOLES = [
    (24.0, 18.0),
    (24.0, -18.0),
    (-24.0, 18.0),
    (-24.0, -18.0),
]  # 4 x M3, 48 x 36 mm, in its x/z
LIDAR_GAP = 2.0  # lidar body to the start of the tongue's bend

# ---- plate ------------------------------------------------------------------------------------------------------
TAB_W = 45.0  # half width of the spine and of the camera tongue: the camera's own width
TAB_PAST_HOLES = (
    11.0  # tongue beyond the camera's screw line; it stops 1.5 mm below the camera's top edge
)
ROUND_IN, ROUND_OUT = 16.0, 10.0  # radii on inside and outside corners of the outline
FLANGE_X = (
    -2.5,
    34.5,
)  # each strap and its down flange along the wall, panel frame; clear of the front leg's swing
FLANGE_GAP = 0.3  # flange inner face to the wall
FLANGE_BOTTOM = 33.85  # body frame z of the flange's lower edge
FLANGE_HOLE = 3.9  # M3 clearance, loose enough to let the plate settle on the ring

Z_BOT = DECK_TOP  # the plate lies on the deck ring
Z_TOP = Z_BOT + T
BEND = 90.0 - PITCH  # the tongue is bent up by this much
B, P = math.radians(BEND), math.radians(PITCH)
BA = B * (R_IN + K * T)  # bend allowance, tongue
BA90 = math.pi / 2 * (R_IN + K * T)  # bend allowance, the two down flanges
APEX_SETBACK = (R_IN + T) * math.tan(B / 2)  # outside tangent point to the outside apex


def derive():
    """Place the bend so the camera's front window lands on the chosen lens point."""
    lens_z = LENS_ABOVE_GROUND - ORIGIN_ABOVE_GROUND
    depth = CAM_FRONT_Z - CAM_BACK_Z
    back_y, back_z = (
        LENS_Y - depth * math.cos(P),
        lens_z + depth * math.sin(P),
    )  # centre of the camera's back face
    along = (back_z - Z_BOT) / math.sin(B)  # from the outside apex, up the tongue
    y_t = back_y - along * math.cos(B) - APEX_SETBACK  # where the flat ends
    return y_t, along - APEX_SETBACK


Y_T, CAM_S = derive()
TAB_LEN = CAM_S + TAB_PAST_HOLES
AXIS = (0.0, Y_T, Z_TOP + R_IN)  # tongue bend axis, parallel to X
LIDAR_Y = math.floor(
    Y_T - LIDAR_GAP - LIDAR_FRONT
)  # lidar axis: as close behind the tongue as it fits
FLANGE_MID = sum(FLANGE_X) / 2
FLANGE_HALF = (FLANGE_X[1] - FLANGE_X[0]) / 2
FLANGE_FLAT = Z_BOT - R_IN - FLANGE_BOTTOM  # straight part of the down flange, below its bend
NUT_WORLD_Z = float(PANEL[2, 3]) + NUT_Z


def wall_point(xl, inset=0.0):
    """A point on the wall's outer face at mid height (panel x = xl), moved `inset` toward the inside of the body."""
    p = PANEL @ np.array([xl, PANEL_WALL_Y, 0.0, 1.0])
    return p[:2] - inset * WALL_N[:2]


TANGENT_INSET = R_IN - FLANGE_GAP  # the flange's bend starts this far inside the wall's outer face
SADDLE_ORIGIN = wall_point(FLANGE_MID, TANGENT_INSET)  # middle of the right bend's tangent line
SADDLE_ANGLE = math.degrees(
    math.atan2(-WALL_U[1], -WALL_U[0])
)  # local x runs back along the wall, local y outward


def to_wall(obj, mirror=False):
    """Wall frame (x back along the wall, y outward, z up, origin on the right tangent line) -> body frame."""
    obj = obj.rotate((0, 0, 0), (0, 0, 1), SADDLE_ANGLE).translate(
        (SADDLE_ORIGIN[0], SADDLE_ORIGIN[1], 0)
    )
    return obj.mirror("YZ") if mirror else obj


def wall_xy(lx, ly, mirror=False):
    a = math.radians(SADDLE_ANGLE)
    x = SADDLE_ORIGIN[0] + lx * math.cos(a) - ly * math.sin(a)
    y = SADDLE_ORIGIN[1] + lx * math.sin(a) + ly * math.cos(a)
    return (-x if mirror else x, y)


_A = wall_xy(FLANGE_HALF, 0.0)
REAR_Y = _A[1] - _A[0] * float(
    WALL_N[1] / WALL_N[0]
)  # where the two straps' rear edges meet, on the centreline


def strap_at_spine(lx):
    """Where a strap edge (wall frame x = lx) meets the spine's side, body x = TAB_W."""
    a = math.radians(SADDLE_ANGLE)
    ly = (SADDLE_ORIGIN[0] + lx * math.cos(a) - TAB_W) / math.sin(a)
    return wall_xy(lx, ly)


def outline_points():
    """Outer corners (top view). The straps' rear edges run on to meet on the centreline, so the back of the plate is
    one shallow chevron from wall to wall; their front edges turn into the spine, which runs forward to the camera.
    The straps overshoot the walls and the spine overshoots the tongue's bend; both are cut off square afterwards."""
    right = [
        wall_xy(FLANGE_HALF, 12.0),
        wall_xy(-FLANGE_HALF, 12.0),
        strap_at_spine(-FLANGE_HALF),
        (TAB_W, Y_T + 30.0),
    ]
    return [(0.0, REAR_Y)] + right + [(-x, y) for x, y in reversed(right)]


def rounded(points, z=0.0, r_in=ROUND_IN, r_out=ROUND_OUT):
    """Extruded outline with inside corners rounded to r_in and outside corners to r_out."""
    w = cq.Workplane("XY").workplane(offset=z).polyline(points).close()
    if r_in:
        w = w.offset2D(r_in).offset2D(-r_in)
    if r_out:
        w = w.offset2D(-r_out).offset2D(r_out)
    return w.extrude(T)


def slab(x0, x1, y0, y1, z, h=T):
    """Axis-aligned block from z up by h."""
    return (
        cq.Workplane("XY")
        .workplane(offset=z)
        .moveTo(x0, y0)
        .lineTo(x1, y0)
        .lineTo(x1, y1)
        .lineTo(x0, y1)
        .close()
        .extrude(h)
    )


def drill(body, x, y, d, z):
    return body.cut(
        cq.Workplane("XY").workplane(offset=z - 1).center(x, y).circle(d / 2).extrude(T + 2)
    )


def shelf_holes():
    """Round holes in the flat part: the lidar's four screws."""
    return [(-hz, LIDAR_Y - hx, 3.4) for hx, hz in LIDAR_HOLES]


def frame(z):
    """Everything that stays flat: spine and straps, cut off square at each bend."""
    body = rounded(outline_points(), z)
    for mirror in (False, True):
        body = body.cut(to_wall(slab(-200, 200, 0.0, 60.0, z - 1, T + 2), mirror))
    body = body.cut(slab(-200, 200, Y_T, Y_T + 100, z - 1, T + 2))
    for x, y, d in shelf_holes():
        body = drill(body, x, y, d, z)
    return body.clean()


def tongue_flat(y0, z):
    """The tongue beyond the bend, lying flat from y0, with the camera's two holes."""
    pts = [(-TAB_W, y0 - 30), (TAB_W, y0 - 30), (TAB_W, y0 + TAB_LEN), (-TAB_W, y0 + TAB_LEN)]
    body = rounded(pts, z, r_in=0, r_out=6.0).intersect(slab(-200, 200, y0, y0 + 300, z))
    for x in (CAM_M3_X, -CAM_M3_X):
        body = drill(body, x, y0 + CAM_S, 3.4, z)
    return body


def bend_solid():
    mid = (Z_BOT + Z_TOP) / 2
    prof = cq.Workplane("XZ", origin=(0, Y_T, 0)).center(0, mid).rect(2 * TAB_W, T)
    return prof.revolve(BEND, (-1, Z_TOP + R_IN - mid, 0), (1, Z_TOP + R_IN - mid, 0))


def rot_about_bend(obj, angle):
    return obj.rotate(AXIS, (AXIS[0] + 1, AXIS[1], AXIS[2]), angle)


def rotate_point(y, z, angle_deg):
    a = math.radians(angle_deg)
    dy, dz = y - AXIS[1], z - AXIS[2]
    return AXIS[1] + dy * math.cos(a) - dz * math.sin(a), AXIS[2] + dy * math.sin(
        a
    ) + dz * math.cos(a)


def formed_tongue():
    return rot_about_bend(tongue_flat(Y_T, Z_BOT), BEND)


def saddle(mirror=False):
    """One strap's 90 degree bend and the flange that hangs outside the wall, with two M3 holes."""
    cz = Z_BOT - R_IN  # bend axis height; the bend is below the plate
    arc = (
        cq.Workplane("YZ")
        .moveTo(0, cz + R_IN)
        .lineTo(0, cz + R_IN + T)
        .threePointArc(
            ((R_IN + T) * math.sin(math.pi / 4), cz + (R_IN + T) * math.cos(math.pi / 4)),
            (R_IN + T, cz),
        )
        .lineTo(R_IN, cz)
        .threePointArc(
            (R_IN * math.sin(math.pi / 4), cz + R_IN * math.cos(math.pi / 4)), (0, cz + R_IN)
        )
        .close()
        .extrude(FLANGE_HALF, both=True)
    )
    flat = (
        cq.Workplane("XZ", origin=(0, R_IN + T, 0))
        .polyline(
            [
                (-FLANGE_HALF, cz),
                (FLANGE_HALF, cz),
                (FLANGE_HALF, cz - FLANGE_FLAT),
                (-FLANGE_HALF, cz - FLANGE_FLAT),
            ]
        )
        .close()
    )
    flat = (
        flat.offset2D(-6.0)
        .offset2D(6.0)
        .extrude(T)
        .union(
            cq.Workplane("XY")
            .workplane(offset=cz - 8.0)
            .center(0, R_IN + T / 2)
            .rect(2 * FLANGE_HALF, T)
            .extrude(8.0)
        )
    )
    for xl in NUT_X:
        flat = flat.cut(
            cq.Workplane("XZ", origin=(FLANGE_MID - xl, R_IN + T + 5.0, NUT_WORLD_Z))
            .circle(FLANGE_HOLE / 2)
            .extrude(T + 10.0)
        )
    return to_wall(arc.union(flat), mirror)


def build_plate():
    plate = frame(Z_BOT).union(bend_solid()).union(formed_tongue())
    for mirror in (False, True):
        plate = plate.union(saddle(mirror))
    return plate.clean()


def flange_flat(z, mirror):
    """A down flange unrolled into the plate's plane: its bend allowance, then the straight part, with its holes."""
    length = BA90 + FLANGE_FLAT
    pts = [
        (-FLANGE_HALF, -20.0),
        (FLANGE_HALF, -20.0),
        (FLANGE_HALF, length),
        (-FLANGE_HALF, length),
    ]
    body = rounded(pts, z, r_in=0, r_out=6.0).intersect(slab(-200, 200, -0.01, 300, z))
    drop = Z_BOT - R_IN - NUT_WORLD_Z  # hole centre below the end of the bend
    for xl in NUT_X:
        body = drill(body, FLANGE_MID - xl, BA90 + drop, FLANGE_HOLE, z)
    return to_wall(body, mirror)


def flat_pattern(path):
    """Developed flat pattern with the three bend lines on a dashed layer."""
    flat = (
        frame(0.0)
        .union(slab(-TAB_W, TAB_W, Y_T - 0.01, Y_T + BA + 0.01, 0.0))
        .union(tongue_flat(Y_T + BA, 0.0))
    )
    for mirror in (False, True):
        flat = flat.union(flange_flat(0.0, mirror))
    flat = flat.clean()
    cq.exporters.exportDXF(flat.faces("<Z"), path)
    doc = ezdxf.readfile(path)
    if "DASHED" not in doc.linetypes:
        doc.linetypes.add("DASHED", pattern=[6.0, 4.0, -2.0])
    doc.layers.add("BEND", color=1, linetype="DASHED")
    yb = Y_T + BA / 2
    lines = [((-TAB_W, yb), (TAB_W, yb))] + [
        (wall_xy(-FLANGE_HALF, BA90 / 2, m), wall_xy(FLANGE_HALF, BA90 / 2, m))
        for m in (False, True)
    ]
    for a, b in lines:
        doc.modelspace().add_line(a, b, dxfattribs={"layer": "BEND", "linetype": "DASHED"})
    doc.saveas(path)
    drop = Z_BOT - R_IN - NUT_WORLD_Z
    holes = shelf_holes() + [(x, Y_T + BA + CAM_S, 3.4) for x in (CAM_M3_X, -CAM_M3_X)]
    holes += [
        wall_xy(FLANGE_MID - xl, BA90 + drop, m) + (FLANGE_HOLE,)
        for m in (False, True)
        for xl in NUT_X
    ]
    bb = flat.val().BoundingBox()
    outer = flat.faces("<Z").val().outerWire().wrapped
    to_edge = min(
        BRepExtrema_DistShapeShape(
            BRepBuilderAPI_MakeVertex(gp_Pnt(x, y, 0.0)).Vertex(), outer
        ).Value()
        - d / 2
        for x, y, d in holes
    )
    return dict(
        width=bb.xlen,
        length=bb.ylen,
        bend_line_y=yb,
        area=flat.val().Volume() / T,
        holes=holes,
        hole_to_edge=to_edge,
        solids=len(flat.solids().vals()),
    )


def place_lidar(shape):
    """Mid-360 CAD frame (x toward its connector, y up, z) -> body frame, connector pointing toward the body centre."""
    return (
        shape.rotate((0, 0, 0), (1, 0, 0), 90)  # y up -> Z up
        .rotate((0, 0, 0), (0, 0, 1), -90)  # its x axis -> -Y
        .translate((0, LIDAR_Y, Z_TOP - LIDAR_BASE_Y))
    )


def lidar_plug():
    """Body frame: the point on the connector axis where the M12 plug seats, and the direction the plug leaves in."""
    return np.array([0.0, LIDAR_Y - LIDAR_PLUG[0], Z_TOP + LIDAR_PLUG[1] - LIDAR_BASE_Y]), np.array(
        [0.0, -1.0, 0.0]
    )


def camera_back():
    """Centre of the camera's back face, on the tongue's outer face."""
    return rotate_point(Y_T + CAM_S, Z_BOT, BEND)


def camera_point(x, y, z):
    """Camera frame (x width, y up, z along the view, as in Orbbec's CAD) -> body frame."""
    by, bz = camera_back()
    zc = z - CAM_BACK_Z
    return np.array(
        [-x, by + y * math.sin(P) + zc * math.cos(P), bz + y * math.cos(P) - zc * math.sin(P)]
    )


def place_camera(shape):
    """Gemini 336 housing -> on the tongue's outer face, looking PITCH degrees down."""
    by, bz = camera_back()
    s = shape.translate((0, 0, -CAM_BACK_Z))  # back face to the origin
    s = s.rotate((0, 0, 0), (0, 1, 0), 180)  # view axis -> -Z, width axis -> -X
    s = s.rotate((0, 0, 0), (1, 0, 0), 90 - PITCH)  # tip the view axis forward: (0, cos p, -sin p)
    return s.translate((0, by, bz)), (by, bz)


def load_sensors(vendor):
    lidar = place_lidar(cq.importers.importStep(os.path.join(vendor, "livox_mid-360-asm.stp")))
    camera, back = place_camera(
        cq.importers.importStep(os.path.join(vendor, "orbbec_gemini-336_housing.step"))
    )
    return lidar, camera, back


def cylinder(x, y, z0, z1, d):
    return cq.Workplane("XY").workplane(offset=z0).center(x, y).circle(d / 2).extrude(z1 - z0)


def union(parts):
    out = parts[0]
    for p in parts[1:]:
        out = out.union(p)
    return out


def hardware():
    """Screw heads: M3 button heads on the two flanges, under the lidar and behind the camera."""
    mounts = []
    for mirror in (False, True):
        for xl in NUT_X:
            head = (
                cq.Workplane("XZ", origin=(FLANGE_MID - xl, R_IN + T + 1.65, NUT_WORLD_Z))
                .circle(2.85)
                .extrude(1.65)
                .faces(">Y")
                .edges()
                .fillet(0.9)
            )
            mounts.append(to_wall(head, mirror))
    lidar_heads = [cylinder(-hz, LIDAR_Y - hx, Z_BOT - 3.0, Z_BOT, 5.5) for hx, hz in LIDAR_HOLES]
    cam_heads = rot_about_bend(
        union([cylinder(x, Y_T + CAM_S, Z_TOP, Z_TOP + 1.65, 5.7) for x in (CAM_M3_X, -CAM_M3_X)]),
        BEND,
    )
    return union(mounts), union(lidar_heads + [cam_heads])


def nut_positions():
    """Body frame centres of the four new PEM nuts, on the walls' outer faces."""
    out = []
    for sx in (1, -1):
        for xl in NUT_X:
            p = PANEL @ np.array([xl, PANEL_WALL_Y, NUT_Z, 1.0])
            out.append([round(float(sx * p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)])
    return out


def modified_panel():
    """BODY SIDE PANEL LONG with four M3 PEM nut holes through its wall, in the panel's own frame."""
    panel = rp.local("BODY SIDE PANEL LONG")
    for xl in (NUT_X[0], NUT_X[1], -NUT_X[0], -NUT_X[1]):
        hole = (
            cq.Workplane("XZ", origin=(xl, PANEL_WALL_Y + 6.0, NUT_Z))
            .circle(NUT_HOLE / 2)
            .extrude(12.0)
        )
        panel = panel.cut(hole)
    return panel


def driver_paths(d, length=110.0):
    """Straight tool paths onto the camera's two screws, from behind the tongue."""
    by, bz = camera_back()
    n = (-math.cos(P), math.sin(P))  # out of the tongue's back face, in (y, z)
    y0, z0 = by + n[0] * (T + 2.0), bz + n[1] * (T + 2.0)
    return [
        cq.Workplane("XY").add(
            cq.Solid.makeCylinder(
                d / 2, length, pnt=cq.Vector(x, y0, z0), dir=cq.Vector(0, n[0], n[1])
            )
        )
        for x in (CAM_M3_X, -CAM_M3_X)
    ]


def gap_between(a, b):
    return BRepExtrema_DistShapeShape(a.val().wrapped, b.val().wrapped).Value()


def main():
    out, vendor = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    plate = build_plate()
    assert plate.val().isValid() and len(plate.solids().vals()) == 1, len(plate.solids().vals())
    cq.exporters.export(plate, os.path.join(out, "sensor_head_plate.step"))
    flat = flat_pattern(os.path.join(out, "sensor_head_plate_flat.dxf"))
    assert flat["solids"] == 1
    panel = modified_panel()
    assert panel.val().isValid()
    cq.exporters.export(panel, os.path.join(out, "body_side_panel_long_with_nuts.step"))
    lidar, camera, back = load_sensors(vendor)
    mount_screws, small_screws = hardware()

    # ---- numbers to check -----------------------------------------------------------------------------------
    depth = CAM_FRONT_Z - CAM_BACK_Z
    lens_y, lens_z = back[0] + depth * math.cos(P), back[1] - depth * math.sin(P)
    origin_z = Z_TOP + LIDAR_ORIGIN_UP
    cb, lb, pb = camera.val().BoundingBox(), lidar.val().BoundingBox(), plate.val().BoundingBox()
    top_back = (
        back[0] + CAM_HALF_H * math.sin(P),
        back[1] + CAM_HALF_H * math.cos(P),
    )  # camera's highest edge, in (y, z)

    def beam(x, y):
        return origin_z - math.hypot(x, y - LIDAR_Y) * math.tan(math.radians(7))

    bend_c = Y_T + BA / 2
    tool = {
        f"{d:g} mm shaft": [round(lidar.intersect(p).val().Volume(), 2) for p in driver_paths(d)]
        for d in (3.0, 6.0)
    }
    ring, top_plate = rp.placed("TOP ENCLOSURE"), rp.placed("TOP PLATE")
    walls = [
        rp.placed("BODY SIDE PANEL LONG", rp.instance_at("BODY SIDE PANEL LONG", sx, 1))
        for sx in (1, -1)
    ]

    def bb(o):
        return [
            [round(v, 1) for v in (o.xmin, o.ymin, o.zmin)],
            [round(v, 1) for v in (o.xmax, o.ymax, o.zmax)],
        ]

    span = 2 * float(SADDLE_ORIGIN[0])
    info = dict(
        material="5052 H32 aluminium, 0.125 in (3.175 mm)",
        bends=[
            dict(
                name="camera tongue",
                angle_deg=BEND,
                direction="up",
                length=2 * TAB_W,
                allowance=round(BA, 3),
                line_y_in_flat=round(flat["bend_line_y"], 2),
            ),
            dict(
                name="right flange",
                angle_deg=90.0,
                direction="down",
                length=2 * FLANGE_HALF,
                allowance=round(BA90, 3),
            ),
            dict(
                name="left flange",
                angle_deg=90.0,
                direction="down",
                length=2 * FLANGE_HALF,
                allowance=round(BA90, 3),
            ),
        ],
        inside_radius=R_IN,
        k_factor=K,
        flat_size=[round(flat["width"], 2), round(flat["length"], 2)],
        plate_mass_g=round(plate.val().Volume() * 2.68e-3, 1),
        plate_area_mm2=round(flat["area"]),
        plate_top_above_deck=round(Z_TOP - DECK_TOP, 2),
        plate_top_above_ground=round(Z_TOP + ORIGIN_ABOVE_GROUND, 1),
        bend_tangent_y=round(Y_T, 2),
        tab_length=round(TAB_LEN, 2),
        camera_centre_on_tab=round(CAM_S, 2),
        lens=dict(
            y=round(lens_y, 2),
            above_ground=round(lens_z + ORIGIN_ABOVE_GROUND, 2),
            above_deck=round(lens_z - DECK_TOP, 2),
            pitch_down_deg=PITCH,
        ),
        lidar_axis_y=LIDAR_Y,
        lidar_origin_above_ground=round(origin_z + ORIGIN_ABOVE_GROUND, 1),
        heights_above_deck=dict(
            lidar_top=round(lb.zmax - DECK_TOP, 1),
            camera_top=round(cb.zmax - DECK_TOP, 1),
            tab_top=round(pb.zmax - DECK_TOP, 1),
            camera_bottom=round(cb.zmin - DECK_TOP, 1),
        ),
        heights_above_ground=dict(
            lidar_top=round(lb.zmax + ORIGIN_ABOVE_GROUND, 1),
            camera_top=round(cb.zmax + ORIGIN_ABOVE_GROUND, 1),
        ),
        camera_housing_mm=[round(cb.xlen, 2), round(2 * CAM_HALF_H, 2), round(depth, 2)],
        side_panel=dict(
            part="BODY SIDE PANEL LONG",
            change="four M3 PEM nut holes through the wall",
            hole_diameter=NUT_HOLE,
            holes_panel_frame=[[x, NUT_Z] for x in (-NUT_X[1], -NUT_X[0], NUT_X[0], NUT_X[1])],
            nuts_used_body_frame=nut_positions(),
            hole_edge_to_bend_line=round(28.25 - 6.35 - NUT_Z - NUT_HOLE / 2 + BA90 / 2, 2),
        ),
        flange=dict(
            length_from_outside_of_bend=round(Z_TOP - FLANGE_BOTTOM, 2),
            width=2 * FLANGE_HALF,
            bottom_above_ground=round(FLANGE_BOTTOM + ORIGIN_ABOVE_GROUND, 1),
            span_between_bends=round(span, 1),
            screw="M3 x 10 button head",
        ),
        clearances=dict(
            camera_to_flat_plate=round(gap_between(camera, frame(Z_BOT)), 2),
            camera_to_lidar=round(gap_between(camera, lidar), 2),
            lidar_to_tongue=round(gap_between(lidar, formed_tongue()), 2),
            flange_to_wall=[
                round(gap_between(saddle(m), w), 2) for m, w in zip((False, True), walls)
            ],
            plate_to_top_plate=round(gap_between(plate, top_plate), 2),
            plate_in_ring_mm3=round(plate.intersect(ring).val().Volume(), 3),
            plate_in_walls_mm3=[round(plate.intersect(w).val().Volume(), 3) for w in walls],
            camera_top_below_lidar_lowest_beam=dict(
                centre=round(beam(0, top_back[0]) - top_back[1], 2),
                corners=round(beam(45.0, top_back[0]) - top_back[1], 2),
            ),
            driver_path_through_lidar_mm3=tool,
        ),
        camera_bbox=bb(cb),
        lidar_bbox=bb(lb),
        plate_bbox=bb(pb),
        flat_holes=[dict(x=round(x, 2), y=round(y, 2), d=d) for x, y, d in flat["holes"]],
        rules=dict(
            min_formed_flange=MIN_FLANGE,
            tab_flange=round(TAB_LEN, 2),
            side_flange=round(Z_TOP - FLANGE_BOTTOM, 2),
            half_die=DIE / 2,
            nearest_shelf_hole_edge_to_tongue_bend_centre=round(
                min(bend_c - (y + d / 2) for x, y, d in shelf_holes() if abs(x) < TAB_W), 2
            ),
            camera_hole_edge_to_bend_centre=round(Y_T + BA + CAM_S - 1.7 - bend_c, 2),
            flange_hole_edge_to_bend_centre=round(
                Z_BOT - R_IN - NUT_WORLD_Z - FLANGE_HOLE / 2 + BA90 / 2, 2
            ),
            channel_base=round(span, 1),
            channel_base_needed=round(2 * (Z_TOP - FLANGE_BOTTOM), 1),
            hole_to_edge_rule=round(EDGE, 2),
            min_hole_edge_to_part_edge=round(flat["hole_to_edge"], 2),
            thickness=T,
            min_hole_diameter=3.4,
            lidar_plate_min_thickness=3.0,
            lidar_plate_min_area_mm2=10000,
        ),
    )
    json.dump(info, open(os.path.join(out, "sensor_head.json"), "w"), indent=1)
    print(
        json.dumps(
            {
                k: info[k]
                for k in (
                    "flat_size",
                    "plate_mass_g",
                    "plate_area_mm2",
                    "bend_tangent_y",
                    "lens",
                    "lidar_axis_y",
                    "heights_above_deck",
                    "camera_housing_mm",
                    "side_panel",
                    "flange",
                    "clearances",
                    "rules",
                )
            },
            indent=1,
        )
    )
    print("wrote the plate, its flat pattern, the modified side panel and sensor_head.json to", out)


if __name__ == "__main__":
    main()
