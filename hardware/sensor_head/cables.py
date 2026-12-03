"""The two cables as Livox and Orbbec supply them, routed from the sensors to the Jetson inside the body.

Livox Mid-360: the Livox Aviation Connector 1-to-3 Splitter Cable. One M12 A-coded 12-pin female plug on a thick cable,
which splits into Ethernet (RJ45), power and a function lead. Livox publishes no drawing of it. The plug is drawn to the
Finecables MA12F drawing (41 mm long, 14.5 mm nut), the make Livox names for the mating connector; cable diameters are
typical values for those conductor counts and are marked as assumptions in the output.
Orbbec Gemini 336: the USB-C to USB-A cable from its box. The USB-C plug body is drawn at the USB Type-C limit for an
overmould (12.35 x 6.5 mm).

Body frame, millimetres. The Jetson's ports face the body centre (-Y); their positions are read from the robot CAD.
"""

from __future__ import annotations

import math
import os
import sys

import cadquery as cq
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sensor_head as sh  # noqa: E402

JETSON_RJ45 = np.array([27.0, 79.0, 22.8])  # mouth of the Ethernet jack
JETSON_USB = np.array([9.6, 79.1, 28.3])  # mouth of a USB-A port, upper row
M12_LEN, M12_NUT_D, M12_NUT_LEN, M12_BODY_D = 41.0, 14.5, 11.0, 12.0
LIVOX_CABLE_D, ETH_D, LEAD_D = 7.0, 5.5, 4.0  # assumed outer diameters
USB_CABLE_D = 4.5  # assumed, a USB 3 cable
USBC_BODY = (22.0, 12.35, 6.5)  # length, width, thickness of the USB-C plug's overmould
USBC_BOOT = 9.0
LIVOX_TOTAL, USB_TOTAL = 1500.0, 1000.0  # lengths as sold


def tube(points, d):
    """A round cable swept along a smooth curve through the points."""
    pts = [cq.Vector(*map(float, p)) for p in points]
    path = cq.Wire.assembleEdges([cq.Edge.makeSpline(pts)])
    prof = cq.Wire.makeCircle(d / 2, pts[0], path.tangentAt(0))
    want = math.pi * d * d / 4 * path.Length()
    for frenet in (False, True):
        try:
            solid = cq.Solid.sweep(prof, [], path, makeSolid=True, isFrenet=frenet)
        except Exception:
            continue
        if solid.isValid() and abs(solid.Volume() - want) < 0.03 * want:
            return cq.Workplane("XY").add(solid), path.Length()
    raise RuntimeError(
        "could not sweep a cable through "
        + str([tuple(round(float(v), 1) for v in p) for p in points[:3]])
    )


def run(segments, d):
    """One cable drawn as several sweeps that share end points, with a ball at each joint."""
    parts, total = [], 0.0
    for i, seg in enumerate(segments):
        t, length = tube(seg, d)
        parts.append(t)
        total += length
        if i:
            parts.append(cq.Workplane("XY").sphere(d / 2).translate(tuple(map(float, seg[0]))))
    return group(*parts), total


def coil(centre, r, start_deg, turns, z0, z1, per_turn=16):
    """Points of a coil: `turns` is positive counter-clockwise seen from above; z runs from z0 to z1."""
    n = int(abs(turns) * per_turn)
    out = []
    for i in range(n + 1):
        a = math.radians(start_deg) + 2 * math.pi * turns * i / n
        out.append(
            (centre[0] + r * math.cos(a), centre[1] + r * math.sin(a), z0 + (z1 - z0) * i / n)
        )
    return out


def group(*objs):
    """Several bodies kept as one compound. They touch or nest, so they are not fused."""
    solids = [s for o in objs for s in o.solids().vals()]
    return cq.Workplane("XY").add(cq.Compound.makeCompound(solids))


def cyl(p, direction, d, length):
    return cq.Workplane("XY").add(
        cq.Solid.makeCylinder(
            d / 2, length, pnt=cq.Vector(*map(float, p)), dir=cq.Vector(*map(float, direction))
        )
    )


def cone(p, direction, d0, d1, length):
    return cq.Workplane("XY").add(
        cq.Solid.makeCone(
            d0 / 2,
            d1 / 2,
            length,
            pnt=cq.Vector(*map(float, p)),
            dir=cq.Vector(*map(float, direction)),
        )
    )


def block(centre, size):
    return cq.Workplane("XY").box(*size).translate(tuple(map(float, centre)))


def livox():
    """M12 plug, the thick cable with its slack coiled on the bay floor, the splitter, and its three leads."""
    p0, d = sh.lidar_plug()
    nut = cyl(p0, d, M12_NUT_D, M12_NUT_LEN)
    body = group(
        cyl(p0 + d * M12_NUT_LEN, d, M12_BODY_D, 19.0),
        cone(
            p0 + d * (M12_NUT_LEN + 19.0),
            d,
            M12_BODY_D,
            LIVOX_CABLE_D + 1.5,
            M12_LEN - M12_NUT_LEN - 19.0,
        ),
    )
    end = p0 + d * M12_LEN
    slack = coil(
        (-26.0, -22.0), 34.0, 180.0, 5.5, 51.0, 10.3
    )  # enters on its west side, leaves heading north on its east side
    thick, len_thick = run(
        [
            [
                end,
                end + d * 16,
                (-9, 22, 76),
                (-34, 6, 66),
                (-54, -6, 57),
                (-59.5, -15, 52.4),
                slack[0],
            ],
            slack,
            [slack[-1], (8, -14, 10.2), (8, -4, 10.1), (8, 9, 10.0)],
        ],
        LIVOX_CABLE_D,
    )
    split = cyl((8, 9, 10.0), (0, 1, 0), 13.0, 30.0)
    s_end = np.array([8.0, 39.0, 10.0])
    eth, len_eth = tube(
        [
            s_end + (2, 0, 0),
            (11, 46, 12.5),
            (18, 52, 17.5),
            JETSON_RJ45 + (0, -27, -0.4),
            JETSON_RJ45 + (0, -22, 0),
        ],
        ETH_D,
    )
    rj45 = block(JETSON_RJ45 + (0, -11.5, 0.0), (12.5, 23.0, 8.4))
    power, len_pow = tube(
        [
            s_end + (-3, 0, -1),
            (-6, 46, 9),
            (-30, 42, 9),
            (-56, 30, 10.5),
            (-69, 5, 12),
            (-70, -30, 12),
            (-63, -64, 12),
        ],
        LEAD_D,
    )
    power_plug = block((-62, -70, 12), (9.0, 12.0, 7.0))
    func, len_fun = tube([s_end + (0, 0, 3.5), (6, 46, 15), (-2, 52, 16.5), (-14, 52, 17)], LEAD_D)
    func_plug = block((-19, 52, 17), (10.0, 8.0, 6.0))
    routed = M12_LEN + len_thick + 30.0 + len_eth + 22.0
    info = dict(
        cable="Livox Aviation Connector 1-to-3 Splitter Cable",
        length_as_sold=LIVOX_TOTAL,
        drawn_plug_to_ethernet_jack=round(routed),
        thick_section=round(len_thick),
        of_which_coiled_slack=round(5.5 * 2 * math.pi * 34.0),
        ethernet_lead=round(len_eth + 22),
        power_lead=round(len_pow),
        function_lead=round(len_fun),
        plug=dict(
            type="M12 A-coded 12-pin female, straight",
            length=M12_LEN,
            nut_diameter=M12_NUT_D,
            source="Finecables MA12F drawing",
        ),
        assumed=dict(
            thick_cable_diameter=LIVOX_CABLE_D,
            ethernet_lead_diameter=ETH_D,
            other_leads_diameter=LEAD_D,
            splitter="13 x 30 mm",
            split_position_and_lead_lengths="not published; drawn with short leads and the slack in the thick section",
        ),
    )
    return dict(
        metal=nut,
        rubber=group(body, thick, split, eth, power, func),
        plugs=group(rj45, power_plug, func_plug),
    ), info


def usb():
    """USB-C plug in the camera's end pocket, the cable down beside the Jetson, its slack coiled, and the USB-A plug in its port."""
    length, width, thick = USBC_BODY
    x0 = sh.CAM_USB[0]
    plug = (
        cq.Workplane("XY")
        .box(length, width, thick)
        .edges("|X")
        .fillet(2.6)
        .translate((x0 - length / 2, sh.CAM_USB[1], sh.CAM_USB[2]))
    )
    boot = cone(
        (x0 - length, sh.CAM_USB[1], sh.CAM_USB[2]), (-1, 0, 0), 6.5, USB_CABLE_D + 0.8, USBC_BOOT
    )
    plug, _ = sh.place_camera(group(plug, boot))
    s = sh.camera_point(x0 - length - USBC_BOOT, sh.CAM_USB[1], sh.CAM_USB[2])
    a_end = JETSON_USB + (0, -42, 0)  # back of the USB-A plug's boot
    slack = coil(
        (50.0, -12.0), 20.0, 0.0, -4.5, 32.0, 9.0
    )  # enters on its east side heading back, leaves heading north on its west side
    cable, len_c = run(
        [
            [
                s,
                s + (6, 0, 0),
                s + (13.5, -6, -3),
                (79.5, 163, 78.5),
                (72, 159.5, 70),
                (58, 166.5, 57),
                (56.2, 163, 43),
                (56.5, 150, 33),
                (57.0, 120, 30),
                (58, 92, 30),
                (62, 60, 32),
                (68, 28, 33),
                (70, 4, 32.1),
                slack[0],
            ],
            slack,
            [
                slack[-1],
                (30, -4, 9.2),
                (29, 4, 10),
                (24, 15, 14),
                (15, 25, 23),
                (10.3, 31, 27.8),
                a_end,
                a_end + (0, 6, 0),
            ],
        ],
        USB_CABLE_D,
    )
    a_plug = group(
        block(JETSON_USB + (0, -16, 0), (16.0, 32.0, 8.0)),
        cone(JETSON_USB + (0, -32, 0), (0, -1, 0), 8.0, USB_CABLE_D + 0.8, 10.0),
    )
    routed = length + USBC_BOOT + len_c + 36.0
    info = dict(
        cable="Orbbec USB-C to USB-A, from the Gemini 336 box",
        length_as_sold=USB_TOTAL,
        drawn_plug_to_plug=round(routed),
        of_which_coiled_slack=round(4.5 * 2 * math.pi * 20.0),
        usb_c_plug=dict(body=list(USBC_BODY), boot=USBC_BOOT, source="USB Type-C overmould limit"),
        sticks_out_past_the_camera=round(float(s[0]) - 44.7, 1),
        assumed=dict(cable_diameter=USB_CABLE_D, length="1 m, from Orbbec's reference design note"),
    )
    return dict(rubber=group(plug, cable, a_plug)), info


def build():
    lv, lv_info = livox()
    ub, ub_info = usb()
    return dict(
        cable_metal=lv["metal"],
        cable_livox=group(lv["rubber"], lv["plugs"]),
        cable_usb=ub["rubber"],
    ), dict(livox=lv_info, usb=ub_info)


if __name__ == "__main__":
    import json

    parts, info = build()
    print(json.dumps(info, indent=1))
    for k, v in parts.items():
        bb = v.val().BoundingBox()
        print(
            k,
            "solids",
            len(v.solids().vals()),
            "all valid",
            all(s.isValid() for s in v.solids().vals()),
            "bbox",
            [round(x, 1) for x in (bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax)],
        )
