"""Inventory of a STEP assembly: every leaf part instance with its placement, plus volume properties per unique shape.

Usage: python step_inventory.py <file.step> <out.json> [mesh_dir]
With mesh_dir, also writes one binary STL per unique shape (millimetres, in the shape's own frame); parts under an
assembly named in MERGE are written as one box STL (their bounding box, in the STEP's world frame) instead.
Lengths are reported in metres. Inertia is for unit density (m^5), about the shape's centre of mass, in the shape's axes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name

try:  # OCP 8 moved the label sequence
    from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
except ImportError:
    from OCP.TDF import TDF_LabelSequence as TDF_LabelSequence
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.Quantity import Quantity_Color
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_AsciiString
from OCP.TDF import TDF_Label, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

MERGE = (
    "JETSON ORIN NANO SUPER DEV KIT",
)  # vendor models with hundreds of tiny bodies: one mesh each
DEFLECTION_MM, ANGLE_RAD = 0.08, 0.35


def volume_props(shape):
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    c = g.CentreOfMass()
    m = g.MatrixOfInertia()
    return (
        g.Mass(),
        np.array([c.X(), c.Y(), c.Z()]),
        np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]),
    )


def selftest():
    """A 10 x 20 x 30 box at an offset: volume, centre and inertia about the centre must match the closed form."""
    from OCP.gp import gp_Pnt

    v, c, I = volume_props(BRepPrimAPI_MakeBox(gp_Pnt(5, 6, 7), 10, 20, 30).Shape())  # noqa: E741
    exact = v / 12 * np.diag([20**2 + 30**2, 10**2 + 30**2, 10**2 + 20**2])
    ok = abs(v - 6000) < 1e-6 and np.allclose(c, [10, 16, 22]) and np.allclose(I, exact, rtol=1e-9)
    print("selftest box:", "PASS" if ok else f"FAIL v={v} c={c} I={I.tolist()}")
    return ok


def write_box_stl(lo, hi, path):
    """Axis-aligned box as a binary STL (12 triangles, outward normals)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        np.float32,
    )
    faces = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 0, 4),
        (3, 4, 7),
    ]
    rec = np.zeros(len(faces), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    for i, (a, b, c) in enumerate(faces):
        rec["v"][i] = v[[a, b, c]]
        nrm = np.cross(v[b] - v[a], v[c] - v[a])
        rec["n"][i] = nrm / np.linalg.norm(nrm)
    with open(path, "wb") as f:
        f.write(b"box".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        f.write(rec.tobytes())


def name_of(label) -> str:
    n = TDataStd_Name()
    return n.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), n) else ""


def entry(label) -> str:
    s = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, s)
    return s.ToCString()


def matrix(loc) -> np.ndarray:
    t = loc.Transformation()
    M = np.eye(4)
    for r in (1, 2, 3):
        for c in (1, 2, 3, 4):
            M[r - 1, c - 1] = t.Value(r, c)
    return M


def main():
    src, dst = sys.argv[1], sys.argv[2]
    mesh_dir = sys.argv[3] if len(sys.argv) > 3 else None
    if not selftest():
        sys.exit(1)
    if len(sys.argv) > 3:
        os.makedirs(sys.argv[3], exist_ok=True)
    t0 = time.time()
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(src) != IFSelect_RetDone:
        sys.exit("could not read " + src)
    print(f"read in {time.time() - t0:.0f}s", flush=True)
    reader.Transfer(doc)
    print(f"transferred in {time.time() - t0:.0f}s", flush=True)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free = TDF_LabelSequence()
    tool.GetFreeShapes(free)
    ctool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    shapes, instances, merged = {}, [], {}

    def color_of(label):
        c = Quantity_Color()
        labels = [label]
        subs = TDF_LabelSequence()
        XCAFDoc_ShapeTool.GetSubShapes_s(label, subs)
        labels += [subs.Value(i) for i in range(1, subs.Length() + 1)]
        for lab in labels:
            for kind in (XCAFDoc_ColorType.XCAFDoc_ColorSurf, XCAFDoc_ColorType.XCAFDoc_ColorGen):
                try:
                    if ctool.GetColor(lab, kind, c):
                        return [round(c.Red(), 4), round(c.Green(), 4), round(c.Blue(), 4)]
                except Exception:
                    pass
        return None

    def write_stl(shape, path):
        BRepMesh_IncrementalMesh(shape, DEFLECTION_MM, False, ANGLE_RAD, True)
        w = StlAPI_Writer()
        w.ASCIIMode = False
        w.Write(shape, path)

    def visit(label, T, path, ipath, loc_chain):
        if XCAFDoc_ShapeTool.IsAssembly_s(label):
            comps = TDF_LabelSequence()
            XCAFDoc_ShapeTool.GetComponents_s(label, comps, False)
            for i in range(1, comps.Length() + 1):
                comp = comps.Value(i)
                ref = TDF_Label()
                if XCAFDoc_ShapeTool.GetReferredShape_s(comp, ref):
                    loc = XCAFDoc_ShapeTool.GetLocation_s(comp)
                    visit(
                        ref,
                        T @ matrix(loc),
                        path + [name_of(comp) or name_of(ref)],
                        ipath + [entry(comp)],
                        loc_chain + [loc],
                    )
            return
        key = entry(label)
        group = next(
            (g for g in MERGE if any(re.sub(r"\s*<\d+>$", "", p) == g for p in path)), None
        )
        if group and mesh_dir:
            gi = max(i for i, p in enumerate(path) if re.sub(r"\s*<\d+>$", "", p) == group)
            gkey = (group, tuple(ipath[:gi]))
            g = merged.setdefault(
                gkey,
                dict(
                    name=group,
                    ipath=ipath[:gi],
                    path=path[: gi + 1],
                    n=0,
                    lo=np.full(3, np.inf),
                    hi=np.full(3, -np.inf),
                ),
            )
            box = Bnd_Box()
            BRepBndLib.Add_s(XCAFDoc_ShapeTool.GetShape_s(label), box)
            lo, hi = box.CornerMin(), box.CornerMax()
            corners = (
                np.array(
                    [
                        [x, y, z, 1.0]
                        for x in (lo.X(), hi.X())
                        for y in (lo.Y(), hi.Y())
                        for z in (lo.Z(), hi.Z())
                    ]
                )
                @ T.T
            )
            g["lo"], g["hi"] = (
                np.minimum(g["lo"], corners[:, :3].min(0)),
                np.maximum(g["hi"], corners[:, :3].max(0)),
            )
            g["n"] += 1
        if key not in shapes:
            shape = XCAFDoc_ShapeTool.GetShape_s(label)
            v, c, I = volume_props(shape)  # noqa: E741
            box = Bnd_Box()
            BRepBndLib.Add_s(shape, box)
            lo, hi = box.CornerMin(), box.CornerMax()
            shapes[key] = dict(
                name=name_of(label),
                volume=v,
                com=c.tolist(),
                inertia=I.tolist(),
                bbox=[[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]],
                color=color_of(label),
                mesh=None,
            )
            if mesh_dir and not group:
                stem = re.sub(r"[^a-z0-9]+", "_", name_of(label).lower()).strip("_")[:48] or "part"
                fname = f"{stem}_{hashlib.sha1(key.encode()).hexdigest()[:6]}.stl"
                write_stl(shape, os.path.join(mesh_dir, fname))
                shapes[key]["mesh"] = fname
        instances.append(dict(shape=key, path=path, ipath=ipath, T=T.tolist(), merged=group))

    for i in range(1, free.Length() + 1):
        visit(free.Value(i), np.eye(4), [name_of(free.Value(i))], [entry(free.Value(i))], [])
    # the reader works in millimetres: convert to metres
    for s in shapes.values():
        s["volume"] *= 1e-9
        s["com"] = [x * 1e-3 for x in s["com"]]
        s["inertia"] = (np.array(s["inertia"]) * 1e-15).tolist()
        s["bbox"] = (np.array(s["bbox"]) * 1e-3).tolist()
    for inst in instances:
        M = np.array(inst["T"])
        M[:3, 3] *= 1e-3
        inst["T"] = M.tolist()
    groups = []
    for (group, _), g in merged.items():
        fname = re.sub(r"[^a-z0-9]+", "_", group.lower()).strip("_") + "_box.stl"
        write_box_stl(g["lo"], g["hi"], os.path.join(mesh_dir, fname))
        groups.append(
            dict(
                name=group,
                mesh=fname,
                parts=g["n"],
                ipath=g["ipath"],
                path=g["path"],
                frame="world",
                box_m=[(g["lo"] * 1e-3).tolist(), (g["hi"] * 1e-3).tolist()],
            )
        )
    json.dump(
        dict(
            source=src, unit="m", mesh_unit="mm", shapes=shapes, instances=instances, merged=groups
        ),
        open(dst, "w"),
    )
    print(
        f"{len(instances)} part instances, {len(shapes)} unique shapes, total volume {sum(shapes[i['shape']]['volume'] for i in instances) * 1e6:.1f} cm3, {time.time() - t0:.0f}s"
    )


if __name__ == "__main__":
    main()
