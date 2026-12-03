"""Pull the real Jetson Orin Nano dev kit out of the MKII STEP assembly, grouped by the material names it carries.

Usage: python extract_jetson.py <HEXAPOD MKII ASSY.step> <inventory.json from urdf_update/step_inventory.py> <out dir>
Writes one STL per material group (body frame, millimetres), the exact geometry per group (.brep) and jetson.json.
A few of the kit's solids make the mesher hang. Each solid is meshed on its own in a worker process; one that stalls
is replaced by its bounding box and listed in jetson.json.
"""

import json
import os
import shutil
import struct
import subprocess
import sys
import time

import numpy as np

KIT = "JETSON ORIN NANO SUPER DEV KIT"
STALL = 8.0  # seconds without progress before a solid is given up on
DEFLECTION, ANGLE = 0.06, 0.45


def load_brep(path):
    import cadquery as cq
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    s = TopoDS_Shape()
    BRepTools.Read_s(s, path, BRep_Builder())
    return cq.Shape.cast(s)


def worker(brep, tmp, start):
    """Mesh the solids of one group, one file each, noting progress before every solid."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer

    solids = load_brep(brep).Solids()
    for k in range(start, len(solids)):
        open(os.path.join(tmp, "progress"), "w").write(str(k))
        BRepMesh_IncrementalMesh(solids[k].wrapped, DEFLECTION, False, ANGLE, False)
        w = StlAPI_Writer()
        w.ASCIIMode = False
        w.Write(solids[k].wrapped, os.path.join(tmp, f"{k}.stl"))
    open(os.path.join(tmp, "done"), "w").write("ok")


def read_stl(path):
    raw = open(path, "rb").read()
    n = struct.unpack("<I", raw[80:84])[0]
    return np.frombuffer(
        raw,
        dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
        count=n,
        offset=84,
    )["v"].copy()


def box_triangles(bb):
    x0, y0, z0, x1, y1, z1 = bb.xmin, bb.ymin, bb.zmin, bb.xmax, bb.ymax, bb.zmax
    c = np.array(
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
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]
    return np.array(
        [[c[a], c[b], c[d]] for a, b, d, e in quads] + [[c[a], c[d], c[e]] for a, b, d, e in quads],
        np.float32,
    )


def write_stl(path, tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"jetson".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        f.write(rec.tobytes())


def mesh_group(brep, stl, tmp):
    """Run the worker, restarting it past any solid that stalls. Returns (solids, list of stalled indices)."""
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    solids = load_brep(brep).Solids()
    start, bad = 0, []
    while start < len(solids):
        proc = subprocess.Popen(
            [sys.executable, "-I", os.path.abspath(__file__), "--mesh", brep, tmp, str(start)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        last, seen = time.time(), -1
        while proc.poll() is None:
            time.sleep(0.25)
            try:
                k = int(open(os.path.join(tmp, "progress")).read() or -1)
            except (OSError, ValueError):
                k = seen
            if k != seen:
                seen, last = k, time.time()
            elif time.time() - last > STALL:
                proc.kill()
                proc.wait()
                bad.append(seen)
                break
        if os.path.exists(os.path.join(tmp, "done")):
            break
        start = (seen if seen >= start else start) + 1
    tris = []
    for k, s in enumerate(solids):
        f = os.path.join(tmp, f"{k}.stl")
        if k not in bad and os.path.exists(f) and os.path.getsize(f) > 84:
            tris.append(read_stl(f))
        else:
            if k not in bad:
                bad.append(k)
            tris.append(box_triangles(s.BoundingBox()))
    write_stl(stl, np.concatenate(tris))
    shutil.rmtree(tmp, ignore_errors=True)
    return solids, sorted(bad)


def main():
    if sys.argv[1] == "--mesh":
        return worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    step, inventory, out = sys.argv[1:4]
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Trsf
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
    from OCP.TDF import TDF_Label, TDF_Tool
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    os.makedirs(os.path.join(out, "brep"), exist_ok=True)
    parts = [i for i in json.load(open(inventory))["instances"] if any(KIT in p for p in i["path"])]
    t0 = time.time()
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    reader = STEPCAFControl_Reader()
    assert reader.ReadFile(step) == IFSelect_RetDone
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    builder, groups, cache = BRep_Builder(), {}, {}
    for i in parts:
        name = i["path"][3].split(" <")[0].lower().replace(" ", "_")
        if i["shape"] not in cache:
            label = TDF_Label()
            TDF_Tool.Label_s(doc.GetData(), TCollection_AsciiString(i["shape"]), label, False)
            cache[i["shape"]] = tool.GetShape_s(label)
        T = np.array(i["T"])
        trsf = gp_Trsf()
        trsf.SetValues(*[float(v) for v in np.hstack([T[:3, :3], T[:3, 3:4] * 1e3]).ravel()])
        if name not in groups:
            groups[name] = TopoDS_Compound()
            builder.MakeCompound(groups[name])
        builder.Add(groups[name], cache[i["shape"]].Moved(TopLoc_Location(trsf)))
    for name, comp in groups.items():
        BRepTools.Write_s(comp, os.path.join(out, "brep", name + ".brep"))
    print(
        f"read the assembly and wrote {len(groups)} groups in {time.time() - t0:.0f} s", flush=True
    )
    info = {}
    for name in sorted(groups):
        t1 = time.time()
        solids, bad = mesh_group(
            os.path.join(out, "brep", name + ".brep"),
            os.path.join(out, f"jetson_{name}.stl"),
            os.path.join(out, "tmp_" + name),
        )
        boxes = [
            [
                round(v, 2)
                for v in (
                    solids[k].BoundingBox().xmin,
                    solids[k].BoundingBox().ymin,
                    solids[k].BoundingBox().zmin,
                    solids[k].BoundingBox().xmax,
                    solids[k].BoundingBox().ymax,
                    solids[k].BoundingBox().zmax,
                )
            ]
            for k in bad
        ]
        info[name] = dict(
            file=f"jetson_{name}.stl", solids=len(solids), drawn_as_boxes=len(bad), boxes=boxes
        )
        print(
            f"{name}: {len(solids)} solids, {len(bad)} drawn as boxes, {time.time() - t1:.0f} s",
            flush=True,
        )
    json.dump(info, open(os.path.join(out, "jetson.json"), "w"), indent=1)
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
