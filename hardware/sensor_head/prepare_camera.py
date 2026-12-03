"""Cut Orbbec's Gemini 336 STEP down to what the camera looks like from outside.

Usage: python prepare_camera.py <orbbec_gemini-336_asm_v2.0.stp> <out housing .step>
Orbbec's file is the housing (GEMINI_336_MD) plus the internal optical stack (GEMINI_336_STACK). The stack's lens
modules are drawn poking through the front window, which the real camera does not do, so only the housing is kept.
The housing measures 90.0 x 25.1 x 30.75 mm, against Orbbec's published 90 x 25 x 30.7 mm.
"""

import sys

import cadquery as cq
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool

try:
    from OCP.TDF import TDF_LabelSequence
except ImportError:
    from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence

KEEP = "GEMINI_336_MD"


def name(label):
    n = TDataStd_Name()
    return n.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), n) else ""


def find(tool, label, loc_shape=None):
    """The located shape of the first component named KEEP."""
    ref = TDF_Label()
    target = ref if tool.IsReference_s(label) and tool.GetReferredShape_s(label, ref) else label
    if name(label) == KEEP:
        return tool.GetShape_s(label)
    kids = TDF_LabelSequence()
    tool.GetComponents_s(target, kids)
    for i in range(1, kids.Length() + 1):
        hit = find(tool, kids.Value(i))
        if hit is not None:
            return hit
    return None


def main():
    src, dst = sys.argv[1], sys.argv[2]
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.ReadFile(src)
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free = TDF_LabelSequence()
    tool.GetFreeShapes(free)
    shape = find(tool, free.Value(1))
    assert shape is not None, KEEP + " not found"
    housing = cq.Workplane("XY").add(cq.Shape.cast(shape))
    solids = [s for s in housing.solids().vals() if s.Volume() > 1e-6]
    housing = cq.Workplane("XY").add(cq.Compound.makeCompound(solids))
    bb = housing.val().BoundingBox()
    print(
        f"{KEEP}: {len(solids)} solids, {bb.xlen:.2f} x {bb.ylen:.2f} x {bb.zlen:.2f} mm, z {bb.zmin:.2f}..{bb.zmax:.2f}"
    )
    front = max(s.BoundingBox().zmax for s in solids if s.BoundingBox().xlen > 60)
    print(
        f"front face of the window stack at z = {front:.2f}; depth to the back face {front - bb.zmin:.2f} mm"
    )
    cq.exporters.export(housing, dst)
    # the USB-C pocket in the end cap: how far in is it open along the port axis?
    main_body = max(solids, key=lambda s: s.Volume())
    for y, z in ((0.0, -13.33),):
        open_x = [
            x
            for x in [v / 4 for v in range(-184, -100)]
            if not any(s.isInside(cq.Vector(x, y, z)) for s in solids)
        ]
        print(
            "free space along the USB axis, x from",
            min(open_x) if open_x else None,
            "to",
            max(open_x) if open_x else None,
        )
        for x in (-44.0, -40.0, -36.0):
            ys = [v / 4 for v in range(-40, 41) if not main_body.isInside(cq.Vector(x, v / 4, z))]
            zs = [
                v / 4 for v in range(-76, -24) if not main_body.isInside(cq.Vector(x, 0.0, v / 4))
            ]
            print(
                f"  pocket at x={x}: open y {min(ys) if ys else None}..{max(ys) if ys else None}, open z {min(zs) if zs else None}..{max(zs) if zs else None}"
            )


if __name__ == "__main__":
    main()
