"""Pull the robot parts the sensor head touches out of the MKII STEP assembly, as exact geometry.

Usage: python extract_parts.py <HEXAPOD MKII ASSY.step> <inventory.json from urdf_update/step_inventory.py> <out dir>
Writes one .brep per part in the part's own frame, and parts.json with every instance's placement in the body frame
(the STEP's world frame is the body frame; millimetres).
"""

import json
import os
import sys
import time

import numpy as np
from OCP.BRepTools import BRepTools
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDF import TDF_Label, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool

WANTED = (
    "BODY SIDE PANEL LONG",
    "BODY SIDE PANEL SHORT",
    "TOP PLATE",
    "TOP ENCLOSURE",
    "BATTERY HOLDER",
    "BATTERY STRAP",
    "LIPO 2000MAH 13S 48.1V BATTERY PACK",
    "JETSON MOUNT TOP",
    "JETSON MOUNT BASE",
)


def main():
    step, inventory, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    inv = json.load(open(inventory))
    parts = {}
    for i in inv["instances"]:
        name = i["path"][-1].split(" <")[0]
        if name in WANTED:
            T = np.array(i["T"])
            T[:3, 3] *= 1e3
            parts.setdefault(
                name,
                dict(
                    shape=i["shape"],
                    file=name.lower().replace(" ", "_").replace(".", "_") + ".brep",
                    instances=[],
                ),
            )["instances"].append(T.round(6).tolist())
    t0 = time.time()
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    assert reader.ReadFile(step) == IFSelect_RetDone
    reader.Transfer(doc)
    print(f"read the assembly in {time.time() - t0:.0f} s", flush=True)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    for name, p in parts.items():
        label = TDF_Label()
        TDF_Tool.Label_s(doc.GetData(), TCollection_AsciiString(p["shape"]), label, False)
        shape = tool.GetShape_s(label)
        BRepTools.Write_s(shape, os.path.join(out, p["file"]))
        print(f"{name}: {len(p['instances'])} instance(s) -> {p['file']}", flush=True)
    json.dump(parts, open(os.path.join(out, "parts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
