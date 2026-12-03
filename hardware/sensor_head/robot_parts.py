"""Load the robot parts extracted by extract_parts.py, placed in the body frame (millimetres)."""

import json
import os

import cadquery as cq
import numpy as np
from OCP.BRep import BRep_Builder
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Trsf
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Shape

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot_cad")
PARTS = json.load(open(os.path.join(HERE, "parts.json")))


def local(name):
    """The part in its own frame."""
    s = TopoDS_Shape()
    BRepTools.Read_s(s, os.path.join(HERE, PARTS[name]["file"]), BRep_Builder())
    return cq.Workplane("XY").add(cq.Shape.cast(s))


def matrices(name):
    return [np.array(T) for T in PARTS[name]["instances"]]


def placed(name, index=0):
    """One instance of the part in the body frame."""
    T = matrices(name)[index]
    t = gp_Trsf()
    t.SetValues(*[float(v) for v in T[:3].ravel()])
    return cq.Workplane("XY").add(
        cq.Shape.cast(local(name).val().wrapped.Moved(TopLoc_Location(t)))
    )


def instance_at(name, x_sign, y_sign):
    """Index of the instance whose origin lies in the given quadrant."""
    for i, T in enumerate(matrices(name)):
        if np.sign(T[0, 3]) in (x_sign, 0) and np.sign(T[1, 3]) == y_sign:
            return i
    raise KeyError((name, x_sign, y_sign))
