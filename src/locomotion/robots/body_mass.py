"""The hexagonal centre piece in nylon plus an added point mass: the body link that bm0 trained on.

The nine printed parts of the body link (top and bottom enclosure, bottom plate, six standoff plates;
``body_center_parts.py``, from the CAD mass ledger) keep their geometry but take nylon density
instead of the CAD's aluminium: each part's mass, and its inertia about its own centre, scale by
NYLON / its CAD density. ``added_kg`` is then added as a point mass at the body's original centre of
mass. The new mass, centre of mass and inertia tensor (about the new centre, body axes) follow from
the old ones by the parallel-axis theorem. This is the computation of
records/distilled_bm0_u1000_20261112/scripts/body_mass.py, which applies it to the surrogate; here it
is simulator-free, so the native environment applies the same numbers (omniwalk/fitted_dynamics.py).
The canonical model and asset files stay untouched.
"""

import hashlib
import json
import math

import numpy as np

from locomotion.robots.body_center_parts import PARTS

NYLON_KG_M3 = 1140.0  # nylon 6 (PA6); PA12 would be about 1010
# The named bodies a run may declare: the nylon centre piece with an added mass in kg.
BODIES = {"nylon_0.75": {"nylon_kg_m3": NYLON_KG_M3, "added_kg": 0.75}}


def offset(mass, d):
    d = np.asarray(d, float)
    return mass * (d @ d * np.eye(3) - np.outer(d, d))


def tensor(i):
    xx, xy, xz, yy, yz, zz = i
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def new_body(mass0, com0, inertia0, nylon_kg_m3=NYLON_KG_M3, added_kg=0.75):
    """Old body (mass, centre, tensor about centre, body axes) -> new body and the part table."""
    parts = PARTS["parts"]
    com0 = np.asarray(com0, float)
    about_origin = np.asarray(inertia0, float) + offset(mass0, com0)
    moment = mass0 * com0
    mass = mass0
    table = []
    for p in parts:
        factor = nylon_kg_m3 / p["cad_density_kg_m3"]
        delta = (factor - 1.0) * p["cad_mass_kg"]
        y = p["yaw_rad"]
        rot = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
        own = rot @ tensor(p["inertia_part_axes"]) @ rot.T
        at = np.asarray(p["com_body_m"])
        about_origin = about_origin + (factor - 1.0) * (own + offset(p["cad_mass_kg"], at))
        moment = moment + delta * at
        mass += delta
        table.append(
            {
                "part": p["part"],
                "volume_cm3": p["mesh_volume_m3"] * 1e6,
                "cad_kg": p["cad_mass_kg"],
                "nylon_kg": p["cad_mass_kg"] * factor,
            }
        )
    about_origin = about_origin + offset(added_kg, com0)
    moment = moment + added_kg * com0
    mass += added_kg
    com = moment / mass
    inertia = about_origin - offset(mass, com)
    return mass, com, inertia, table


def body_declaration(name, model):
    """The named body computed from the canonical model's body link, as a run records and applies it."""
    if name not in BODIES:
        raise ValueError("A body is one of " + ", ".join(BODIES))
    link = next(x for x in model["links"] if x["name"] == "body")
    options = BODIES[name]
    mass, com, inertia, table = new_body(link["mass"], link["com"], link["inertia"], **options)
    robot = sum(x["mass"] for x in model["links"]) - link["mass"] + mass
    return {
        "name": name,
        **options,
        # The table as canonical JSON, so the record names the numbers the body came from.
        "parts_sha256": hashlib.sha256(json.dumps(PARTS, sort_keys=True).encode()).hexdigest(),
        "old_mass_kg": float(link["mass"]),
        "old_com_m": [float(v) for v in link["com"]],
        "old_inertia": [[float(v) for v in row] for row in link["inertia"]],
        "mass_kg": float(mass),
        "com_m": com.tolist(),
        "inertia": inertia.tolist(),
        "robot_mass_kg": float(robot),
        "parts": table,
    }
