"""Per-episode dynamics draws for sim2real robustness training: the declaration and each row's draw.

``DynamicsRandomization`` declares the ranges; ``draw`` gives one replica's values for one episode
from that replica's own generator, seeded from (run seed, row, episode). This module imports no
simulator: the surrogate (``surrogate/env.py``, ``SurrogateEnv(dynamics=...)``) applies the draws
to its MuJoCo models, and a native environment applies the same draws to its own replicas, so the
two simulators see the same values for the same seed, row and episode. This is design evidence, not
the Step 7 Table II declaration (``randomization.py``), and one environment refuses both.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, fields, replace

import numpy as np

JOINT_TYPES = ("coxa", "femur", "tibia")  # JOINT_NAMES runs coxa, femur, tibia within each leg
# The generator tag of every row's draw; changing it changes every recorded randomized run.
DRAW_TAG = 20811


@dataclass(frozen=True)
class DynamicsRandomization:
    """Per-episode dynamics draws for sim2real robustness training (design evidence only).

    Each scale field is a closed ``(low, high)`` range on the canonical value, drawn uniformly
    per episode and replica from a dedicated per-row stream, so draws are independent of batch
    width, threading and the global torch/numpy generators. With ``randomization=None`` the
    environment skips every branch below — no draw, no model copy, no extra tensor op — and the
    trajectory stays bitwise identical to today's. ``action_delay_controls`` is the largest
    whole-control transport delay a row may draw; ``sag_per_minute`` drains the torque ceiling
    within an episode toward ``sag_floor``, keeping the drifting term separate from the slow
    per-episode scales so a later hardware calibration can freeze the slow ones and keep
    re-estimating the drift. ``joint_friction_nm`` (Coulomb joint friction, Nm) and
    ``armature_kg_m2`` (reflected rotor inertia) are drawn per episode too, each either one
    ``(low, high)`` range for every joint or three ranges for the coxa, femur and tibia joints;
    the leg-stand fit (records/leg_stand_20261109) measured both, and the canonical model has
    neither. The canonical motor, model and contact files stay untouched: the scales act on this
    environment's per-replica copies alone.
    """

    friction_scale: tuple = (1.0, 1.0)
    mass_scale: tuple = (1.0, 1.0)
    motor_scale: tuple = (1.0, 1.0)
    kd_scale: tuple = (1.0, 1.0)
    action_delay_controls: int = 0
    sag_per_minute: tuple = (0.0, 0.0)
    sag_floor: float = 0.8
    joint_friction_nm: tuple = (0.0, 0.0)
    armature_kg_m2: tuple = (0.0, 0.0)

    def __post_init__(self):
        bounds = {
            "friction_scale": (0.2, 3.0),
            "mass_scale": (0.5, 1.5),
            "motor_scale": (0.5, 1.5),
            # The leg stand measured 0.13-0.37 of the commanded damping (records/leg_stand_20261109).
            "kd_scale": (0.1, 1.5),
            "sag_per_minute": (0.0, 0.5),
        }
        for name, (least, most) in bounds.items():
            low, high = (float(value) for value in getattr(self, name))
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(name + " needs a finite low <= high range")
            if low < least or high > most:
                raise ValueError(f"{name} must stay within ({least}, {most})")
        low, high = self.delay_range()
        if not (type(low) is int and type(high) is int and 0 <= low <= high <= 2):
            raise ValueError(
                "action_delay_controls is a whole count or (low, high) range of 0 to 2 controls"
            )
        if not 0.5 <= self.sag_floor <= 1.0:
            raise ValueError("sag_floor lies in [0.5, 1]")
        self.joint_ranges("joint_friction_nm")
        self.joint_ranges("armature_kg_m2")

    JOINT_BOUNDS = {"joint_friction_nm": (0.0, 1.0), "armature_kg_m2": (0.0, 0.01)}

    def joint_ranges(self, name):
        """Three closed (low, high) ranges, coxa, femur and tibia, for a per-joint field."""
        value = getattr(self, name)
        pairs = value if len(value) == 3 else (value, value, value)
        least, most = self.JOINT_BOUNDS[name]
        out = []
        for pair in pairs:
            if (
                not isinstance(pair, (tuple, list))
                or len(pair) != 2
                or not all(isinstance(v, (int, float)) for v in pair)
            ):
                raise ValueError(f"{name} is one (low, high) range or three, coxa, femur and tibia")
            low, high = (float(v) for v in pair)
            if not (math.isfinite(low) and math.isfinite(high) and least <= low <= high <= most):
                raise ValueError(f"{name} ranges lie within ({least}, {most}) with low <= high")
            out.append((low, high))
        return tuple(out)

    def delay_range(self):
        """The delay draw as a closed (low, high) range; the whole-count form means (0, count)."""
        value = self.action_delay_controls
        if type(value) is int:
            return (0, value)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return (value[0], value[1])
        return (value, value)

    def field_range(self, name):
        """The closed (low, high) range of a drawn field, for target scaling and calibration."""
        if name == "action_delay_controls":
            low, high = self.delay_range()
            return (float(low), float(high))
        low, high = getattr(self, name)
        return (float(low), float(high))


def randomization_overrides(items, base=None):
    """A ``DynamicsRandomization`` with ``FIELD=VALUE`` overrides; each value is a Python literal."""
    names = {field.name for field in fields(DynamicsRandomization)}
    options = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or key not in names:
            raise ValueError("Expected a DynamicsRandomization FIELD=VALUE, got " + item)
        options[key] = ast.literal_eval(value)
    return replace(DynamicsRandomization() if base is None else base, **options)


@dataclass(frozen=True)
class RowDraw:
    """One replica's dynamics for one episode; the joint fields run coxa, femur, tibia."""

    friction_scale: float
    mass_scale: float
    motor_scale: float
    kd_scale: float
    sag_per_minute: float
    action_delay_controls: int
    joint_friction_nm: tuple
    armature_kg_m2: tuple

    def record(self):
        """The flat values an environment keeps per row in ``randomization_draws``."""
        return {
            "friction_scale": self.friction_scale,
            "mass_scale": self.mass_scale,
            "motor_scale": self.motor_scale,
            "kd_scale": self.kd_scale,
            "action_delay_controls": self.action_delay_controls,
            "sag_per_minute": self.sag_per_minute,
            **{f"joint_friction_{j}_nm": v for j, v in zip(JOINT_TYPES, self.joint_friction_nm)},
            **{f"armature_{j}_kg_m2": v for j, v in zip(JOINT_TYPES, self.armature_kg_m2)},
        }


def record_keys():
    """The keys of ``RowDraw.record``, in order."""
    return (
        "friction_scale",
        "mass_scale",
        "motor_scale",
        "kd_scale",
        "action_delay_controls",
        "sag_per_minute",
        *(f"joint_friction_{j}_nm" for j in JOINT_TYPES),
        *(f"armature_{j}_kg_m2" for j in JOINT_TYPES),
    )


def draw(dynamics, seed, row, episode):
    """Row ``row``'s draw for its episode number ``episode`` under run seed ``seed``.

    The generator is seeded from (seed, DRAW_TAG, row, episode) alone, so a row's sequence is
    reproducible from the run seed and independent of batch width, threading, the simulator and
    the global torch and numpy streams. The order of the draws is fixed: the five scales, the
    delay (only when its range reaches above zero), then joint friction and armature, which come
    last so runs recorded before they existed keep their draws.
    """
    rng = np.random.default_rng((int(seed), DRAW_TAG, int(row), int(episode)))
    friction, mass, motor, kd, sag = (
        float(rng.uniform(low, high))
        for low, high in (
            dynamics.friction_scale,
            dynamics.mass_scale,
            dynamics.motor_scale,
            dynamics.kd_scale,
            dynamics.sag_per_minute,
        )
    )
    low_delay, high_delay = dynamics.delay_range()
    delay = int(rng.integers(low_delay, high_delay + 1)) if high_delay else 0
    joint_friction, armature = (
        tuple(float(rng.uniform(low, high)) for low, high in dynamics.joint_ranges(field))
        for field in ("joint_friction_nm", "armature_kg_m2")
    )
    return RowDraw(friction, mass, motor, kd, sag, delay, joint_friction, armature)
