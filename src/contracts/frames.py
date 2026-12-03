"""Body axes of the robot-front frame and of the legacy policy frame, and the remap between them.

The robot-front frame takes forward as body +Y (the sensor end), left as body -X and up as body +Z.
Commands, poses and sensor data that cross module boundaries use it. The legacy policy frame takes
forward as body -Y, left as body +X and up as body +Z; ``c48_long`` trained in it. A fixed 180 degree
turn about body Z separates the two frames; the navigation names keep the legacy policy frame.
``LEGS`` names each leg for its place in the legacy frame; ``JOINT_PERMUTATION`` gives, for each
of the 18 joints, the joint of the end-to-end partner leg that takes its place after the turn.
"""

from __future__ import annotations

import math

__all__ = [
    "BODY_TO_NAVIGATION_MATRIX",
    "FORWARD_AXIS_INDEX",
    "FRONT_FORWARD_IN_BODY",
    "FRONT_LEFT_IN_BODY",
    "FRONT_UP_IN_BODY",
    "JOINT_PERMUTATION",
    "LATERAL_AXIS_INDEX",
    "LEGS",
    "NAVIGATION_FORWARD_IN_BODY",
    "NAVIGATION_LATERAL_IN_BODY",
    "NAVIGATION_UP_IN_BODY",
    "SCHEMA_VERSION",
    "UP_AXIS_INDEX",
    "body_to_front",
    "body_to_navigation",
    "front_to_body",
    "navigation_to_body",
    "swap_heading",
    "swap_joints",
    "swap_vector",
]

SCHEMA_VERSION = 1

FRONT_FORWARD_IN_BODY: tuple[float, float, float] = (0.0, 1.0, 0.0)
FRONT_LEFT_IN_BODY: tuple[float, float, float] = (-1.0, 0.0, 0.0)
FRONT_UP_IN_BODY: tuple[float, float, float] = (0.0, 0.0, 1.0)

#: Unit vectors of the navigation axes, written in imported-body coordinates.
NAVIGATION_FORWARD_IN_BODY: tuple[float, float, float] = (0.0, -1.0, 0.0)
NAVIGATION_LATERAL_IN_BODY: tuple[float, float, float] = (1.0, 0.0, 0.0)
NAVIGATION_UP_IN_BODY: tuple[float, float, float] = (0.0, 0.0, 1.0)

#: Row-major rotation taking a body vector to ``[forward, lateral, up]``. Each
#: row is the corresponding navigation axis expressed in body coordinates.
BODY_TO_NAVIGATION_MATRIX: tuple[tuple[float, float, float], ...] = (
    NAVIGATION_FORWARD_IN_BODY,
    NAVIGATION_LATERAL_IN_BODY,
    NAVIGATION_UP_IN_BODY,
)

#: Component indices inside a navigation-frame 3-vector, matching the command
#: order ``[forward, lateral, yaw]`` used by :mod:`contracts.command`.
FORWARD_AXIS_INDEX = 0
LATERAL_AXIS_INDEX = 1
UP_AXIS_INDEX = 2

LEGS = ("lf", "lm", "lr", "rf", "rm", "rr")


def body_to_front(
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate an imported-body vector into robot-front ``[forward, left, up]``."""

    body_x, body_y, body_z = (float(component) for component in vector)
    return (body_y, -body_x, body_z)


def front_to_body(
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate a robot-front ``[forward, left, up]`` vector back into imported-body axes."""

    forward, left, up = (float(component) for component in vector)
    return (-left, forward, up)


def body_to_navigation(
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate an imported-body vector into legacy policy ``[forward, lateral, up]``."""

    body_x, body_y, body_z = (float(component) for component in vector)
    return (-body_y, body_x, body_z)


def navigation_to_body(
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate a legacy policy ``[forward, lateral, up]`` vector back into imported-body axes."""

    forward, lateral, up = (float(component) for component in vector)
    return (lateral, -forward, up)


def swap_vector(
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Express a ``[forward, left, up]`` vector of one frame in the other frame.

    The map serves both directions. It also carries a ``[forward, left, yaw rate]`` command,
    a rotation rate and a gravity direction: the up and yaw components keep their value.
    """

    forward, left, up = (float(component) for component in vector)
    return (-forward, -left, up)


def swap_heading(heading_rad: float) -> float:
    """Express a world heading of one frame's forward axis in the other frame, in ``(-pi, pi]``."""

    turned = math.remainder(float(heading_rad) + math.pi, 2 * math.pi)
    return math.pi if turned == -math.pi else turned


def swap_joints(values):
    """Reorder 18 per-joint values of one frame into the joint order of the other frame.

    Joint signs keep their value: the approved model's paired legs mirror each other under the
    180 degree turn.
    """

    values = tuple(values)
    if len(values) != 3 * len(LEGS):
        raise ValueError(f"Expected {3 * len(LEGS)} joint values, got {len(values)}")
    return tuple(
        values[3 * (len(LEGS) - 1 - leg) + joint] for leg in range(len(LEGS)) for joint in range(3)
    )


JOINT_PERMUTATION: tuple[int, ...] = swap_joints(range(3 * len(LEGS)))
