"""Rigid-body mass properties: closed-mesh integrals, frame changes and aggregation (numpy only)."""

from __future__ import annotations

import numpy as np

_CANON = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 120.0


def mesh_props(tri: np.ndarray):
    """Closed triangle mesh (n, 3, 3) -> (volume, centre of mass, unit-density inertia about that centre)."""
    det = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
    vol = det.sum() / 6.0
    com = (det[:, None] * tri.sum(1)).sum(0) / 24.0 / vol
    A = np.transpose(tri, (0, 2, 1))  # columns are the vertices
    cov = np.einsum("n,nij,jk,nlk->il", det, A, _CANON, A)
    I0 = np.trace(cov) * np.eye(3) - cov
    Ic = I0 - vol * (com @ com * np.eye(3) - np.outer(com, com))
    if vol < 0:
        vol, Ic = -vol, -Ic
    return float(vol), com, Ic


def quat_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def aggregate(items):
    """items: iterable of (mass, com (3,), inertia about own com (3,3)), all in one frame -> (mass, com, inertia about com)."""
    items = [(m, np.asarray(c, float), np.asarray(I, float)) for m, c, I in items if m > 0]  # noqa: E741
    M = sum(m for m, _, _ in items)
    if M <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    com = sum(m * c for m, c, _ in items) / M
    I = np.zeros((3, 3))  # noqa: E741
    for m, c, Ii in items:
        d = c - com
        I += Ii + m * (d @ d * np.eye(3) - np.outer(d, d))  # noqa: E741
    return float(M), com, I
