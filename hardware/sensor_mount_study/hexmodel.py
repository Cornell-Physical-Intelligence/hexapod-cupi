"""Minimal URDF + binary-STL kinematics for the approved hexapod model (numpy only).

Body frame (from the repo's ARCHITECTURE.md): forward = -Y, left = +X, up = +Z.
Everything returned here is in the body frame unless stated otherwise.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET

import numpy as np


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def transform(xyz, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def axis_rotation(axis, q: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)
    return T


def _origin(el) -> np.ndarray:
    o = el.find("origin")
    if o is None:
        return np.eye(4)
    xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
    return transform(xyz, rpy)


def load_stl(path: str) -> np.ndarray:
    """Binary STL -> (n, 3, 3) float64 triangle vertices."""
    with open(path, "rb") as f:
        f.seek(80)
        n = int(np.frombuffer(f.read(4), "<u4")[0])
        rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        data = np.frombuffer(f.read(n * rec.itemsize), rec, count=n)
    return data["v"].astype(np.float64)


class Model:
    LEGS = ("lf", "lm", "lr", "rf", "rm", "rr")

    def __init__(
        self,
        robot_dir: str | None = None,
        urdf_path: str | None = None,
        stance_path: str | None = None,
    ):
        """Either the approved model's folder, or any URDF with the same joints plus a stance.json."""
        if urdf_path is None:
            self.dir = robot_dir
            active = json.load(open(os.path.join(os.path.dirname(robot_dir), "active_model.json")))
            self.urdf_path = os.path.join(
                os.path.dirname(os.path.dirname(robot_dir)), active["urdf"]["path"]
            )
            self.stance = json.load(open(os.path.join(robot_dir, "stance.json")))
        else:
            self.dir = os.path.dirname(urdf_path)
            self.urdf_path = urdf_path
            self.stance = json.load(open(stance_path))
        root = ET.parse(self.urdf_path).getroot()
        udir = os.path.dirname(self.urdf_path)
        self.visuals: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for link in root.findall("link"):
            items = []
            for vis in link.findall("visual"):
                mesh = vis.find("geometry/mesh")
                if mesh is None:
                    continue
                scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
                items.append(
                    (
                        os.path.normpath(os.path.join(udir, mesh.get("filename"))),
                        _origin(vis),
                        scale,
                    )
                )
            self.visuals[link.get("name")] = items
        self.joints = {}
        for j in root.findall("joint"):
            lim = j.find("limit")
            self.joints[j.get("name")] = dict(
                parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                T=_origin(j),
                axis=[float(v) for v in j.find("axis").get("xyz").split()]
                if j.find("axis") is not None
                else [0, 0, 1],
                lower=float(lim.get("lower")) if lim is not None else -np.inf,
                upper=float(lim.get("upper")) if lim is not None else np.inf,
            )
        self.joint_names = list(self.stance["joint_names"])
        self.q_nominal = dict(zip(self.joint_names, self.stance["nominal_joint_position_rad"]))
        self.toe_local = dict(
            zip(self.stance["toe_names"], np.array(self.stance["toe_local_points_m"]))
        )
        self.root_height = float(self.stance["root_height_m"])
        self._mesh_cache: dict[str, np.ndarray] = {}
        self._sample_cache: dict[tuple[str, float], np.ndarray] = {}

    # ---- kinematics -------------------------------------------------------
    def fk(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        T = {"body": np.eye(4)}
        pending = dict(self.joints)
        while pending:
            for name, j in list(pending.items()):
                if j["parent"] in T:
                    T[j["child"]] = (
                        T[j["parent"]] @ j["T"] @ axis_rotation(j["axis"], q.get(name, 0.0))
                    )
                    del pending[name]
        return T

    def leg_joints(self, leg: str) -> list[str]:
        return [f"{leg}_coxa_yaw", f"{leg}_femur_pitch", f"{leg}_tibia_pitch"]

    def toe(self, leg: str, q3) -> np.ndarray:
        names = self.leg_joints(leg)
        T = np.eye(4)
        for n, a in zip(names, q3):
            j = self.joints[n]
            T = T @ j["T"] @ axis_rotation(j["axis"], a)
        return (T @ np.append(self.toe_local[f"{leg}_tibia"], 1.0))[:3]

    def ik(self, leg: str, target, q0=None, iters: int = 60) -> tuple[np.ndarray, float, bool]:
        """Damped Newton IK for one 3-DOF leg. Returns (q3, residual_m, within_limits)."""
        names = self.leg_joints(leg)
        q = np.array([self.q_nominal[n] for n in names] if q0 is None else q0, float)
        target = np.asarray(target, float)
        for _ in range(iters):
            e = target - self.toe(leg, q)
            if np.linalg.norm(e) < 1e-9:
                break
            J = np.zeros((3, 3))
            for k in range(3):
                dq = np.zeros(3)
                dq[k] = 1e-6
                J[:, k] = (self.toe(leg, q + dq) - self.toe(leg, q - dq)) / 2e-6
            step = np.linalg.solve(J.T @ J + 1e-8 * np.eye(3), J.T @ e)
            q = q + np.clip(step, -0.3, 0.3)
        res = float(np.linalg.norm(target - self.toe(leg, q)))
        ok = all(
            self.joints[n]["lower"] - 1e-6 <= a <= self.joints[n]["upper"] + 1e-6
            for n, a in zip(names, q)
        )
        return q, res, ok

    # ---- geometry ---------------------------------------------------------
    def mesh(self, path: str) -> np.ndarray:
        if path not in self._mesh_cache:
            self._mesh_cache[path] = load_stl(path)
        return self._mesh_cache[path]

    def link_triangles(self, link: str) -> np.ndarray:
        out = []
        for path, T, scale in self.visuals[link]:
            tri = self.mesh(path) * scale
            out.append(tri @ T[:3, :3].T + T[:3, 3])
        return np.concatenate(out) if out else np.zeros((0, 3, 3))

    def link_points(self, link: str, spacing: float, seed: int = 0) -> np.ndarray:
        """Area-uniform surface samples in the link frame, about one point per spacing^2."""
        key = (link, spacing)
        if key not in self._sample_cache:
            tri = self.link_triangles(link)
            rng = np.random.default_rng(seed + (abs(hash(link)) % 9973) * 0)
            a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
            area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            want = area / spacing**2
            n = np.floor(want).astype(int) + (rng.random(len(tri)) < (want - np.floor(want)))
            idx = np.repeat(np.arange(len(tri)), n)
            u, v = rng.random(len(idx)), rng.random(len(idx))
            flip = u + v > 1
            u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
            self._sample_cache[key] = (
                a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
            ).astype(np.float32)
        return self._sample_cache[key]

    def posed_points(
        self, q: dict[str, float], spacing: float, links=None
    ) -> dict[str, np.ndarray]:
        T = self.fk(q)
        out = {}
        for link in links or self.visuals:
            p = self.link_points(link, spacing)
            out[link] = p @ T[link][:3, :3].T.astype(np.float32) + T[link][:3, 3].astype(np.float32)
        return out
