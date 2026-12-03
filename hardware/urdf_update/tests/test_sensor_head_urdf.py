"""The candidate URDF with the sensor head loads in MuJoCo, and its builder keeps meshes within MuJoCo's limit."""

import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "hardware/urdf_update"))
import add_sensor_head  # noqa: E402
import sensor_mass_properties  # noqa: E402

URDF = ROOT / "hardware/urdf_update/out/hexapod_mkii_step_20261122_with_sensor_head.urdf"
MAX_FACES = 200_000
SENSORS = {
    "sensor_head_mid360": ("lidar.stl", 0.265),
    "sensor_head_gemini_336": ("camera.stl", 0.099),
}


def stl_faces(path):
    """Face count from a binary STL header, checked against the file's length."""
    with path.open("rb") as f:
        head = f.read(84)
    count = struct.unpack("<I", head[80:84])[0]
    if path.stat().st_size != 84 + 50 * count:
        raise ValueError(f"{path} is not a binary STL with {count} faces")
    return count


def sphere(rings, radius, centre):
    """A closed triangulated sphere on a grid of the given number of rings."""
    theta = np.linspace(0.0, np.pi, rings + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, 2 * rings + 1)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    grid = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)
    grid = grid * radius + centre
    a, b = grid[:-1, :-1], grid[:-1, 1:]
    c, d = grid[1:, :-1], grid[1:, 1:]
    return np.concatenate(
        [
            np.stack([a, c, b], axis=-2).reshape(-1, 3, 3),
            np.stack([b, c, d], axis=-2).reshape(-1, 3, 3),
        ]
    )


def random_mesh(rng, rings):
    """A sphere grid with jittered vertices, random radius and centre."""
    radius = rng.uniform(1.0, 200.0)
    mesh = sphere(rings, radius, rng.uniform(-500.0, 500.0, 3))
    points, index = np.unique(mesh.reshape(-1, 3), axis=0, return_inverse=True)
    points = points + rng.normal(0.0, 0.2 * radius / rings, points.shape)
    return points[index.reshape(-1)].reshape(-1, 3, 3)


def random_soup(rng, vertices, faces):
    """Random faces over a random point cloud, with each face's three corners distinct."""
    points = rng.uniform(-1.0, 1.0, (vertices, 3)) * rng.uniform(1.0, 300.0, 3)
    index = np.argsort(rng.random((faces, vertices)), axis=1)[:, :3]
    return points[index]


def generated_meshes(seed):
    rng = np.random.default_rng(seed)
    yield from (random_mesh(rng, rings) for rings in (8, 25, 60))
    yield from (random_soup(rng, v, f) for v, f in ((40, 3_000), (300, 12_000)))


def solid_properties(tri_m, mass=None, density=None):
    """Mass, centre of mass and inertia about it of a closed mesh, from signed tetrahedra."""
    a, b, c = tri_m[:, 0], tri_m[:, 1], tri_m[:, 2]
    volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    volume = volumes.sum()
    density = mass / volume if density is None else density
    centre = (volumes[:, None] * (a + b + c)).sum(axis=0) / (4.0 * volume)
    s = a + b + c
    second = sum(np.einsum("i,ij,ik->jk", volumes, v, v) for v in (a, b, c, s)) / 20.0
    second = density * second - density * volume * np.outer(centre, centre)
    return density * volume, centre, np.trace(second) * np.eye(3) - second


def combined(items):
    """Total mass, centre of mass and inertia about it of rigidly joined parts."""
    mass = sum(m for m, _, _ in items)
    centre = sum(m * c for m, c, _ in items) / mass
    inertia = sum(
        i + m * (np.dot(c - centre, c - centre) * np.eye(3) - np.outer(c - centre, c - centre))
        for m, c, i in items
    )
    return mass, centre, inertia


class SensorHeadUrdfTests(unittest.TestCase):
    def test_meshes_resolve_and_fit_mujoco(self):
        root = ET.parse(URDF).getroot()
        names = {m.get("filename", "") for m in root.iter("mesh")}
        self.assertTrue(names)
        for name in sorted(names):
            path = URDF.parent / name
            with self.subTest(mesh=name):
                self.assertTrue(path.is_file(), f"{name} does not resolve")
                self.assertLessEqual(stl_faces(path), MAX_FACES)

    def test_mujoco_loads_the_urdf_with_its_mass(self):
        script = (
            "import mujoco, sys\n"
            "spec = mujoco.MjSpec.from_file(sys.argv[1])\n"
            "spec.worldbody.first_body().add_freejoint()\n"
            "print(spec.compile().body_subtreemass[0])\n"
        )
        run = subprocess.run(
            [sys.executable, "-c", script, str(URDF)], capture_output=True, text=True
        )
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        self.assertAlmostEqual(float(run.stdout.split()[-1]), 8.747932, places=5)

    def test_rebuild_matches_the_committed_urdf_and_meshes(self):
        out_dir = URDF.parent
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "meshes").mkdir()
            target = Path(tmp) / URDF.name
            argv = [
                "add_sensor_head.py",
                str(out_dir / "hexapod_mkii_step_20261122_candidate.urdf"),
                str(ROOT / "hardware/sensor_head/out"),
                str(target),
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                add_sensor_head.main()
            self.assertEqual(target.read_bytes(), URDF.read_bytes())
            self.assertEqual(
                target.with_suffix(".json").read_bytes(), URDF.with_suffix(".json").read_bytes()
            )
            written = sorted((Path(tmp) / "meshes").iterdir())
            self.assertEqual(
                [m.name for m in written],
                [
                    "sensor_head_cable_livox.stl",
                    "sensor_head_cable_metal.stl",
                    "sensor_head_cable_usb.stl",
                    "sensor_head_plate.stl",
                    "sensor_head_screws.stl",
                ],
            )
            for mesh in written:
                committed = out_dir / "meshes" / mesh.name
                source = (
                    ROOT
                    / "hardware/sensor_head/out/render_meshes"
                    / mesh.name.removeprefix("sensor_head_")
                )
                with self.subTest(mesh=mesh.name):
                    self.assertLessEqual(stl_faces(mesh), MAX_FACES)
                    if stl_faces(source) <= MAX_FACES:
                        self.assertEqual(mesh.read_bytes(), source.read_bytes())
                    np.testing.assert_array_equal(
                        add_sensor_head.read_stl(str(mesh)),
                        add_sensor_head.read_stl(str(committed)),
                    )

    def test_body_inertial_and_sensor_joints_equal_main(self):
        root = ET.parse(URDF).getroot()
        body = root.find("link[@name='body']/inertial")
        self.assertEqual(
            body.find("origin").attrib,
            {"xyz": "-6.99486367357e-05 0.00218248483651 0.0359746391407", "rpy": "0 0 0"},
        )
        self.assertEqual(body.find("mass").attrib, {"value": "3.13169667767"})
        self.assertEqual(
            body.find("inertia").attrib,
            {
                "ixx": "0.0584797043304",
                "ixy": "-5.71219270024e-05",
                "ixz": "-2.52230621699e-06",
                "iyy": "0.0147230271858",
                "iyz": "-0.00289192738685",
                "izz": "0.0679363448398",
            },
        )
        for joint, origin in (
            ("body_to_mid360", {"xyz": "0 0.12 0.1117", "rpy": "0 0 0"}),
            ("body_to_gemini_336", {"xyz": "0 0.2 0.0767", "rpy": "-0.436332312999 0 0"}),
        ):
            with self.subTest(joint=joint):
                self.assertEqual(root.find(f"joint[@name='{joint}']/origin").attrib, origin)

    def test_sensors_are_boxes_of_their_published_size(self):
        body = ET.parse(URDF).getroot().find("link[@name='body']")
        for name, size in (
            ("sensor_head_mid360", [0.065, 0.065, 0.06]),
            ("sensor_head_gemini_336", [0.09, 0.0307, 0.025]),
        ):
            for tag in ("visual", "collision"):
                with self.subTest(part=name, tag=tag):
                    geometry = body.find(f"{tag}[@name='{name}']/geometry")
                    self.assertEqual([g.tag for g in geometry], ["box"])
                    self.assertEqual(
                        [float(v) for v in geometry.find("box").get("size").split()], size
                    )

    def test_sensor_frames_present(self):
        links = {link.get("name") for link in ET.parse(URDF).getroot().iter("link")}
        self.assertLessEqual({"mid360", "gemini_336", "body"}, links)


def random_head(rng):
    return dict(
        lens=dict(
            y=rng.uniform(100.0, 300.0),
            above_ground=rng.uniform(120.0, 250.0),
            pitch_down_deg=rng.uniform(0.0, 60.0),
        ),
        lidar_axis_y=rng.uniform(0.0, 200.0),
        plate_top_above_ground=rng.uniform(120.0, 200.0),
    )


class SensorBoxTests(unittest.TestCase):
    def test_lidar_stands_on_the_plate_and_camera_front_is_the_lens(self):
        rng = np.random.default_rng(336)
        above = add_sensor_head.ORIGIN_ABOVE_GROUND_MM
        for case in range(20):
            head = random_head(rng)
            boxes = add_sensor_head.sensor_boxes(head)
            with self.subTest(case=case):
                size, xyz, rpy = boxes["sensor_head_mid360"]
                np.testing.assert_allclose(size, [0.065, 0.065, 0.06])
                np.testing.assert_allclose(rpy, 0.0)
                np.testing.assert_allclose(
                    np.array(xyz) - [0.0, 0.0, size[2] / 2],
                    [
                        0.0,
                        head["lidar_axis_y"] * 1e-3,
                        (head["plate_top_above_ground"] - above) * 1e-3,
                    ],
                    atol=1e-12,
                )
                size, xyz, rpy = boxes["sensor_head_gemini_336"]
                np.testing.assert_allclose(size, [0.09, 0.0307, 0.025])
                roll = rpy[0]
                rot = np.array(
                    [[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]
                )
                pitch = np.radians(head["lens"]["pitch_down_deg"])
                np.testing.assert_allclose(rpy[1:], 0.0)
                np.testing.assert_allclose(
                    rot @ [0, 1, 0], [0, np.cos(pitch), -np.sin(pitch)], atol=1e-12
                )
                lens = [
                    0.0,
                    head["lens"]["y"] * 1e-3,
                    (head["lens"]["above_ground"] - above) * 1e-3,
                ]
                np.testing.assert_allclose(xyz + rot @ [0, size[1] / 2, 0], lens, atol=1e-12)

    def test_box_geometry_serializes_its_pose_and_size(self):
        rng = np.random.default_rng(360)
        for case in range(20):
            box = add_sensor_head.sensor_boxes(random_head(rng))["sensor_head_gemini_336"]
            link = ET.Element("link")
            add_sensor_head.add_geometry(link, "collision", "part", None, box)
            with self.subTest(case=case):
                origin, shape = link.find("collision/origin"), link.find("collision/geometry/box")
                for key, values in (("xyz", box[1]), ("rpy", box[2])):
                    np.testing.assert_allclose(
                        [float(v) for v in origin.get(key).split()], values, rtol=1e-11, atol=1e-15
                    )
                np.testing.assert_allclose([float(v) for v in shape.get("size").split()], box[0])
                self.assertIsNone(link.find("collision/geometry/mesh"))

    def test_mesh_geometry_keeps_its_file(self):
        link = ET.Element("link")
        add_sensor_head.add_geometry(link, "visual", "part", "0 0 0 1", "meshes/a.stl")
        self.assertEqual(link.find("visual/geometry/mesh").get("filename"), "meshes/a.stl")
        self.assertIsNone(link.find("visual/geometry/box"))


class SensorMassPropertiesTests(unittest.TestCase):
    def write_head(self, tmp, rng, lidar_offset_mm, camera_offset_mm=0.0):
        (tmp / "render_meshes").mkdir(parents=True)
        meshes = {}
        for name in ("lidar.stl", "camera.stl"):
            meshes[name] = random_mesh(rng, 8)
            add_sensor_head.write_stl(str(tmp / "render_meshes" / name), meshes[name])
        read = {n: add_sensor_head.read_stl(str(tmp / "render_meshes" / n)) for n in meshes}
        above = add_sensor_head.ORIGIN_ABOVE_GROUND_MM
        head = dict(
            heights_above_ground=dict(
                lidar_top=float(read["lidar.stl"][:, :, 2].max()) + above + lidar_offset_mm,
                camera_top=float(read["camera.stl"][:, :, 2].max()) + above + camera_offset_mm,
            )
        )
        (tmp / "sensor_head.json").write_text(json.dumps(head))
        return read

    def run_main(self, tmp):
        argv = ["sensor_mass_properties.py", str(tmp)]
        with patch.object(sys, "argv", argv):
            sensor_mass_properties.main()

    def test_main_records_each_sensor_from_its_mesh(self):
        for seed in range(4):
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                read = self.write_head(tmp, np.random.default_rng(seed), 0.0)
                self.run_main(tmp)
                record = json.loads((tmp / "sensor_mass_properties.json").read_text())
                self.assertEqual(
                    record["sensor_head_json_sha256"],
                    hashlib.sha256((tmp / "sensor_head.json").read_bytes()).hexdigest(),
                )
                self.assertEqual(sorted(record["parts"]), sorted(SENSORS))
                for name, (mesh, kg) in SENSORS.items():
                    mass, com, inertia = solid_properties(read[mesh] * 1e-3, kg)
                    got = record["parts"][name]
                    with self.subTest(seed=seed, part=name):
                        self.assertAlmostEqual(got["mass_kg"], mass, places=12)
                        np.testing.assert_allclose(got["centre_of_mass_m"], com, atol=1e-12)
                        np.testing.assert_allclose(
                            got["inertia_kg_m2"], inertia, rtol=1e-7, atol=1e-15
                        )

    def test_main_keeps_the_previous_record_when_a_mesh_misses_the_design(self):
        for seed, offset in ((5, (0.2, 0.0)), (6, (-3.0, 0.0)), (7, (0.0, 0.2)), (8, (0.0, -3.0))):
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                self.write_head(tmp, np.random.default_rng(seed), *offset)
                (tmp / "sensor_mass_properties.json").write_text("previous")
                with self.subTest(offset=offset):
                    with self.assertRaises(ValueError):
                        self.run_main(tmp)
                    self.assertEqual((tmp / "sensor_mass_properties.json").read_text(), "previous")


class FaceLimitTests(unittest.TestCase):
    def test_mesh_within_limit_is_unchanged(self):
        mesh = sphere(10, 5.0, np.zeros(3))
        before = mesh.copy()
        np.testing.assert_array_equal(add_sensor_head.limit_faces(mesh, len(mesh)), before)
        np.testing.assert_array_equal(mesh, before)

    def test_repeated_faces_end_the_search(self):
        mesh = np.tile(sphere(10, 5.0, np.zeros(3)), (5, 1, 1))
        out = add_sensor_head.limit_faces(mesh, len(mesh) - 1)
        self.assertLess(len(mesh) // 10, len(out))
        self.assertLessEqual(len(out), len(mesh) // 5)
        np.testing.assert_allclose(
            out.reshape(-1, 3).min(axis=0), mesh.reshape(-1, 3).min(axis=0), atol=0.5
        )
        np.testing.assert_allclose(
            out.reshape(-1, 3).max(axis=0), mesh.reshape(-1, 3).max(axis=0), atol=0.5
        )

    def test_large_meshes_fit_and_keep_their_extent(self):
        rng = np.random.default_rng(116)
        for rings, limit in ((120, 5_000), (200, 20_000), (90, 3_000)):
            radius = rng.uniform(5.0, 50.0)
            mesh = sphere(rings, radius, rng.uniform(-100.0, 100.0, 3))
            with self.subTest(rings=rings, limit=limit):
                out = add_sensor_head.limit_faces(mesh, limit)
                self.assertLess(limit // 2, len(out))
                self.assertLessEqual(len(out), limit)
                pts, ref = out.reshape(-1, 3), mesh.reshape(-1, 3)
                np.testing.assert_allclose(pts.min(axis=0), ref.min(axis=0), atol=0.02 * radius)
                np.testing.assert_allclose(pts.max(axis=0), ref.max(axis=0), atol=0.02 * radius)
                area = np.linalg.norm(
                    np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0]), axis=1
                )
                self.assertTrue((area > 0).all())

    def test_written_stl_reads_back(self):
        mesh = add_sensor_head.limit_faces(sphere(60, 20.0, np.array([1.0, 2.0, 3.0])), 4_000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mesh.stl"
            add_sensor_head.write_stl(str(path), mesh)
            self.assertEqual(stl_faces(path), len(mesh))
            np.testing.assert_allclose(
                add_sensor_head.read_stl(str(path)), mesh.astype(np.float32), rtol=0, atol=0
            )


class GeneratedMeshTests(unittest.TestCase):
    def test_clustering_moves_the_bounding_box_by_at_most_one_cell(self):
        for seed in range(4):
            for mesh in generated_meshes(seed):
                lo, hi = mesh.reshape(-1, 3).min(axis=0), mesh.reshape(-1, 3).max(axis=0)
                for share in (0.01, 0.05, 0.2):
                    cell = share * float((hi - lo).max())
                    with self.subTest(seed=seed, faces=len(mesh), share=share):
                        out = add_sensor_head.cluster_vertices(mesh, cell)
                        self.assertLess(0, len(out))
                        self.assertLessEqual(len(out), len(mesh))
                        pts = out.reshape(-1, 3)
                        self.assertLessEqual(np.abs(pts.min(axis=0) - lo).max(), cell)
                        self.assertLessEqual(np.abs(pts.max(axis=0) - hi).max(), cell)
                        cells = np.unique(np.floor((mesh.reshape(-1, 3) - lo) / cell), axis=0)
                        corners, faces = np.unique(pts, axis=0, return_inverse=True)
                        self.assertLessEqual(len(corners), len(cells))
                        faces = faces.reshape(-1, 3)
                        self.assertTrue((faces[:, 0] != faces[:, 1]).all())
                        self.assertTrue((faces[:, 1] != faces[:, 2]).all())
                        self.assertTrue((faces[:, 0] != faces[:, 2]).all())
                        self.assertEqual(len(np.unique(np.sort(faces, axis=1), axis=0)), len(out))

    def test_limit_faces_fits_the_limit(self):
        for seed in range(4):
            rng = np.random.default_rng(1_000 + seed)
            for mesh in generated_meshes(seed):
                limit = int(rng.integers(len(mesh) // 10, len(mesh) // 2))
                with self.subTest(seed=seed, faces=len(mesh), limit=limit):
                    out = add_sensor_head.limit_faces(mesh, limit)
                    self.assertLess(0, len(out))
                    self.assertLessEqual(len(out), limit)

    def test_mesh_within_the_limit_comes_back_unchanged(self):
        for seed in range(4):
            rng = np.random.default_rng(2_000 + seed)
            for mesh in generated_meshes(seed):
                for limit in (len(mesh), len(mesh) + int(rng.integers(1, 1_000))):
                    with self.subTest(seed=seed, faces=len(mesh), limit=limit):
                        before = mesh.copy()
                        out = add_sensor_head.limit_faces(mesh, limit)
                        np.testing.assert_array_equal(out, before)
                        np.testing.assert_array_equal(mesh, before)

    def test_write_stl_reads_back_with_the_same_faces(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seed in range(4):
                for i, mesh in enumerate(generated_meshes(seed)):
                    path = Path(tmp) / f"{seed}_{i}.stl"
                    with self.subTest(seed=seed, faces=len(mesh)):
                        add_sensor_head.write_stl(str(path), mesh)
                        self.assertEqual(stl_faces(path), len(mesh))
                        np.testing.assert_array_equal(
                            add_sensor_head.read_stl(str(path)), mesh.astype(np.float32)
                        )

    def test_main_limits_large_meshes_and_takes_mass_from_the_full_ones(self):
        rng = np.random.default_rng(7)
        meshes = {p["mesh"]: random_mesh(rng, 6) for p in add_sensor_head.PARTS}
        meshes["camera.stl"] = random_mesh(rng, 30)
        meshes["cable_usb.stl"] = random_mesh(rng, 40)
        limit = 1_000
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "head/render_meshes").mkdir(parents=True)
            (tmp / "out/meshes").mkdir(parents=True)
            for name, mesh in meshes.items():
                add_sensor_head.write_stl(str(tmp / "head/render_meshes" / name), mesh)
            full = {
                n: add_sensor_head.read_stl(str(tmp / "head/render_meshes" / n)) for n in meshes
            }
            above = add_sensor_head.ORIGIN_ABOVE_GROUND_MM
            plate = add_sensor_head.PARTS[0]
            head = dict(
                lens=dict(y=200.0, above_ground=174.5, pitch_down_deg=25.0),
                lidar_axis_y=120.0,
                lidar_origin_above_ground=209.5,
                heights_above_ground=dict(
                    lidar_top=float(full["lidar.stl"][:, :, 2].max()) + above,
                    camera_top=float(full["camera.stl"][:, :, 2].max()) + above,
                ),
                plate_top_above_ground=162.5,
                plate_mass_g=solid_properties(full[plate["mesh"]] * 1e-3, density=plate["density"])[
                    0
                ]
                * 1e3,
            )
            (tmp / "head/sensor_head.json").write_text(json.dumps(head))
            (tmp / "head/sensor_mass_properties.json").write_text(
                json.dumps(sensor_mass_properties.record(str(tmp / "head")))
            )
            (tmp / "candidate.urdf").write_text(
                '<robot name="candidate"><link name="body"><inertial>'
                '<origin xyz="0 0 0" rpy="0 0 0"/><mass value="5"/>'
                '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>'
                "</inertial></link></robot>"
            )
            target = tmp / "out/robot.urdf"
            argv = [
                "add_sensor_head.py",
                str(tmp / "candidate.urdf"),
                str(tmp / "head"),
                str(target),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(add_sensor_head, "MAX_FACES", limit),
                redirect_stdout(io.StringIO()),
            ):
                add_sensor_head.main()

            for name in sorted(
                {m.get("filename") for m in ET.parse(target).getroot().iter("mesh")}
            ):
                written, source = (
                    target.parent / name,
                    tmp / "head/render_meshes" / name.removeprefix("meshes/sensor_head_"),
                )
                with self.subTest(mesh=name):
                    self.assertLessEqual(stl_faces(written), limit)
                    if len(meshes[source.name]) <= limit:
                        self.assertEqual(written.read_bytes(), source.read_bytes())
            record = json.loads(target.with_suffix(".json").read_text())
            parts = [
                solid_properties(full[p["mesh"]] * 1e-3, p.get("mass"), p.get("density"))
                for p in add_sensor_head.PARTS
            ]
            self.assertAlmostEqual(
                record["sensor_head_mass_kg"], sum(m for m, _, _ in parts), places=6
            )
            body = ET.parse(target).getroot().find("link[@name='body']/inertial")
            mass, com, inertia = combined([(5.0, np.zeros(3), np.eye(3))] + parts)
            i = {k: float(v) for k, v in body.find("inertia").attrib.items()}
            np.testing.assert_allclose(float(body.find("mass").get("value")), mass, rtol=1e-9)
            np.testing.assert_allclose(
                [float(v) for v in body.find("origin").get("xyz").split()], com, atol=1e-12
            )
            np.testing.assert_allclose(
                [i["ixx"], i["iyy"], i["izz"], i["ixy"], i["ixz"], i["iyz"]],
                inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]],
                rtol=1e-9,
                atol=1e-15,
            )
            moved = dict(head, lidar_axis_y=head["lidar_axis_y"] + 1.0)
            (tmp / "head/sensor_head.json").write_text(json.dumps(moved))
            with (
                patch.object(sys, "argv", argv),
                redirect_stdout(io.StringIO()),
                self.assertRaises(ValueError),
            ):
                add_sensor_head.main()


if __name__ == "__main__":
    unittest.main()
