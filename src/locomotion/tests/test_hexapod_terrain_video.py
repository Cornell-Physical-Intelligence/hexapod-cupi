"""Check the CPU parts of the terrain video tool: start parsing, course placement, the held case and course loading."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "src/locomotion/hexapod/tools/terrain_video.py"
TYPES = ["random_rough", "random_rough", "slope", "slope", "stairs_inv", "stairs_inv"]


def load():
    spec = importlib.util.spec_from_file_location("hexapod_terrain_video", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TerrainVideoTests(unittest.TestCase):
    def setUp(self):
        self.tool = load()

    def test_start_names_the_first_column_of_a_type_and_a_level(self):
        self.assertEqual(self.tool.parse_start("stairs_inv:3", TYPES, 10), (4, 3))
        self.assertEqual(self.tool.parse_start("random_rough:0", TYPES, 10), (0, 0))
        for text in ("stairs_inv:10", "stairs_inv:-1", "pit:2", "stairs_inv", "slope:x"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.tool.parse_start(text, TYPES, 10)

    def test_placement_puts_the_tile_origin_at_zero_and_higher_levels_ahead(self):
        origin = np.array([3.0, -1.0, 0.04])
        vertices = np.array([origin, origin + [2.0, 0.0, 0.0], origin + [0.0, 1.0, 0.1]])
        placed = self.tool.place_course(vertices, origin)
        np.testing.assert_allclose(placed[0], [0.0, 0.0, 0.0], atol=1e-12)
        # The next level (+x) lies ahead of the robot, whose body forward is world -y.
        np.testing.assert_allclose(placed[1], [0.0, -2.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(placed[2], [1.0, 0.0, 0.1], atol=1e-12)
        self.assertEqual(placed.dtype, np.float64)

    def test_hold_case_fits_the_evaluation_episode(self):
        case = self.tool.hold_case("terrain_slope_level2", (0.05, 0.0, 0.0), 50.0)
        self.assertEqual(
            case,
            {
                "case_id": "terrain_slope_level2",
                "profile": "terrain_hold",
                "controls": 2500,
                "command": [0.05, 0.0, 0.0],
            },
        )
        for seconds, command in (
            (60.0, (0.05, 0, 0)),
            (0.0, (0.05, 0, 0)),
            (10.0, (float("nan"), 0, 0)),
        ):
            with self.subTest(seconds=seconds, command=command), self.assertRaises(ValueError):
                self.tool.hold_case("x", command, seconds)

    def write_course(self, directory, origins=None):
        origins = np.zeros((10, len(TYPES), 3)) if origins is None else origins
        path = Path(directory) / self.tool.COURSE_FILE
        np.savez_compressed(
            path,
            vertices=np.zeros((3, 3)),
            faces=np.array([[0, 1, 2]], dtype=np.int64),
            origins=origins,
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        record = {
            "schema": self.tool.SCHEMA,
            "levels": 10,
            "column_types": TYPES,
            "course_sha256": digest,
        }
        (Path(directory) / self.tool.RECORD_FILE).write_text(json.dumps(record))
        return digest

    def test_course_loads_only_with_its_declared_hash_and_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            digest = self.write_course(directory)
            record, course = self.tool.load_course(directory, digest)
            self.assertEqual(record["column_types"], TYPES)
            self.assertEqual(course["origins"].shape, (10, len(TYPES), 3))
            with self.assertRaises(ValueError):
                self.tool.load_course(directory, "0" * 64)
        with tempfile.TemporaryDirectory() as directory:
            digest = self.write_course(directory, origins=np.zeros((9, len(TYPES), 3)))
            with self.assertRaises(ValueError):
                self.tool.load_course(directory, digest)

    def test_record_requires_the_play_arguments_after_a_separator(self):
        with self.assertRaises(SystemExit):
            self.tool.main(
                ["record", "--course", "x", "--course-sha256", "y", "--start", "slope:1"]
            )
        with self.assertRaises(SystemExit):
            self.tool.main(["video"])


if __name__ == "__main__":
    unittest.main()
