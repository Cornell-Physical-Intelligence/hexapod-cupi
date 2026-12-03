import math
import random
import unittest

from contracts.frames import (
    JOINT_PERMUTATION,
    LEGS,
    body_to_front,
    body_to_navigation,
    front_to_body,
    swap_heading,
    swap_joints,
    swap_vector,
)

APPROVED_JOINT_NAMES = (
    "lf_coxa_yaw",
    "lf_femur_pitch",
    "lf_tibia_pitch",
    "lm_coxa_yaw",
    "lm_femur_pitch",
    "lm_tibia_pitch",
    "lr_coxa_yaw",
    "lr_femur_pitch",
    "lr_tibia_pitch",
    "rf_coxa_yaw",
    "rf_femur_pitch",
    "rf_tibia_pitch",
    "rm_coxa_yaw",
    "rm_femur_pitch",
    "rm_tibia_pitch",
    "rr_coxa_yaw",
    "rr_femur_pitch",
    "rr_tibia_pitch",
)
END_TO_END_PARTNER = {"lf": "rr", "lm": "rm", "lr": "rf", "rf": "lr", "rm": "lm", "rr": "lf"}
SENSOR_END = (0.0, 1.0, 0.0)
FRONT_LEFT = (-1.0, 0.0, 0.0)
UP = (0.0, 0.0, 1.0)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def generated_vectors(count=200):
    draw = random.Random(20261203)
    return [
        (draw.uniform(-5.0, 5.0), draw.uniform(-5.0, 5.0), draw.uniform(-5.0, 5.0))
        for _ in range(count)
    ]


class FrontFrameTests(unittest.TestCase):
    def test_forward_is_the_sensor_end_and_left_is_body_minus_x(self):
        self.assertEqual(body_to_front(SENSOR_END), (1, 0, 0))
        self.assertEqual(body_to_front(FRONT_LEFT), (0, 1, 0))
        self.assertEqual(body_to_front(UP), (0, 0, 1))
        for vector in generated_vectors():
            expected = (dot(vector, SENSOR_END), dot(vector, FRONT_LEFT), dot(vector, UP))
            self.assertEqual(body_to_front(vector), expected)
            self.assertEqual(front_to_body(body_to_front(vector)), vector)

    def test_the_remap_turns_the_legacy_axes_onto_the_front_axes(self):
        for vector in generated_vectors():
            self.assertEqual(swap_vector(body_to_navigation(vector)), body_to_front(vector))

    def test_the_remap_is_its_own_inverse(self):
        for vector in generated_vectors():
            self.assertEqual(swap_vector(swap_vector(vector)), vector)
        identity = tuple(range(18))
        self.assertEqual(swap_joints(swap_joints(identity)), identity)

    def test_a_heading_turns_half_a_circle_within_the_half_open_interval(self):
        self.assertEqual(swap_heading(0.0), math.pi)
        self.assertEqual(swap_heading(2 * math.pi), math.pi)
        self.assertAlmostEqual(swap_heading(math.pi / 2), -math.pi / 2)
        draw = random.Random(3)
        for _ in range(200):
            heading = draw.uniform(-20.0, 20.0)
            turned = swap_heading(heading)
            self.assertTrue(-math.pi < turned <= math.pi)
            self.assertAlmostEqual(math.cos(turned), -math.cos(heading))
            self.assertAlmostEqual(math.sin(turned), -math.sin(heading))
            back = swap_heading(turned)
            self.assertAlmostEqual(math.cos(back), math.cos(heading))
            self.assertAlmostEqual(math.sin(back), math.sin(heading))

    def test_a_command_keeps_its_yaw_rate_and_reverses_its_translation(self):
        self.assertEqual(swap_vector((0.0, 0.0, 0.2)), (0.0, 0.0, 0.2))
        self.assertEqual(swap_vector((0.05, 0.0, -0.15)), (-0.05, 0.0, -0.15))
        self.assertEqual(swap_vector((0.0, 0.025, 0.0)), (0.0, -0.025, 0.0))

    def test_each_joint_trades_places_with_the_same_joint_of_the_end_to_end_partner(self):
        self.assertEqual(tuple(f"{leg}_coxa_yaw" for leg in LEGS), APPROVED_JOINT_NAMES[::3])
        for name, source in zip(APPROVED_JOINT_NAMES, swap_joints(APPROVED_JOINT_NAMES)):
            leg, joint = name.split("_", 1)
            self.assertEqual(source, f"{END_TO_END_PARTNER[leg]}_{joint}")
        self.assertEqual(
            JOINT_PERMUTATION, (15, 16, 17, 12, 13, 14, 9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2)
        )

    def test_joint_values_need_eighteen_entries(self):
        with self.assertRaises(ValueError):
            swap_joints(range(19))


if __name__ == "__main__":
    unittest.main()
