"""Check the simulator-free dynamics draws (``locomotion.robots.dynamics``) that the surrogate and native replicas share."""

import unittest

from locomotion.robots.dynamics import (
    DynamicsRandomization,
    RowDraw,
    draw,
    randomization_overrides,
    record_keys,
)

# The five leg-stand fitted axes, as the bm0 chain trains and judges under them.
FIT = DynamicsRandomization(
    action_delay_controls=(1, 2),
    kd_scale=(0.13, 0.37),
    friction_scale=(0.45, 0.6),
    joint_friction_nm=((0.0335, 0.0622), (0.1387, 0.2576), (0.018, 0.0335)),
    armature_kg_m2=((0.0, 0.0001), (0.0, 0.00058), (0.0, 0.00049)),
)


class DrawTests(unittest.TestCase):
    def assertPinned(self, values, pinned):
        # The last bit of a scaled uniform draw differs between CPU platforms (macOS arm64 and the
        # Linux x86 CI runner differ in the tibia friction's last bit), so the floats are pinned to
        # 12 significant digits: a changed generator, tag or draw order moves them far more.
        for value, want in zip(values, pinned, strict=True):
            self.assertAlmostEqual(value, want, delta=1e-12 * abs(want))

    def test_recorded_draws_are_pinned(self):
        # Values the surrogate drew before the declaration moved here (seed 20261110): any change
        # to the generator, its tag or the order of the draws changes every recorded randomized run.
        first = draw(FIT, 20261110, 0, 0)
        self.assertPinned(
            (first.friction_scale, first.kd_scale), (0.4791168112419003, 0.16401346545104512)
        )
        self.assertEqual(first.action_delay_controls, 2)
        self.assertPinned(
            first.joint_friction_nm,
            (0.03961083363268166, 0.22319434776788513, 0.02671931937916638),
        )
        self.assertPinned(
            first.armature_kg_m2,
            (8.609679858451435e-05, 0.0004946283809692504, 0.0001956946288523545),
        )
        self.assertEqual(
            (first.mass_scale, first.motor_scale, first.sag_per_minute), (1.0, 1.0, 0.0)
        )
        later = draw(FIT, 20261110, 3, 2)
        self.assertPinned((later.kd_scale,), (0.34617464801761827,))
        self.assertEqual(later.action_delay_controls, 1)

    def test_draws_depend_on_seed_row_and_episode_alone(self):
        self.assertEqual(draw(FIT, 7, 2, 1), draw(FIT, 7, 2, 1))
        others = {draw(FIT, 8, 2, 1), draw(FIT, 7, 3, 1), draw(FIT, 7, 2, 2)}
        self.assertNotIn(draw(FIT, 7, 2, 1), others)

    def test_draws_stay_in_their_ranges(self):
        for row in range(64):
            d = draw(FIT, 20261110, row, 0)
            self.assertTrue(0.45 <= d.friction_scale <= 0.6)
            self.assertTrue(0.13 <= d.kd_scale <= 0.37)
            self.assertIn(d.action_delay_controls, (1, 2))
            for field in ("joint_friction_nm", "armature_kg_m2"):
                for value, (low, high) in zip(getattr(d, field), FIT.joint_ranges(field)):
                    self.assertTrue(low <= value <= high)

    def test_a_zero_delay_range_draws_no_delay(self):
        canonical = draw(DynamicsRandomization(), 1, 0, 0)
        self.assertEqual(
            canonical,
            RowDraw(1.0, 1.0, 1.0, 1.0, 0.0, 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        )

    def test_record_keys(self):
        self.assertEqual(tuple(draw(FIT, 1, 0, 0).record()), record_keys())

    def test_overrides(self):
        self.assertEqual(
            randomization_overrides(["kd_scale=(0.13, 0.37)", "action_delay_controls=(1, 2)"]),
            DynamicsRandomization(kd_scale=(0.13, 0.37), action_delay_controls=(1, 2)),
        )


if __name__ == "__main__":
    unittest.main()
