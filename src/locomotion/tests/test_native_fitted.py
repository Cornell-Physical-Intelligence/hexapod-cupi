"""Check the native fitted-dynamics port (omniwalk/fitted_dynamics.py), the declared body, the delay
predictor loader, DAgger distillation and their pack and trainer options, on CPU doubles of the
simulator's views; no Isaac Lab runs here."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from locomotion.omniwalk import fitted_dynamics
from locomotion.robots.body_mass import body_declaration
from locomotion.robots.dynamics import DynamicsRandomization, draw
from locomotion.robots.hexapod import BODY_NAMES, JOINT_NAMES, motor_damping

ROOT = Path(__file__).resolve().parents[3]
MODEL = json.loads(
    (ROOT / "robot/hexapod_mkii_updated_v1/model_rs05_mass_corrected.json").read_text()
)
BUNDLE = ROOT / "records/distilled_bm0_u1000_20261112"
FIT = [
    "action_delay_controls=(1, 2)",
    "kd_scale=(0.13, 0.37)",
    "friction_scale=(0.45, 0.6)",
    "joint_friction_nm=((0.0335, 0.0622), (0.1387, 0.2576), (0.018, 0.0335))",
    "armature_kg_m2=((0.0, 0.0001), (0.0, 0.00058), (0.0, 0.00049))",
]


class FakeEnv:
    """The IsaacEnv surface NativeRandomizer reads and writes, held in CPU tensors."""

    def __init__(self, count=3, seed=20261110):
        self.num_envs, self.device = count, "cpu"
        self.config = SimpleNamespace(seed=seed)
        # PhysX's own joint order differs from the canonical one; the randomizer maps by name.
        self.native_joint_names = list(reversed(JOINT_NAMES))
        self.native_body_names = list(BODY_NAMES)
        damping = torch.tensor(motor_damping(self.native_joint_names), dtype=torch.float32)
        self.motor = SimpleNamespace(damping=damping.expand(count, -1).clone())
        links = {x["name"]: x for x in MODEL["links"]}
        body = links["body"]
        coms = torch.zeros(count, 19, 7)
        coms[..., 6] = 1.0
        coms[:, 0, :3] = torch.tensor(body["com"])
        inertias = torch.zeros(count, 19, 9)
        inertias[:, 0] = torch.tensor(body["inertia"]).reshape(9)
        material = torch.tensor([1.0, 1.0, 0.0]).expand(count, 153, 3).clone()
        self.store = {
            "get_material_properties": material,
            "get_dof_armatures": torch.zeros(count, 18),
            "get_dof_friction_properties": torch.zeros(count, 18, 3),
            "get_masses": torch.tensor([links[n]["mass"] for n in BODY_NAMES])
            .expand(count, -1)
            .clone(),
            "get_coms": coms,
            "get_inertias": inertias,
        }
        store = self.store

        class Robot:
            def write_joint_armature_to_sim_index(self, *, armature, env_ids):
                store["get_dof_armatures"][env_ids.long()] = armature

            def write_joint_friction_coefficient_to_sim_index(
                self,
                *,
                joint_friction_coeff,
                joint_dynamic_friction_coeff,
                joint_viscous_friction_coeff,
                env_ids,
            ):
                store["get_dof_friction_properties"][env_ids.long()] = torch.stack(
                    (
                        joint_friction_coeff,
                        joint_dynamic_friction_coeff,
                        joint_viscous_friction_coeff,
                    ),
                    -1,
                )

        self.robot = Robot()

    def get(self, getter):
        return self.store[getter].clone()

    def write_materials(self, materials, rows):
        self.store["get_material_properties"][rows] = materials[rows]

    def write_body(self, masses, coms, inertias, rows):
        for key, value in (("get_masses", masses), ("get_coms", coms), ("get_inertias", inertias)):
            self.store[key][rows] = value[rows].to(torch.float32)


class NativeRandomizationTests(unittest.TestCase):
    def test_only_the_five_fitted_fields_are_native(self):
        spec = fitted_dynamics.native_randomization(FIT)
        self.assertEqual(spec.kd_scale, (0.13, 0.37))
        self.assertIsNone(fitted_dynamics.native_randomization([]))
        for bad in (
            ["mass_scale=(0.9, 1.1)"],
            ["kd_scale=(0.13, 0.37)", "kd_scale=(0.2, 0.3)"],
            ["kd_scale=(0.05, 0.37)"],
            ["kd_scale=open"],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fitted_dynamics.native_randomization(bad)
        with self.assertRaises(ValueError):
            fitted_dynamics.require_native(DynamicsRandomization(sag_per_minute=(0.0, 0.1)))
        declared = fitted_dynamics.declaration(spec)
        self.assertEqual(declared["action_delay_controls"], [1, 2])
        self.assertEqual(declared["friction_levels"], fitted_dynamics.FRICTION_LEVELS)

    def test_friction_levels_snap_inside_the_range(self):
        spec = fitted_dynamics.native_randomization(["friction_scale=(0.45, 0.6)"])
        levels = {fitted_dynamics.friction_level(spec, v) for v in np.linspace(0.45, 0.6, 1000)}
        self.assertLessEqual(len(levels), fitted_dynamics.FRICTION_LEVELS)
        self.assertTrue(all(0.45 - 1e-12 <= v <= 0.6 + 1e-12 for v in levels))

    def test_a_reset_writes_the_shared_draw_to_every_view(self):
        env = FakeEnv()
        spec = fitted_dynamics.native_randomization(FIT)
        randomizer = fitted_dynamics.NativeRandomizer(env, spec)
        randomizer.reset(torch.arange(3))
        self.assertIsNotNone(randomizer.first_readback)
        kinds = [("coxa", "femur", "tibia").index(n.split("_")[1]) for n in env.native_joint_names]
        for row in range(3):
            d = draw(spec, 20261110, row, 0)
            self.assertEqual(randomizer.draws["kd_scale"][row], d.kd_scale)
            self.assertEqual(
                randomizer.draws["action_delay_controls"][row], d.action_delay_controls
            )
            self.assertTrue(
                torch.allclose(
                    env.motor.damping[row],
                    torch.tensor(motor_damping(env.native_joint_names)) * d.kd_scale,
                )
            )
            armature = env.store["get_dof_armatures"][row]
            friction = env.store["get_dof_friction_properties"][row]
            for j, kind in enumerate(kinds):
                self.assertAlmostEqual(float(armature[j]), d.armature_kg_m2[kind], places=9)
                self.assertAlmostEqual(float(friction[j, 0]), d.joint_friction_nm[kind], places=6)
                self.assertAlmostEqual(float(friction[j, 1]), d.joint_friction_nm[kind], places=6)
                self.assertEqual(float(friction[j, 2]), 0.0)
            level = fitted_dynamics.friction_level(spec, d.friction_scale)
            self.assertTrue(
                torch.allclose(env.store["get_material_properties"][row, :, 0], torch.tensor(level))
            )
        # A second reset of one row draws that row's next episode and leaves the others.
        before = env.motor.damping.clone()
        randomizer.reset(torch.tensor([1]))
        self.assertEqual(randomizer.draws["kd_scale"][1], draw(spec, 20261110, 1, 1).kd_scale)
        self.assertTrue(torch.equal(env.motor.damping[[0, 2]], before[[0, 2]]))

    def test_delay_queue_matches_the_surrogate_semantics(self):
        env = FakeEnv(count=2)
        spec = fitted_dynamics.native_randomization(["action_delay_controls=(1, 2)"])
        randomizer = fitted_dynamics.NativeRandomizer(env, spec)
        randomizer.reset(torch.arange(2))
        delays = [int(d) for d in randomizer.draws["action_delay_controls"]]
        actions = [torch.full((2, 18), float(t)) for t in range(6)]
        seen = [randomizer.delayed(a)[:, 0].tolist() for a in actions]
        for row, delay in enumerate(delays):
            # A row younger than its delay reads the newest action, so an episode starts undelayed.
            want = [float(t - min(delay, t)) for t in range(6)]
            self.assertEqual([step[row] for step in seen], want)

    def test_restore_writes_and_reads_back_the_canonical_scene(self):
        env = FakeEnv()
        randomizer = fitted_dynamics.NativeRandomizer(
            env, fitted_dynamics.native_randomization(FIT)
        )
        randomizer.reset(torch.arange(3))
        record = randomizer.restore()
        self.assertTrue(record["restored_before_final_recipe_check"])
        self.assertTrue(torch.equal(env.store["get_dof_armatures"], torch.zeros(3, 18)))
        self.assertTrue(
            torch.equal(
                env.store["get_material_properties"],
                torch.tensor([1.0, 1.0, 0.0]).expand(3, 153, 3),
            )
        )
        with self.assertRaises(RuntimeError):
            randomizer.reset(torch.arange(3))

    def test_a_write_the_simulator_did_not_take_stops_the_run(self):
        env = FakeEnv()
        env.robot.write_joint_armature_to_sim_index = lambda **kwargs: None
        randomizer = fitted_dynamics.NativeRandomizer(
            env, fitted_dynamics.native_randomization(FIT)
        )
        with self.assertRaises(ValueError):
            randomizer.reset(torch.arange(3))


class NativeBodyTests(unittest.TestCase):
    def test_body_matches_the_surrogate_body_wrapper(self):
        body = body_declaration("nylon_0.75", MODEL)
        # The values records/distilled_bm0_u1000_20261112/scripts/body_mass.py wrote for bm0's judges.
        self.assertAlmostEqual(body["mass_kg"], 1.7222281600361884, places=12)
        self.assertAlmostEqual(body["robot_mass_kg"], 7.279546447095144, places=9)
        np.testing.assert_allclose(
            body["com_m"], [-4.2900466388243915e-05, 8.914414381412252e-05, 0.026208938844698857]
        )
        with self.assertRaises(ValueError):
            body_declaration("steel", MODEL)

    def test_the_first_reset_writes_the_body_and_restore_puts_back_the_canonical_one(self):
        env = FakeEnv()
        body = body_declaration("nylon_0.75", MODEL)
        randomizer = fitted_dynamics.NativeRandomizer(env, DynamicsRandomization(), body)
        randomizer.reset(torch.arange(3))
        self.assertTrue(
            torch.allclose(env.store["get_masses"][:, 0], torch.tensor(body["mass_kg"]))
        )
        self.assertAlmostEqual(
            float(env.store["get_masses"][0].sum()), body["robot_mass_kg"], places=5
        )
        randomizer.reset(torch.tensor([0]))  # later resets leave the body alone
        record = randomizer.restore()
        self.assertEqual(record["body"]["name"], "nylon_0.75")
        self.assertTrue(
            torch.allclose(env.store["get_masses"][:, 0], torch.tensor(body["old_mass_kg"]))
        )

    def test_a_canonical_body_other_than_the_model_is_refused(self):
        env = FakeEnv()
        swapped = env.store["get_inertias"][:, 0].reshape(-1, 3, 3).clone()
        swapped[:, [0, 1]] = swapped[:, [1, 0]]
        swapped[:, :, [0, 1]] = swapped[:, :, [1, 0]]
        env.store["get_inertias"][:, 0] = swapped.reshape(-1, 9)
        randomizer = fitted_dynamics.NativeRandomizer(
            env, DynamicsRandomization(), body_declaration("nylon_0.75", MODEL)
        )
        with self.assertRaises(ValueError) as caught:
            randomizer.reset(torch.arange(3))
        # The error names the values under every convention it tried.
        for name in ("body", "pose xyzw", "pose wxyz"):
            self.assertIn(name, str(caught.exception))

    def test_sparks_readback_body_axes_tensor_with_a_principal_axes_pose(self):
        # What Isaac Sim on Spark reported for the canonical body (bm0n_smoke_20261201): the
        # inertia in body axes and the pose orientation (x, y, z, w) on the tensor's principal axes.
        env = FakeEnv()
        env.store["get_coms"][:, 0, 3:] = torch.tensor(
            [0.7071138620376587, 0.7070996761322021, 1.643598807277158e-05, 4.408900349517353e-05]
        )
        before = {k: env.store[k].clone() for k in ("get_masses", "get_coms", "get_inertias")}
        body = body_declaration("nylon_0.75", MODEL)
        randomizer = fitted_dynamics.NativeRandomizer(env, DynamicsRandomization(), body)
        randomizer.reset(torch.arange(3))
        readback = randomizer.body_readback
        self.assertEqual((readback["convention"], readback["quaternion_order"]), ("body", "xyzw"))
        written = env.store["get_inertias"][0, 0].double().numpy().reshape(3, 3)
        np.testing.assert_allclose(written, np.asarray(body["inertia"]), atol=1e-8)
        frame = fitted_dynamics.rotation(env.store["get_coms"][0, 0, 3:].double().numpy(), "xyzw")
        local = frame.T @ np.asarray(body["inertia"]) @ frame
        self.assertLess(np.abs(local - np.diag(np.diag(local))).max(), 1e-7)
        randomizer.restore()
        for key, value in before.items():
            self.assertTrue(torch.equal(env.store[key], value), key)

    def test_a_principal_axes_canonical_body_in_wxyz_order_is_read_and_written_alike(self):
        # PhysX may keep the centre of mass as a rotated pose with a diagonal inertia; the body
        # axes tensor R diag R^T is then the model's, and the declared body is written the same way.
        env = FakeEnv()
        link = next(x for x in MODEL["links"] if x["name"] == "body")
        values, vectors = np.linalg.eigh(np.asarray(link["inertia"]))
        if np.linalg.det(vectors) < 0:
            vectors[:, 0] = -vectors[:, 0]
        quat = fitted_dynamics.quaternion(vectors, "wxyz")
        env.store["get_coms"][:, 0, 3:] = torch.tensor(quat)
        env.store["get_inertias"][:, 0] = torch.tensor(np.diag(values).reshape(9))
        before = {k: env.store[k].clone() for k in ("get_masses", "get_coms", "get_inertias")}
        body = body_declaration("nylon_0.75", MODEL)
        randomizer = fitted_dynamics.NativeRandomizer(env, DynamicsRandomization(), body)
        randomizer.reset(torch.arange(3))
        readback = randomizer.body_readback
        self.assertEqual(
            (readback["convention"], readback["quaternion_order"], readback["principal_axes"]),
            ("pose", "wxyz", True),
        )
        inertia = env.store["get_inertias"][0, 0].double().numpy().reshape(3, 3)
        self.assertLess(np.abs(inertia - np.diag(np.diag(inertia))).max(), 1e-12)
        randomizer.restore()
        for key, value in before.items():
            self.assertTrue(torch.equal(env.store[key], value), key)

    def test_quaternion_round_trip(self):
        rng = np.random.default_rng(1)
        for order in ("xyzw", "wxyz"):
            for _ in range(20):
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                q = q * np.sign(np.linalg.det(q))
                back = fitted_dynamics.rotation(fitted_dynamics.quaternion(q, order), order)
                np.testing.assert_allclose(back, q, atol=1e-12)


class EvaluationRecipeTests(unittest.TestCase):
    def test_between_cases_a_fitted_run_reads_back_its_draws_not_the_canonical_recipe(self):
        from unittest import mock

        from locomotion.evaluation import runner

        env = FakeEnv()
        env.native_errors, env.native_readback = [], {}
        with mock.patch.object(runner, "verify_native_recipe") as canonical:
            runner.recipe_check(env, "after_evaluation")  # no randomizer: the canonical check
            self.assertEqual(canonical.call_count, 1)
            env.randomizer = fitted_dynamics.NativeRandomizer(
                env, fitted_dynamics.native_randomization(FIT)
            )
            env.randomizer.reset(torch.arange(3))
            errors = runner.recipe_check(env, "after_evaluation")
            self.assertEqual(canonical.call_count, 1)
            self.assertIn("friction_scale", errors)
            self.assertEqual(len(env.native_readback["fitted_readbacks"]["after_evaluation"]), 1)
            env.store["get_dof_armatures"].zero_()  # a draw the simulator lost
            with self.assertRaises(ValueError):
                runner.recipe_check(env, "after_evaluation")
            env.randomizer.restored = True  # after restore: the canonical recipe again
            runner.recipe_check(env, "after_evaluation")
            self.assertEqual(canonical.call_count, 2)


class PredictorAndDistillationTests(unittest.TestCase):
    def test_the_native_loader_reads_the_bundled_predictor_as_the_script_does(self):
        from locomotion.rl.delay_predictor import build

        spec = importlib.util.spec_from_file_location(
            "bundle_predictor", BUNDLE / "scripts/delay_predictor.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        saved = torch.load(BUNDLE / "lineage/predictor_B/predictor.pt", weights_only=False)
        x = torch.randn(7, 278, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            for controls in (1, 2):
                self.assertTrue(
                    torch.equal(build(saved)(x, controls), module.build(saved)(x, controls))
                )

    def test_dagger_moves_the_student_toward_the_teacher_with_the_predictor_in_front(self):
        from tensordict import TensorDict
        from torch import nn

        from locomotion.rl.distill import Distillation

        class Actor(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Sequential(nn.Linear(4, 8), nn.ELU(), nn.Linear(8, 2))
                self.output_std = torch.full((2,), 0.05)

            def forward(self, obs):
                return self.mlp(obs["policy"])

        class Critic(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Linear(4, 1)

            def forward(self, obs):
                return self.net(obs["policy"])

        class Shift(nn.Module):
            """A stand-in predictor: shifts the inputs by one per control."""

            def __init__(self):
                super().__init__()
                self.offset = nn.Parameter(torch.ones(4))

            def forward(self, x, controls=1):
                return x + controls * self.offset

        torch.manual_seed(0)
        steps, robots = 6, 10
        storage = SimpleNamespace(
            observations=TensorDict(
                {"policy": torch.randn(steps, robots, 4)}, batch_size=[steps, robots]
            ),
            returns=torch.randn(steps, robots, 1),
            clear=lambda: None,
        )
        algorithm = SimpleNamespace(
            actor=Actor(),
            critic=Critic(),
            storage=storage,
            transition=SimpleNamespace(actions=None),
        )
        algorithm.act = lambda obs: torch.zeros(obs.batch_size[0], 2)
        before = [p.clone() for p in algorithm.actor.parameters()]
        distill = Distillation(algorithm, Shift(), 2, 20261110, beta_updates=2, epochs=20)
        obs = storage.observations[0]
        acted = algorithm.act(obs)
        self.assertEqual(acted.shape, (robots, 2))
        self.assertEqual(distill.update_count, 0)
        for _ in range(3):
            algorithm.update()
        log = distill.record()["updates"]
        self.assertLess(log[-1]["mse_after"], log[0]["mse_before"])
        self.assertEqual([row["beta"] for row in log], [0.5, 0.25, 0.0])
        self.assertTrue(
            any(not torch.equal(a, b) for a, b in zip(before, algorithm.actor.parameters()))
        )
        with torch.no_grad():
            # The layers one by one, past the hook on the Sequential: the teacher reads the
            # predictor's inputs two controls on.
            want = obs["policy"] + 2.0
            for layer in distill.teacher.mlp:
                want = layer(want)
            self.assertTrue(torch.allclose(distill.teacher(obs), want))


class OptionTests(unittest.TestCase):
    def test_pack_options_for_the_native_chain(self):
        from locomotion.spark.prepare import prepare

        remote = Path("/srv/cupi/hexapod/runs/julian/native_chain_test")
        start = "/srv/cupi/hexapod/runs/julian/native_chain_in/checkpoint_update002000.pt"
        predictor = "/srv/cupi/hexapod/runs/julian/native_chain_in/predictor.pt"
        common = dict(
            mode="train",
            experiment="destination_v70",
            initialize_from=start,
            initialize_from_sha="c" * 64,
            initialize_from_declaration_sha="d" * 64,
            observation_normalization="none",
            steps_per_env=36,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binding = prepare(
                root / "bm0",
                remote,
                **common,
                predictor=predictor,
                predictor_sha="e" * 64,
                predict_controls=2,
                distill=True,
                body="nylon_0.75",
                randomize=FIT,
            )
            args = binding["command_args"]
            self.assertIn("--distill", args)
            self.assertEqual(args[args.index("--body") + 1], "nylon_0.75")
            self.assertEqual(args.count("--randomize"), 5)
            pack = json.loads((root / "bm0/PACK.json").read_text())
            self.assertEqual((pack["distill"], pack["body"]), (True, "nylon_0.75"))
            evaluation = prepare(
                root / "judge",
                remote,
                mode="evaluate",
                experiment="destination_v70",
                checkpoint=start,
                checkpoint_sha="a" * 64,
                checkpoint_declaration_sha="b" * 64,
                steps_per_env=36,
                body="nylon_0.75",
                randomize=FIT,
            )
            self.assertEqual(evaluation["command_args"].count("--randomize"), 5)
            for index, bad in enumerate(
                (
                    dict(common, distill=True),
                    dict(common, body="steel"),
                    dict(mode="diagnostic", randomize=FIT),
                    # Step 7 and the fitted dynamics both write the motor, materials and masses.
                    dict(common, randomization="table2_v1", randomize=FIT),
                    dict(common, randomization="table2_v1", body="nylon_0.75"),
                    dict(
                        common,
                        distill=True,
                        anchor_weight=0.006,
                        predictor=predictor,
                        predictor_sha="e" * 64,
                        predict_controls=2,
                    ),
                )
            ):
                with self.subTest(bad=index), self.assertRaises(ValueError):
                    prepare(root / f"bad{index}", remote, **bad)

    def test_trainer_refuses_distillation_without_a_predictor_or_with_an_anchor(self):
        from locomotion.scripts.train import parse_args

        required = [
            *("--asset", "a", "--model", "m", "--geometry", "g", "--geometry-extrema", "e"),
            *("--stance", "s", "--output", "o", "--source-freeze-sha256", "f" * 64),
            *("--num-envs", "128", "--preflight-only"),
            *("--initialize-from", "c.pt", "--initialize-from-sha256", "c" * 64),
            *("--initialize-from-declaration-sha256", "d" * 64),
            *("--observation-normalization", "none"),
        ]
        predictor = [
            "--predictor",
            "p.pt",
            "--predictor-sha256",
            "e" * 64,
            "--predict-controls",
            "2",
        ]
        args = parse_args([*required, *predictor, "--distill", "--body", "nylon_0.75"])
        self.assertTrue(args.distill)
        self.assertEqual(args.body, "nylon_0.75")
        for bad in (
            [*required, "--distill"],
            [*required, *predictor, "--distill", "--anchor-weight", "0.006"],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_args(bad)


if __name__ == "__main__":
    unittest.main()
