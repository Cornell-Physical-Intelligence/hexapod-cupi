import contextlib
import hashlib
import io
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from locomotion.surrogate import env as surrogate_env
from locomotion.surrogate import evaluate
from locomotion.surrogate.front import front_action, turn_observation

PARTNER = [15, 16, 17, 12, 13, 14, 9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2]
AXIS_SIGN = torch.tensor([-1, -1, 1])


def expected_actor(rows):
    history = rows[..., :210].reshape(-1, 5, 42)
    turned_history = torch.cat(
        (
            history[..., :3] * AXIS_SIGN,
            history[..., 3:6] * AXIS_SIGN,
            history[..., 6:24][..., PARTNER],
            history[..., 24:42][..., PARTNER],
        ),
        dim=-1,
    )
    return torch.cat(
        (turned_history.reshape(-1, 210), rows[..., 210:213], rows[..., 213:231][..., PARTNER]),
        dim=-1,
    )


class FrontPolicyTests(unittest.TestCase):
    def test_generated_history_commands_and_actions_use_the_policy_frame(self):
        generator = torch.Generator().manual_seed(7)
        for count in (1, 3, 8):
            rows = torch.randn(count, 231, generator=generator)
            rows[:, 212].abs_()
            action = torch.randn(count, 18, generator=generator)
            policy = Mock(return_value=action)
            applied = front_action(policy, rows)
            (supplied,) = policy.call_args.args
            torch.testing.assert_close(supplied, expected_actor(rows))
            torch.testing.assert_close(applied, action[:, PARTNER])
            torch.testing.assert_close(turn_observation(supplied), rows)

    def test_critic_velocity_rotates_with_the_history(self):
        generator = torch.Generator().manual_seed(11)
        rows = torch.randn(6, 234, generator=generator)
        expected = torch.cat((expected_actor(rows), rows[:, -3:] * AXIS_SIGN), dim=-1)
        torch.testing.assert_close(turn_observation(rows), expected)

    def test_malformed_layouts_and_actions_raise_value_error(self):
        for width in (230, 232, 235):
            with self.assertRaises(ValueError):
                turn_observation(torch.zeros(1, width))
        for shape in ((18,), (1, 18), (2, 17), (2, 19)):
            with self.assertRaises(ValueError):
                front_action(lambda _: torch.zeros(shape), torch.zeros(2, 231))


class FrontEvaluationTests(unittest.TestCase):
    def test_source_identity_hashes_each_contract_file(self):
        generator = np.random.default_rng(43)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contracts = root / "src/contracts"
            contracts.mkdir(parents=True)
            (root / "src/locomotion").mkdir()
            (root / "src/locomotion/decoy.py").write_bytes(generator.bytes(47))
            (contracts / "ignored.txt").write_bytes(generator.bytes(19))
            with patch.object(surrogate_env, "ROOT", root):
                for _ in range(3):
                    expected = {}
                    for name in ("__init__.py", "frames.py", "pose.py"):
                        contents = generator.bytes(int(generator.integers(1, 256)))
                        (contracts / name).write_bytes(contents)
                        expected[name] = hashlib.sha256(contents).hexdigest()
                    self.assertEqual(evaluate.source_identity()["contract_files"], expected)

    def test_evaluation_maps_the_actor_and_records_the_body_order_and_frame(self):
        generator = torch.Generator().manual_seed(21)
        command = 0.08 * torch.randn(1, 18, generator=generator)
        leg_points = runpy.run_path(str(surrogate_env.ROOT / "viewer/run_view.py"))["leg_points"]
        joints = {
            joint["name"]: joint
            for joint in json.loads(surrogate_env.DEFAULT_MODEL.read_text())["joints"]
        }
        with tempfile.TemporaryDirectory() as directory, evaluate.process_threads(1):
            root = Path(directory)
            checkpoint = root / "generated.pt"
            torch.save({}, checkpoint)
            config = root / "config.json"
            config.write_text(json.dumps({"obs_groups": {"actor": ["policy"]}}))

            def run(name, *flags):
                actor = Mock(return_value=command, spec=[])
                args = evaluate.build_parser().parse_args(
                    [
                        "--checkpoint",
                        str(checkpoint),
                        "--ppo-config",
                        str(config),
                        "--output",
                        str(root / name),
                        "--cases",
                        "stand",
                        "--video",
                        "none",
                        *flags,
                    ]
                )
                with (
                    patch.object(evaluate.algorithms, "load_actor", return_value=(actor, None)),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(evaluate.evaluate_checkpoint(args), 0)
                report = json.loads((args.output / "surrogate_summary.json").read_text())
                self.assertIsNone(report["acquisition_failure"])
                return actor, args.output, report

            for name, flags in (
                ("legacy", ("--no-contact-consensus",)),
                ("front", ("--frame", "front")),
            ):
                actor, output, report = run(name, *flags)
                front = name == "front"
                evaluations = [output / "evaluation"]
                if front:
                    self.assertEqual(report["policy_path"]["frame"]["name"], "front")
                    self.assertTrue(report["contact_consensus_variants"])
                    for variant in report["contact_consensus_variants"]:
                        evaluations.append(output / "contact_consensus" / variant / "evaluation")
                else:
                    self.assertNotIn("frame", report["policy_path"])
                actor_offset = 0
                for evaluation in evaluations:
                    frame = evaluation.parent / "frame.json"
                    if front:
                        self.assertEqual(
                            json.loads(frame.read_text()), report["policy_path"]["frame"]
                        )
                    else:
                        self.assertFalse(frame.exists())
                    with np.load(evaluation / "batch_000/control_trace.npz") as trace:
                        obs = torch.from_numpy(trace["policy_observation"][0])
                        recorded_action = torch.from_numpy(trace["policy_action"][0])
                        supplied = actor.call_args_list[actor_offset].args[0]["policy"]
                        torch.testing.assert_close(supplied, expected_actor(obs) if front else obs)
                        torch.testing.assert_close(
                            recorded_action, command[:, PARTNER] if front else command
                        )
                        points = leg_points(
                            trace["root_pose_xyzw"][:, 0].astype(float),
                            trace["joint_position_rad"][:, 0].astype(float),
                            trace["toe_xyz_world_m"][:, 0].astype(float),
                            joints,
                        )
                        tibia_lengths = np.linalg.norm(points[:, :, 3] - points[:, :, 2], axis=-1)
                        np.testing.assert_allclose(tibia_lengths, 0.1225, atol=2e-6, rtol=0)
                        actor_offset += len(trace["policy_action"])

    def test_front_evaluation_refuses_a_wrapper_owned_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "generated.pt"
            torch.save({}, checkpoint)
            config = root / "config.json"
            config.write_text(json.dumps({"obs_groups": {"actor": ["policy"]}}))
            args = evaluate.build_parser().parse_args(
                [
                    "--checkpoint",
                    str(checkpoint),
                    "--ppo-config",
                    str(config),
                    "--output",
                    str(root / "front"),
                    "--cases",
                    "stand",
                    "--video",
                    "none",
                    "--frame",
                    "front",
                ]
            )
            wrapper = Mock(policy_for_evaluation=lambda actor, obs: obs)
            with (
                evaluate.process_threads(1),
                patch.object(evaluate, "build_wrapper", return_value=wrapper),
                self.assertRaisesRegex(ValueError, "standard policy path"),
            ):
                evaluate.evaluate_checkpoint(args)

    def test_front_evaluation_refuses_a_destination_input_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "generated.pt"
            torch.save({}, checkpoint)
            config = root / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "obs_groups": {"actor": ["policy"]},
                        "environment_wrapper": {"destination_input": "ghost"},
                    }
                )
            )
            flags = ["--checkpoint", str(checkpoint), "--ppo-config", str(config)]
            flags += ["--output", str(root / "front"), "--cases", "stand", "--video", "none"]
            args = evaluate.build_parser().parse_args([*flags, "--frame", "front"])
            with self.assertRaisesRegex(ValueError, "destination inputs"):
                evaluate.evaluate_checkpoint(args)
            self.assertFalse(args.output.exists())
