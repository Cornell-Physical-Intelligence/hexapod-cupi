"""Evaluate a PPO or AMP checkpoint on the admitted canonical simulator."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from locomotion.evaluation.camera import NativePolicyCamera
from locomotion.evaluation.checkpoint import (
    require_compatibility_configuration,
    require_embedded_declaration,
    require_learner_configuration,
)
from locomotion.scripts.cli import (
    add_app_arguments,
    add_common_arguments,
    add_learner_arguments,
    learner_config,
    print_progress,
    resolve_options,
    run,
)


def parse_args(argv=None):
    """Parse the command line and resolve the recipe and the evaluation gait-clock default."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    from locomotion.evaluation.requirements import REQUIREMENTS

    parser.add_argument("--requirements", type=Path, default=REQUIREMENTS)
    parser.add_argument("--requirements-set", default="stage2_flat")
    add_common_arguments(parser)
    add_learner_arguments(parser)
    add_app_arguments(parser, argv)
    return resolve_options(parser.parse_args(argv), "evaluate")


def actor_input(env, args, observation, tracker=None, gait=None):
    """Scale the actor observation and append the gait clock and the destination inputs, as the training
    wrapper does. ``tracker`` follows the destination once per control; None appends the neutral inputs.
    ``gait`` (mdp/gait.GaitPhase) follows each probe's commands for a speed-scaled clock, as the
    training task does; None keeps the fixed-period clock."""
    import torch

    from locomotion.omniwalk.mdp.destination import NEUTRAL_FEATURES
    from locomotion.rl.wrapper import clock_features, scale_observation

    scaled = scale_observation(observation, args.observation_scaling)
    if args.gait_clock:
        cycles = None
        if gait is not None:
            cycles = gait.follow(observation[:, 210:213], env.episode_steps)
        clock = clock_features(
            env.episode_steps, args.gait_clock, observation[:, 210:213], cycles
        ).to(scaled)
        scaled = torch.cat((scaled, clock), -1)
    if args.experiment is not None:
        extra = (
            torch.tensor(NEUTRAL_FEATURES).expand(len(scaled), -1)
            if tracker is None
            else tracker.inputs(env.current["root"], observation[:, 210:213], env.episode_steps)
        )
        scaled = torch.cat((scaled, extra.to(scaled)), -1)
    return scaled


def evaluation_policy(env, args, config, identity, checkpoint_record, compatibility):
    """Check the checkpoint configuration, load its actor and return the policy that the evaluator calls."""
    import torch
    from tensordict import TensorDict

    from locomotion.rl.ppo import load_actor

    check = (
        require_compatibility_configuration
        if compatibility is not None
        else require_learner_configuration
    )
    check(checkpoint_record, identity, config)
    wrapper = config.get("environment_wrapper", {})
    observation = env.observations(env.current)["obs"]
    # Size the actor from inputs of the checkpoint's full width: a throwaway tracker and gait clock
    # build them, so the ones that run the cases start fresh. The neutral ghost values alone are
    # only as wide as the five-value ghost input.
    scaled = actor_input(
        env,
        args,
        observation,
        destination_tracker(env, args, wrapper),
        gait_phase(env, args, wrapper),
    )
    if args.networks == "paper":
        from locomotion.amp.networks import actor_observation

        observations = actor_observation(observation)
    else:
        observations = TensorDict({"policy": scaled}, batch_size=[env.num_envs])
    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    require_embedded_declaration(payload.get("infos"), checkpoint_record)
    actor, _ = load_actor(payload, config, observations, args.device)
    if args.networks == "paper":

        def evaluate(observation):
            return actor(actor_observation(observation))
    else:
        tracker = destination_tracker(env, args, wrapper)
        gait = gait_phase(env, args, wrapper)

        def evaluate(observation):
            return actor(
                TensorDict(
                    {"policy": actor_input(env, args, observation, tracker, gait)},
                    batch_size=[env.num_envs],
                )
            )

    return smoothed_policy(evaluate, env, args.action_smoothing)


def gait_phase(env, args, wrapper):
    """A speed-scaled gait clock (mdp/gait.GaitPhase) for the checkpoint's scaling; None without one."""
    if wrapper.get("gait_clock_scaling") is None:
        return None
    from locomotion.omniwalk.mdp.gait import GaitPhase

    return GaitPhase(env.num_envs, wrapper["gait_clock_scaling"], args.device)


def destination_tracker(env, args, wrapper):
    """The evaluation-side destination inputs of the checkpoint's ``destination_input``, as
    locomotion.surrogate.evaluate builds them; None without an experiment."""
    if args.experiment is None:
        return None
    name = wrapper.get("destination_input", "ghost")
    if name in ("ghost", "ghost_v10", "ghost_v11", "terrain_v2_critic"):
        from locomotion.omniwalk.mdp.destination import (
            DestinationTracker,
            GhostV10Tracker,
            GhostV11Tracker,
        )

        # terrain_v2_critic: the critic alone read the terrain; the actor is ghost_v11-shaped.
        tracker = {
            "ghost": DestinationTracker,
            "ghost_v10": GhostV10Tracker,
            "ghost_v11": GhostV11Tracker,
            "terrain_v2_critic": GhostV11Tracker,
        }[name]
        return tracker(env.num_envs, args.device)
    from locomotion.omniwalk.destination_task import EXPERIMENTS
    from locomotion.omniwalk.mdp.footfall import (
        TerrainV1Tracker,
        TerrainV2GhostCriticTracker,
        TerrainV2Tracker,
    )
    from locomotion.omniwalk.mdp.odometry import OdomTerrainTracker

    tracker = {
        "terrain_v1": TerrainV1Tracker,
        "terrain_v2": TerrainV2Tracker,
        "terrain_v2_ghost_critic": TerrainV2GhostCriticTracker,
        "terrain_v2_odom": OdomTerrainTracker,
    }[name]
    # The mirrored tripod schedule changes the footfall predictions on clockwise turns; the
    # experiment's reward declares it, as the surrogate evaluator reads it from the task.
    reward = EXPERIMENTS[args.experiment]["reward"]
    return tracker(
        env.num_envs,
        args.device,
        env=env,
        scaling=wrapper.get("gait_clock_scaling"),
        mirror=bool(getattr(reward, "schedule_mirror_turns", None)),
    )


def smoothed_policy(evaluate, env, action_smoothing):
    """Wrap the actor call with the training wrapper's two-control mean, restarted with each episode."""
    import torch

    from locomotion.rl.wrapper import smoothed_action

    previous = None

    def policy(observation):
        nonlocal previous
        with torch.inference_mode():
            action = evaluate(observation)
            if action_smoothing == "mean2":
                last = torch.zeros_like(action) if previous is None else previous
                previous = action.clone()
                action = smoothed_action(action, last, env.episode_steps)
            return action

    return policy


def run_evaluation(env, args, policy, state, started):
    """Record and judge every requirement case, then require a complete set of load summaries."""
    from locomotion.amp.features import extract_features
    from locomotion.evaluation import requirements
    from locomotion.evaluation.runner import run_cases

    env.render = NativePolicyCamera(env)
    remaining = max(0.001, args.max_wall_seconds - (time.monotonic() - started))
    rules, _ = requirements.load_requirements(args.requirements, args.requirements_set)
    first = requirements.cases(rules)[0]["case_id"]
    state["evaluation"] = run_cases(
        env,
        policy,
        args.output / "evaluation",
        args.geometry_extrema,
        args.checkpoint,
        requirements_path=args.requirements,
        requirements_set=args.requirements_set,
        video_case_id=args.video_case or first,
        seed=args.seed,
        progress=print_progress,
        max_wall_seconds=remaining,
        motion_features=extract_features,
    )
    summaries = list((args.output / "evaluation").rglob("force_metrics.json"))
    if not summaries or any(json.loads(p.read_text())["status"] != "available" for p in summaries):
        raise ValueError("Evaluation has no complete set of load summaries")


def evaluate(env, session):
    """Load the checkpoint actor and judge it on the requirement cases."""
    args = session.args
    config = learner_config(args, session.identity, session.state)
    policy = evaluation_policy(
        env, args, config, session.identity, session.checkpoint_record, session.compatibility
    )
    run_evaluation(env, args, policy, session.state, session.started)


def main(argv=None):
    return run(parse_args(argv), "evaluate", evaluate)


if __name__ == "__main__":
    raise SystemExit(main())
