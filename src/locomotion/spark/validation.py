"""Keep allocation bounds and completed-update behavior shared across entry points."""

import math

from locomotion.omniwalk.agents.rsl_rl_ppo_cfg import recipe_options
from locomotion.omniwalk.mdp.commands import default_gait_clock

RANDOMIZATION_NAMES = ("none", "table2_v1")

ALLOCATION_PROFILES = ("standard", "flat_pilot_v1")
CLEANUP_MARGIN_SECONDS = 400
# Training stops at UPDATE_LIMIT; a training pack that opts in to extended updates may run to the larger limit.
UPDATE_LIMIT, EXTENDED_UPDATE_LIMIT = 2000, 5000
# The module that each native mode runs and the arguments that select the mode inside that module: an option
# and its value, or a flag alone.
ENTRY_POINTS = {
    "train": ("locomotion.scripts.train", ()),
    "evaluate": ("locomotion.scripts.play", ()),
    "diagnostic": ("locomotion.scripts.diagnose", ()),
    "probe": ("locomotion.scripts.diagnose", ("--noise-probe",)),
    "replay": ("locomotion.amp.replay_native", ("--mode", "replay")),
}


def update_limit(mode, extended):
    """The largest update count a native allocation accepts; only training can opt in to the extended limit."""
    if extended and mode != "train":
        raise ValueError("Extended updates apply to training only")
    return EXTENDED_UPDATE_LIMIT if extended else UPDATE_LIMIT


def validate_randomization(mode, name):
    """Return the identity of a Step 7 declaration, or None for the nominal robot.

    Training and standing admission may draw; evaluation and noise probes stay nominal.
    """
    if name not in RANDOMIZATION_NAMES or (name != "none" and mode not in ("train", "diagnostic")):
        raise ValueError("A randomization declaration applies to training and standing diagnostics")
    if name == "none":
        return None
    from locomotion.robots import randomization as rnd

    return rnd.identity_record(name)


def decay_updates(updates, decay):
    """Updates over which the action deviation falls to its final value; the whole run unless declared."""
    return updates if decay is None else decay


def validate_decay(mode, updates, decay):
    """A training decay length that ends after the run would never reach the final deviation."""
    if decay is not None and (
        type(decay) is not int
        or not 1 <= decay <= EXTENDED_UPDATE_LIMIT
        or (mode == "train" and decay > updates)
    ):
        raise ValueError(
            "The deviation decay length lies between 1 update and the training updates"
        )


def validate_deadline(mode, profile, seconds):
    """Keep the standard bound; allow the named flat pilot a finite allocation."""
    if profile not in ALLOCATION_PROFILES:
        raise ValueError("Unknown allocation profile")
    if profile == "flat_pilot_v1" and mode not in ("train", "evaluate", "diagnostic"):
        raise ValueError(
            "The flat pilot deadline applies to training, evaluation and standing diagnostics"
        )
    limit = 21600 if profile == "flat_pilot_v1" else 6600
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= limit:
        raise ValueError("Native deadline exceeds the allocation profile")


def finish_training_update(update, updates, elapsed, deadline, checkpoint, save_loads):
    """Save the last complete update before a deadline failure."""
    expired = elapsed >= deadline
    if update % 50 == 0 or update == updates or expired:
        checkpoint(update)
        save_loads()
    if expired and update < updates:
        raise TimeoutError("Training allocation ended after a complete PPO update")


def collected_transitions(update, config, num_envs):
    """Environment controls collected through ``update``: each update gathers the configured rollout per replica."""
    return update * config["num_steps_per_env"] * num_envs


LEARNER_OPTION_DEFAULTS = {
    "observation_scaling": "none",
    "command_segments": "continuous",
    "learning_rate_max": None,
    "action_std": 0.15,
    "action_noise_correlation": 0.0,
    "action_std_final": None,
    "gait_clock": 0,
    "action_smoothing": "none",
    "velocity_noise": 0.0,
    "action_std_decay_updates": None,
    "steps_per_env": 24,
}
# Every ppo_config option at its default; default_gait_clock sets the clock of each mode.
OPTION_DEFAULTS = {
    "action_mean": "unbounded",
    "observation_normalization": "empirical",
    **LEARNER_OPTION_DEFAULTS,
}


def options_to_name(mode, networks, options):
    """Return the learner options that differ from the trainer's own defaults for this mode."""
    defaults = {**LEARNER_OPTION_DEFAULTS, "gait_clock": default_gait_clock(mode, networks)}
    return {
        key: value
        for key, value in options.items()
        if value != LEARNER_OPTION_DEFAULTS[key] or value != defaults[key]
    }


def resolve_learner_options(recipe, mode, learner, networks, options):
    """Return every learner option of a run: training and evaluation of the MLP networks start from the
    recipe under either learner, other runs from the defaults, and each option that is not None replaces
    the start value."""
    if mode not in ("train", "evaluate") or networks != "mlp":
        recipe = "none"
    explicit = {key: value for key, value in options.items() if value is not None}
    return {
        **OPTION_DEFAULTS,
        "gait_clock": default_gait_clock(mode, networks),
        **recipe_options(recipe, **explicit),
    }
