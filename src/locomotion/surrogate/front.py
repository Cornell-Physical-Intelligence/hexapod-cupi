import torch

from contracts import frames

HISTORY_FRAMES = 5
PROPRIO_WIDTH = 42
COMMAND_START = HISTORY_FRAMES * PROPRIO_WIDTH
ACTOR_WIDTH = COMMAND_START + 3 + 18


def turn_observation(row):
    """Express an actor or critic observation in the partner-leg frame.

    The actor row holds five 42-value frames (rotation rate, gravity, 18 joint offsets, 18 joint
    rates), the command and the 18 last targets; the critic row appends the linear velocity.
    """
    width = row.shape[-1]
    if width not in (ACTOR_WIDTH, ACTOR_WIDTH + 3):
        raise ValueError(f"No legacy observation layout has {width} values")
    joints = list(frames.JOINT_PERMUTATION)
    index, sign = list(range(width)), [1.0] * width
    for frame in range(HISTORY_FRAMES):
        start = frame * PROPRIO_WIDTH
        for offset in (0, 1, 3, 4):
            sign[start + offset] = -1.0
        for block in (start + 6, start + 24):
            index[block : block + 18] = [block + joint for joint in joints]
    targets = COMMAND_START + 3
    index[targets : targets + 18] = [targets + joint for joint in joints]
    if width == ACTOR_WIDTH + 3:
        sign[ACTOR_WIDTH] = sign[ACTOR_WIDTH + 1] = -1.0
    return row[..., index] * row.new_tensor(sign)


def front_action(policy, observation):
    """Read the turned observation and return a body-order action for the surrogate."""
    action = torch.as_tensor(policy(turn_observation(observation)), dtype=torch.float32)
    if action.shape != (*observation.shape[:-1], len(frames.JOINT_PERMUTATION)):
        raise ValueError(
            f"An action has one row of 18 joints per observation, got {tuple(action.shape)}"
        )
    return action[..., list(frames.JOINT_PERMUTATION)]
