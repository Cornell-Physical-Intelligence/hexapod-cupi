"""The delay predictor a trainer puts in front of the actor: the actor's inputs now -> the same inputs
``controls`` controls (20 ms each) later.

This is the network and loader of records/distilled_bm0_u1000_20261112/scripts/delay_predictor.py,
which collects data and fits it; a ``predictor.pt`` that script writes loads here unchanged, so the
native trainer (scripts/train.py ``--predictor``) and the surrogate scripts read the same file.

The four older history frames of the next input are exact copies of frames in the current one and
the command is held, so those values are copied (``source``), not learned; the network outputs the
change of the others (``learned``).
"""

import torch
from torch import nn

WIDTH = 278
HIDDEN = (256, 256, 128)


class DelayPredictor(nn.Module):
    """inputs now -> inputs ``controls`` controls later (each control one application of step)."""

    def __init__(self, source, learned, linear=False):
        super().__init__()
        self.register_buffer("source", torch.as_tensor(source, dtype=torch.long))
        self.register_buffer("learned", torch.as_tensor(learned, dtype=torch.long))
        for name, size in (
            ("mean", WIDTH),
            ("scale", WIDTH),
            ("delta_mean", len(learned)),
            ("delta_scale", len(learned)),
        ):
            self.register_buffer(name, torch.zeros(size))
        if linear:
            self.net = nn.Linear(WIDTH, len(learned))
        else:
            layers, width = [], WIDTH
            for hidden in HIDDEN:
                layers += [nn.Linear(width, hidden), nn.ELU()]
                width = hidden
            self.net = nn.Sequential(*layers, nn.Linear(width, len(learned)))

    def step(self, x):
        change = self.net((x - self.mean) / self.scale) * self.delta_scale + self.delta_mean
        return x[:, self.source].index_add(1, self.learned, change)

    def forward(self, x, controls=1):
        for _ in range(controls):
            x = self.step(x)
        return x


def build(saved):
    """The predictor a ``predictor.pt`` payload holds, in evaluation mode."""
    model = DelayPredictor(saved["source"], saved["learned"])
    model.load_state_dict(saved["state_dict"])
    return model.eval()
