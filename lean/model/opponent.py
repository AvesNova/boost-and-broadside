"""The opponent-win-rate critic's input and encoder (ModelConfig.opponent_win_rate_critic): one
number per seat, the league's estimate of the live policy's probability of winning against that
game's opponent, read by the value head only.

`win_rate_logit` encodes the probability; `OpponentWinRateEncoder` turns it into a term the
value head adds to each of the seat's ship tokens (lean.model.policy).
"""

import torch
from torch import Tensor, nn

# The probability is clamped to [WIN_RATE_FLOOR, 1 - WIN_RATE_FLOOR] before its logit.
WIN_RATE_FLOOR = 0.01
# A self-play seat's rate: both teams are the live policy.
SELF_PLAY_WIN_RATE = 0.5


def win_rate_logit(win_rate: Tensor) -> Tensor:
    """logit(clamp(p, WIN_RATE_FLOOR, 1 - WIN_RATE_FLOOR)) in float32, the shape of `win_rate`."""
    clamped = win_rate.float().clamp(WIN_RATE_FLOOR, 1.0 - WIN_RATE_FLOOR)
    return torch.log(clamped) - torch.log1p(-clamped)


class OpponentWinRateEncoder(nn.Module):
    """One Linear from the win rate's logit to the trunk's width. It starts at zero (weight and
    bias), so a fresh encoder adds nothing."""

    def __init__(self, width: int):
        super().__init__()
        self.output = nn.Linear(1, width)
        with torch.no_grad():
            self.output.weight.zero_()
            self.output.bias.zero_()

    def forward(self, win_rate: Tensor) -> Tensor:
        """(..., 1, width): the term for every ship token of each seat; `win_rate` (...) the
        probability (win_rate_logit encodes it)."""
        return self.output(win_rate_logit(win_rate)[..., None])[..., None, :]
