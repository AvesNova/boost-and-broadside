"""Weight averages kept beside the live weights, and checkpoints.

The averages are side copies: training reads and steps the live weights only, and the
averages are updated from them once per update, under no_grad, into their own tensors.

Both start at the end of the stage's learning-rate warm-up (lean.learn.config.
stage_warmup_steps): the first update that ends at or past it sets both to the live weights
(count 1), so no weights from the warm-up remain in either. Until then the EMA is a copy of
the live weights (the league's EMA member plays the live weights) and the uniform average is
empty (count 0). After it:

- EMA: ema = decay * ema + (1 - decay) * live (LearnConfig.ema_decay per update, v2's 0.95:
  a half-life of about 13.5 updates).
- Uniform: the plain mean of the live weights after every update from the first one,
  the running mean uniform += (live - uniform) / n.

Every rank of a data-parallel run holds the same live weights and Adam step count, so the
averages are the same on every rank; a checkpoint holds them and the count, so a resume
continues them.

Buffers are not averaged; a policy loaded with averaged weights keeps its own buffers.
"""

import dataclasses
from pathlib import Path

import torch
from torch import Tensor, nn

from lean.learn.config import LearnConfig, stage_warmup_steps


class WeightAverages:
    """The EMA and the uniform average of a policy's parameters (float32, on its device)."""

    def __init__(self, policy: nn.Module, config: LearnConfig, cloning: bool = False):
        """`cloning`: the averages of a BC stage (both averages start after that stage's
        warm-up, stage_warmup_steps)."""
        self.decay = config.ema_decay
        self.warmup_steps = stage_warmup_steps(config, cloning)
        self.ema = {
            name: parameter.detach().float().clone()
            for name, parameter in policy.named_parameters()
        }
        self.uniform = {name: torch.zeros_like(value) for name, value in self.ema.items()}
        self.count = 0  # updates in the averages since the warm-up's end

    @torch.no_grad()
    def update(self, policy: nn.Module, adam_steps: int) -> None:
        """Fold in the live weights after an update; `adam_steps` the stage's Adam steps so far."""
        parameters = dict(policy.named_parameters())
        names = list(self.ema)
        live = [parameters[name].detach().float() for name in names]
        ema = [self.ema[name] for name in names]
        if adam_steps < self.warmup_steps or self.count == 0:
            torch._foreach_copy_(ema, live)
        else:
            torch._foreach_lerp_(ema, live, 1.0 - self.decay)
        if adam_steps >= self.warmup_steps:
            self.count += 1
            torch._foreach_lerp_([self.uniform[name] for name in names], live, 1.0 / self.count)

    def weights(self, which: str, policy: nn.Module) -> dict[str, Tensor]:
        """A state dict for `policy`: its own ("live"), or with the "ema" or "uniform"
        parameters in place (the uniform falls back to the live weights while empty)."""
        checkpoint = {"live": policy.state_dict(), "averages": self.state()}
        return {
            name: value.detach().clone()
            for name, value in policy_weights(checkpoint, which).items()
        }

    def state(self) -> dict:
        return {"ema": self.ema, "uniform": self.uniform, "count": self.count}

    def load(self, state: dict) -> None:
        self.ema = {name: value.clone() for name, value in state["ema"].items()}
        self.uniform = {name: value.clone() for name, value in state["uniform"].items()}
        self.count = state["count"]


def save_checkpoint(
    path, policy: nn.Module, averages: WeightAverages, config: LearnConfig, **extra
) -> None:
    """The live weights, both averages, the model's and the learner's configs, and `extra`
    (stage, updates, steps, the teacher term, ...) in one file, written to a temporary file
    that then replaces `path` (a write that fails part way leaves the previous file whole)."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model_config": policy.config,
            "learn_config": dataclasses.asdict(config),
            "live": policy.state_dict(),
            "averages": averages.state(),
            **extra,
        },
        temporary,
    )
    temporary.replace(path)


LIVE_SNAPSHOT_PREFIX = "live_"


def live_snapshot_path(directory, steps: int) -> Path:
    """Where the live weights after the RL update that ends at `steps` are written."""
    return Path(directory) / f"{LIVE_SNAPSHOT_PREFIX}{steps:012d}.pt"


def save_live_snapshot(directory, policy: nn.Module, steps: int, update: int) -> Path:
    """The policy's live state dict, copied to the CPU, with the stage's environment `steps`
    and the `update`'s index after it, written to live_snapshot_path through a temporary file.
    The copy to the CPU is the only device synchronisation."""
    path = live_snapshot_path(directory, steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    live = {
        name: value.detach().to("cpu", copy=True) for name, value in policy.state_dict().items()
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"live": live, "steps": steps, "update": update}, temporary)
    temporary.replace(path)
    return path


def load_checkpoint(path, device=None) -> dict:
    """A checkpoint written by save_checkpoint (this project's own files: full unpickling)."""
    return torch.load(path, map_location=device, weights_only=False)


def policy_weights(checkpoint: dict, which: str) -> dict[str, Tensor]:
    """The state dict of `which` ("live", "ema" or "uniform") from a loaded checkpoint (the
    uniform falls back to the live weights while empty)."""
    state = dict(checkpoint["live"])
    averages = checkpoint["averages"]
    if which == "live" or (which == "uniform" and averages["count"] == 0):
        return state
    for name, value in averages[which].items():
        state[name] = value.to(state[name].dtype)
    return state
