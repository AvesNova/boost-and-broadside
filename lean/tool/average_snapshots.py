"""Averaged checkpoints rebuilt from a run's live snapshots (LearnConfig.live_snapshots).

    uv run --no-sync python -m lean.tool.average_snapshots RUN --out DIR
        [--start CHECKPOINT[:ema|live|uniform]] [--decays 0.8 0.9 0.95 0.98]
        [--windows 10 25 50] [--from-steps N] [--to-steps N] [--template CHECKPOINT]

Reads RUN/snapshots/live_<steps>.pt (the live weights after each RL update) in step order and
writes to DIR:

- ema<decay>.pt (ema0.80.pt, ema0.90.pt, ema0.95.pt, ema0.98.pt): ema = decay * ema +
  (1 - decay) * live over every snapshot, as lean.learn.weights.WeightAverages does it. The EMA
  starts at the first snapshot's live weights, or with `--start` at that checkpoint's weights
  (the EMA by default), the first snapshot then folded in like the rest. A run's own EMA at the
  snapshots' first update is reproduced with `--start` at the checkpoint the snapshots
  continue from (its averaged weights, e.g. a resume's checkpoint), given that EMA's decay.
- uniform<N>.pt (uniform10.pt, uniform25.pt, uniform50.pt): the plain mean of the last N
  snapshots; a window longer than the snapshots is skipped (printed).
- live.pt: the last snapshot's live weights.

Only the parameters are averaged (as in training); the buffers are the last snapshot's.
`--from-steps` / `--to-steps` keep the snapshots in that step range (inclusive).

Each file is a checkpoint `lean.eval` loads as `net:FILE`: the model and learn configs of
`--template` (default RUN/rl.pt, else RUN's latest checkpoint), the averaged weights as the
live weights and as both averages (so `:ema`, `:live` and `:uniform` give the same network),
and an `averaged` entry naming the average, its snapshots and its start. DIR/averages.json
lists the files.
"""

import argparse
import collections
import json
from pathlib import Path

import torch
from torch import Tensor

from lean import model
from lean.learn.pool import SNAPSHOTS
from lean.learn.weights import LIVE_SNAPSHOT_PREFIX, load_checkpoint, policy_weights

DECAYS = (0.8, 0.9, 0.95, 0.98)
WINDOWS = (10, 25, 50)


def live_snapshots(run: Path, from_steps: int | None = None, to_steps: int | None = None):
    """[(steps, path)] of RUN/snapshots/live_<steps>.pt in step order, within the range."""
    found = []
    for path in (Path(run) / SNAPSHOTS).glob(f"{LIVE_SNAPSHOT_PREFIX}*.pt"):
        steps = int(path.stem.removeprefix(LIVE_SNAPSHOT_PREFIX))
        if (from_steps is None or steps >= from_steps) and (to_steps is None or steps <= to_steps):
            found.append((steps, path))
    return sorted(found)


def template_path(run: Path) -> Path:
    """RUN/rl.pt, else RUN's latest RL checkpoint."""
    run = Path(run)
    if (run / "rl.pt").exists():
        return run / "rl.pt"
    found = sorted((run / "checkpoints").glob("rl_*.pt"))
    if not found:
        raise FileNotFoundError(f"no rl.pt or checkpoints/rl_*.pt in {run}: give --template")
    return found[-1]


def start_weights(text: str) -> dict[str, Tensor]:
    """The state dict of `CHECKPOINT[:ema|live|uniform]` (the EMA by default), on the CPU."""
    path, _, which = text.rpartition(":")
    if which not in ("ema", "live", "uniform"):
        path, which = text, "ema"
    return policy_weights(load_checkpoint(path, "cpu"), which)


class Averages:
    """The EMAs and the last windows of live parameters, fed one snapshot at a time."""

    def __init__(self, names: list[str], decays, windows, start: dict[str, Tensor] | None):
        self.names, self.decays = names, tuple(decays)
        self.emas = None
        if start is not None:
            self.emas = {
                decay: [start[name].detach().float().clone() for name in names]
                for decay in self.decays
            }
        self.recent = collections.deque(maxlen=max(windows, default=1))
        self.count = 0

    @torch.no_grad()
    def add(self, live: dict[str, Tensor]) -> None:
        parameters = [live[name].float() for name in self.names]
        if self.emas is None:
            self.emas = {decay: [value.clone() for value in parameters] for decay in self.decays}
        else:
            for decay, ema in self.emas.items():
                torch._foreach_lerp_(ema, parameters, 1.0 - decay)
        self.recent.append(parameters)
        self.count += 1

    def ema(self, decay: float) -> dict[str, Tensor]:
        return dict(zip(self.names, self.emas[decay]))

    def uniform(self, window: int) -> dict[str, Tensor]:
        """The plain mean of the last `window` snapshots (summed in float32 in step order)."""
        last = list(self.recent)[-window:]
        total = [value.clone() for value in last[0]]
        for parameters in last[1:]:
            torch._foreach_add_(total, parameters)
        torch._foreach_div_(total, float(len(last)))
        return dict(zip(self.names, total))


def averaged_checkpoint(
    template: dict, last_live: dict[str, Tensor], parameters: dict[str, Tensor], averaged: dict
) -> dict:
    """A checkpoint lean.eval loads as net:FILE: `parameters` over the last live state dict,
    as the live weights and as both averages."""
    state = dict(last_live)
    for name, value in parameters.items():
        state[name] = value.to(state[name].dtype)
    weights = {name: value.float() for name, value in parameters.items()}
    return {
        "model_config": template["model_config"],
        "learn_config": template["learn_config"],
        "live": state,
        "averages": {"ema": weights, "uniform": weights, "count": averaged["snapshots"]},
        "stage": "rl",
        "steps": averaged["last_steps"],
        "updates": averaged["last_update"] + 1,
        "averaged": averaged,
    }


def save(path: Path, checkpoint: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def build(
    run,
    out,
    decays=DECAYS,
    windows=WINDOWS,
    start: str | None = None,
    from_steps: int | None = None,
    to_steps: int | None = None,
    template: str | None = None,
) -> dict[str, dict]:
    """Writes the averaged checkpoints of RUN's live snapshots to `out`; returns
    {file name: its `averaged` entry}."""
    run, out = Path(run), Path(out)
    snapshots = live_snapshots(run, from_steps, to_steps)
    if not snapshots:
        raise FileNotFoundError(f"no {LIVE_SNAPSHOT_PREFIX}*.pt in {run / SNAPSHOTS} in range")
    template_file = Path(template) if template is not None else template_path(run)
    template_checkpoint = load_checkpoint(template_file, "cpu")
    names = [
        name for name, _ in model.Policy(template_checkpoint["model_config"]).named_parameters()
    ]
    averages = Averages(names, decays, windows, None if start is None else start_weights(start))
    last = None
    for _, path in snapshots:
        last = torch.load(path, map_location="cpu", weights_only=True)
        averages.add(last["live"])
    common = dict(
        run=str(run),
        template=str(template_file),
        first_steps=snapshots[0][0],
        last_steps=last["steps"],
        last_update=last["update"],
    )
    out.mkdir(parents=True, exist_ok=True)
    written = {}

    def write(name: str, parameters: dict[str, Tensor], **entry) -> None:
        averaged = {**common, **entry}
        save(
            out / name, averaged_checkpoint(template_checkpoint, last["live"], parameters, averaged)
        )
        written[name] = averaged
        print(f"{out / name}: {entry}", flush=True)

    for decay in decays:
        write(
            f"ema{decay:.2f}.pt",
            averages.ema(decay),
            kind="ema",
            decay=decay,
            snapshots=averages.count,
            start=start,
        )
    for window in windows:
        if window > averages.count:
            print(f"uniform{window}: skipped ({averages.count} snapshots)", flush=True)
            continue
        write(
            f"uniform{window}.pt",
            averages.uniform(window),
            kind="uniform",
            window=window,
            snapshots=window,
            first_steps=snapshots[-window][0],
        )
    write(
        "live.pt",
        {name: last["live"][name] for name in names},
        kind="live",
        snapshots=1,
        first_steps=last["steps"],
    )
    (out / "averages.json").write_text(json.dumps(written, indent=2) + "\n")
    return written


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path, help="the run directory (RUN/snapshots/live_*.pt)")
    parser.add_argument("--out", type=Path, required=True, help="where the files are written")
    parser.add_argument("--decays", type=float, nargs="+", default=list(DECAYS))
    parser.add_argument("--windows", type=int, nargs="+", default=list(WINDOWS))
    parser.add_argument(
        "--start",
        default=None,
        help="CHECKPOINT[:ema|live|uniform]: the EMAs' start (default: the first snapshot)",
    )
    parser.add_argument("--from-steps", type=int, default=None)
    parser.add_argument("--to-steps", type=int, default=None)
    parser.add_argument(
        "--template",
        default=None,
        help="the checkpoint whose configs the files take (default RUN/rl.pt, else the latest)",
    )
    arguments = parser.parse_args(argv)
    build(
        arguments.run,
        arguments.out,
        arguments.decays,
        arguments.windows,
        arguments.start,
        arguments.from_steps,
        arguments.to_steps,
        arguments.template,
    )


if __name__ == "__main__":
    main()
