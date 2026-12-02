"""Value-support re-measure on the current game: the discounted Monte Carlo return of every
living ship, per trained level, from collect.py's records (docs/rewrite/sections/returns-28/).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/supports-2026-12-02/analyse.py DATA OUT.json

The rewards are the learner's (collect.py saved them at LearnConfig's weights); the return is
lean.learn.returns.generalised_advantages with value 0 and lambda 1 at LearnConfig's discount,
on every ship alive at a tick's start in an episode that ended inside the run. Per level and
team size: percentiles, and the share of returns outside the measured range
(LearnConfig.value_low / value_high) and outside the outermost bin centres.
"""

import json
import sys
from pathlib import Path

import torch

from lean.contract import LEVEL_NAMES
from lean.learn.config import LearnConfig
from lean.learn.returns import generalised_advantages
from lean.model.value import BUFFER_COLUMNS, COLUMNS, symexp, symlog

CHUNK = 16
PERCENTILES = (0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0)


def returns_of(record: dict, config: LearnConfig) -> torch.Tensor:
    """(rows, levels) discounted Monte Carlo returns of the valued rows."""
    done, alive, reward = record["done"], record["alive"], record["reward"]
    ticks = done.shape[0]
    index = torch.arange(ticks)[:, None]
    complete = index <= torch.where(done, index, -1).amax(0)[None, :]
    parts = []
    for start in range(0, done.shape[1], CHUNK):
        envs = slice(start, start + CHUNK)
        zero = torch.zeros_like(reward[:, envs])
        bootstrap = torch.zeros(reward[:, envs].shape[1:])
        advantage = generalised_advantages(
            reward[:, envs], zero, bootstrap, done[:, envs], config.discount, 1.0
        )[0]
        valued = alive[:, envs] & complete[:, envs, None]
        parts.append(advantage[valued])
    return torch.cat(parts)


def outermost(config: LearnConfig, level: int) -> tuple[float, float]:
    """The outermost bin centres of a level's support, in target units."""
    low, high = config.value_low[level], config.value_high[level]
    knee = config.value_knee[level]
    low_s, high_s = (float(symlog(torch.tensor(x), knee)) for x in (low, high))
    width = (high_s - low_s) / (COLUMNS - 2 * BUFFER_COLUMNS - 1)
    edges = (low_s - BUFFER_COLUMNS * width, high_s + BUFFER_COLUMNS * width)
    return tuple(float(symexp(torch.tensor(x), knee)) for x in edges)


def main() -> None:
    data, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    config = LearnConfig()
    report: dict = {}
    for path in sorted(data.glob("team*.pt"), key=lambda p: int(p.stem[4:])):
        record = torch.load(path, weights_only=False)
        values = returns_of(record, config)
        size = int(path.stem[4:])
        entry = {"rows": values.shape[0], "episodes": int(record["done"].sum())}
        for column_index, name in enumerate(record["levels"]):
            level = LEVEL_NAMES.index(name)
            column = values[:, column_index]
            ordered = torch.sort(column).values
            last = ordered.numel() - 1
            low, high = config.value_low[level], config.value_high[level]
            edge_low, edge_high = outermost(config, level)
            entry[name] = {
                "percentiles": {str(p): float(ordered[round(p * last)]) for p in PERCENTILES},
                "outside_range": float(((column < low) | (column > high)).float().mean()),
                "outside_outermost_centres": float(
                    ((column < edge_low) | (column > edge_high)).float().mean()
                ),
                "range": [low, high],
                "outermost_centres": [edge_low, edge_high],
            }
        report[f"{size}v{size}"] = entry
        del record
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
