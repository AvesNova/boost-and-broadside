"""Queue item 25's bin review: for every categorical head's support, at 15 / 31 / 63 / 127 bins
(the current range and knee), the bin width at typical values in target units and the
occupancy, from queue item 15's collections (calibrate-15/calibrate.py's subsamples); and each
support's marginal over its bins (the mean HL-Gauss target over the rows: the loss-minimising
constant prediction), the prior the heads' output biases start from.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/heads-25/review.py \
        ~/avesnova/boost-and-broadside/data/calibrate-15 OUT.json

Occupancy as calibrate-15/analyse.py (each target to its nearest centre in bin space, an angle
to its circle bin): bins holding 99% of the mass, the largest bin's share, perplexity.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from lean.learn.config import LearnConfig
from lean.model.geometry import GeometryColumn, column_centres, support_table, support_targets
from lean.model.policy import ModelConfig
from lean.model.value import symlog

COUNTS = (15, 31, 63, 127)
SIGMA = 0.75
MARGINAL_ROWS = 1_000_000  # rows per support for the marginal (a subsample of the 4M)


def width_at(column: GeometryColumn, centres: torch.Tensor, value: float) -> float:
    """The bin width in target units at `value` (the bin-space width times ds^-1/dx)."""
    width = float(centres[1] - centres[0])
    if column.knee > 0:
        return width * (1.0 + abs(value) / column.knee)
    return width


def occupancy(values: np.ndarray, column: GeometryColumn) -> dict:
    x = torch.from_numpy(values).float()
    centres = column_centres(column)
    width = float(centres[1] - centres[0])
    if column.circular:
        s = symlog(torch.atan2(torch.sin(x), torch.cos(x)), column.knee)
        index = torch.floor((s - (centres[0] - width / 2)) / width).long() % column.bins
    else:
        s = symlog(x, column.knee)
        index = ((s - centres[0]) / width).round().clamp(0, column.bins - 1).long()
    counts = torch.bincount(index, minlength=column.bins).double()
    share = (counts / counts.sum()).numpy()
    ordered = np.cumsum(np.sort(share)[::-1])
    positive = share[share > 0]
    return {
        "hold_99": int(np.sum(ordered < 0.99)) + 1,
        "largest": round(float(share.max()), 4),
        "perplexity": round(float(math.exp(-np.sum(positive * np.log(positive)))), 1),
    }


def marginal(values: np.ndarray, column: GeometryColumn) -> list[float]:
    x = torch.from_numpy(values[:MARGINAL_ROWS]).float()
    table = support_table((column,))
    total = torch.zeros(column.bins, dtype=torch.float64)
    for chunk in x.split(200_000):
        total += support_targets(chunk[:, None], table, SIGMA)[:, 0].double().sum(0)
    return (total / total.sum()).tolist()


def supports() -> list[tuple[str, str, GeometryColumn, tuple[float, ...]]]:
    """(head, data key, the current column at any count, typical values)."""
    learn, model = LearnConfig(), ModelConfig()
    names = ("damage", "kill_death", "objective_progress", "objective", "outcome")
    out = []
    for level in learn.level_names:
        i = names.index(level)
        column = GeometryColumn(
            level, 0, learn.value_knee[i], learn.value_low[i], learn.value_high[i]
        )
        out.append(("value", f"value_{level}", column, ()))
    for spec in model.next_state_columns:
        column = GeometryColumn(spec.name, 0, spec.knee, spec.low, spec.high)
        out.append(("next_state", f"next_{spec.name}", column, ()))
    typical = {
        "range": (20.0, 100.0, 300.0, 600.0, 1500.0),
        "gun_error": (0.008, 0.05, 0.5),
        "train_angle": (0.6,),
        "range_rate": (0.0, 100.0, 500.0),
        "line_of_sight_rate": (0.0, 0.3, 2.0),
        "energy_difference": (0.0,),
    }
    for column in model.pair_columns:
        out.append(("pair", f"pair_{column.name}", column, typical.get(column.name, ())))
    out.append(("field", "field_edge", model.field_column, (0.0, 160.0, 1000.0)))
    out.append(("edge", "map_edge", model.edge_column, (0.0, -300.0, -1500.0)))
    return out


def with_bins(column: GeometryColumn, bins: int) -> GeometryColumn:
    return GeometryColumn(
        column.name, bins, column.knee, column.low, column.high, column.circular, column.both_orders
    )


def main() -> None:
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    arrays = {n: np.load(data / f"team{n}.npz") for n in (4, 16)}
    report: dict = {}
    for head, key, column, typical in supports():
        values = {n: arrays[n][key] for n in arrays}
        quantiles = np.quantile(np.abs(values[4]), [0.5, 0.9, 0.99])
        points = tuple(typical) + tuple(float(q) for q in quantiles)
        entry = {
            "head": head,
            "knee": column.knee,
            "low": column.low,
            "high": column.high,
            "circular": column.circular,
            "abs_median_p90_p99": quantiles.tolist(),
            "counts": {},
        }
        for bins in COUNTS:
            sized = with_bins(column, bins)
            centres = column_centres(sized)
            entry["counts"][bins] = {
                "width_at": {f"{p:.4g}": width_at(sized, centres, p) for p in points},
                "occupancy": {f"{n}v{n}": occupancy(values[n], sized) for n in values},
                "marginal_4v4": marginal(values[4], sized),
            }
        report[key] = entry
        parts = []
        for bins in COUNTS:
            sized = entry["counts"][bins]
            at = sized["width_at"][f"{quantiles[0]:.4g}"]
            four = sized["occupancy"]["4v4"]
            parts.append(
                f"{bins}: w@med {at:.3g}, 99% in {four['hold_99']}, max {four['largest']:.1%}"
            )
        line = "; ".join(parts)
        print(f"{key}: {line}", flush=True)
    out.write_text(json.dumps(report))


if __name__ == "__main__":
    main()
