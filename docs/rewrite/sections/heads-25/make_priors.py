"""Queue item 25: write lean/model/priors.json, the categorical heads' measured marginals (the
mean HL-Gauss target over the rows, sigma 0.75 bins) on the default supports, from review.py's
output (queue item 15's 4v4 collection) and collect_damage.py's 4v4 collection (the damage).

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/heads-25/make_priors.py \
        REVIEW.json DAMAGE.npz
"""

import json
import sys
from datetime import date

import numpy as np
import torch

from lean.learn.config import LearnConfig
from lean.model.geometry import column_centres, support_table, support_targets
from lean.model.policy import ModelConfig
from lean.model.priors import PRIORS

SIGMA = 0.75


def rounded(values) -> list[float]:
    return [float(f"{value:.6g}") for value in values]


def main() -> None:
    review = json.loads(open(sys.argv[1]).read())
    damage = np.load(sys.argv[2])
    learn, model = LearnConfig(), ModelConfig()
    supports: dict = {}
    names = ("damage", "kill_death", "objective_progress", "objective", "outcome")
    for level in learn.level_names:
        i = names.index(level)
        entry = review[f"value_{level}"]
        supports[f"value/{level}"] = {
            "bins": model.value_bins,
            "low": learn.value_low[i],
            "high": learn.value_high[i],
            "knee": learn.value_knee[i],
            "marginal": rounded(entry["counts"][str(model.value_bins)]["marginal_4v4"]),
        }
    for column in model.next_state_columns:
        entry = review[f"next_{column.name}"]
        supports[f"next_state/{column.name}"] = {
            "bins": model.next_state_bins,
            "low": column.low,
            "high": column.high,
            "knee": column.knee,
            "marginal": rounded(entry["counts"][str(model.next_state_bins)]["marginal_4v4"]),
        }
    keys = {column.name: f"pair_{column.name}" for column in model.pair_columns}
    keys.update(field_edge="field_edge", map_edge="map_edge")
    for column in (*model.pair_columns, model.field_column, model.edge_column):
        entry = review[keys[column.name]]
        supports[f"geometry/{column.name}"] = {
            "bins": column.bins,
            "low": column.low,
            "high": column.high,
            "knee": column.knee,
            "circular": column.circular,
            "marginal": rounded(entry["counts"][str(column.bins)]["marginal_4v4"]),
        }
    column = model.damage_column
    hits = torch.from_numpy(damage["bullet"] + damage["collision"]).float()
    table = support_table((column,))
    marginal = support_targets(hits[:, None], table, SIGMA)[:, 0].double().mean(0)
    supports[f"geometry/{column.name}"] = {
        "bins": column.bins,
        "low": column.low,
        "high": column.high,
        "knee": column.knee,
        "circular": False,
        "marginal": rounded(marginal.tolist()),
    }
    assert column_centres(column).shape[0] == column.bins
    record = {
        "source": (
            f"queue item 25 ({date.today().isoformat()}): "
            "docs/rewrite/sections/heads-25/make_priors.py. The mean HL-Gauss target (sigma "
            "0.75 bins) over measured rows of the default scripted agent against itself, 4v4, "
            "the training game. Value levels (each living ship's discounted Monte Carlo "
            "return), next-state columns and the geometry columns: queue item 15's collection "
            "(docs/rewrite/sections/calibrate-15/, 1,024 environments x 8,000 ticks; "
            "1M-row subsamples). The damage: the steps with a bullet or collision hit, "
            "docs/rewrite/sections/heads-25/collect_damage.py (256 environments x 4,000 "
            f"ticks, CPU, {hits.numel()} hit steps)."
        ),
        "supports": supports,
    }
    PRIORS.write_text(json.dumps(record, indent=1) + "\n")
    print(f"written {PRIORS}: {len(supports)} supports")


if __name__ == "__main__":
    main()
