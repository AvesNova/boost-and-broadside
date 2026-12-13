"""Branch feat/horizon-event-heads: add the optional heads' measured marginals to
lean/model/priors.json (the mean HL-Gauss target over the rows, sigma 0.75 bins, as queue item
25's records; every other record is kept as it is), from measure.py's 4v4 subsample:

- next_state/angle: the angle-of-attack column's one-tick change (ModelConfig.angle_column);
- next_state/shield_<h>: the shield's change at each measured horizon (horizon_shield);
- geometry/damage_<h>: a struck window's damage at each measured horizon (horizon_incoming).

The supports are the code's (ANGLE_COLUMN, SHIELD_COLUMN.at, horizon_damage_columns): run it
again after changing a range or a knee. A horizon between two measured ones has an
interpolated support and no record; its head starts uniform.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/horizon-events/make_priors.py \
        EVENTS_4v4.npz
"""

import json
import sys
from datetime import date

import numpy as np
import torch

from lean.model.geometry import support_table, support_targets
from lean.model.policy import (
    ANGLE_COLUMN,
    SPREAD_HORIZONS,
    ModelConfig,
    horizon_damage_columns,
    horizon_shield_columns,
)
from lean.model.priors import PRIORS
from lean.model.value import buffered_centres, hl_gauss_targets

SIGMA = 0.75
NOTE = " Branch feat/horizon-event-heads"


def rounded(values) -> list[float]:
    return [float(f"{value:.6g}") for value in values]


def next_state_record(column, bins: int, values: np.ndarray) -> dict:
    centres = buffered_centres(column.low, column.high, column.knee, bins)
    targets = hl_gauss_targets(torch.from_numpy(values).float(), centres, column.knee, SIGMA)
    return {
        "bins": bins,
        "low": column.low,
        "high": column.high,
        "knee": column.knee,
        "marginal": rounded(targets.double().mean(0).tolist()),
    }


def main() -> None:
    raw = np.load(sys.argv[1])
    record = json.loads(PRIORS.read_text())
    supports = record["supports"]
    config = ModelConfig(next_state_horizons=(1, *SPREAD_HORIZONS))
    bins = config.next_state_bins
    added = {"next_state/angle": next_state_record(ANGLE_COLUMN, bins, raw["angle_1"])}
    for horizon, column in zip(SPREAD_HORIZONS, horizon_shield_columns(config), strict=True):
        added[f"next_state/{column.name}"] = next_state_record(
            column, bins, raw[f"shield_{horizon}"]
        )
    for horizon, column in zip(SPREAD_HORIZONS, horizon_damage_columns(config), strict=True):
        hits = torch.from_numpy(raw[f"damage_{horizon}"]).float()
        marginal = support_targets(hits[:, None], support_table((column,)), SIGMA)[:, 0]
        added[f"geometry/{column.name}"] = {
            "bins": column.bins,
            "low": column.low,
            "high": column.high,
            "knee": column.knee,
            "circular": False,
            "marginal": rounded(marginal.double().mean(0).tolist()),
        }
    supports.update(added)
    record["source"] = record["source"].split(NOTE)[0] + (
        f"{NOTE} ({date.today().isoformat()}): "
        "docs/rewrite/sections/horizon-events/make_priors.py added next_state/angle, "
        "next_state/shield_<h> and geometry/damage_<h> (the optional heads' supports) from "
        "docs/rewrite/sections/horizon-events/measure.py's 4v4 collection (128 environments "
        "x 3,000 ticks, CPU; subsamples of at most 200,000 rows per quantity and horizon)."
    )
    PRIORS.write_text(json.dumps(record, indent=1) + "\n")
    print(f"written {PRIORS}: {len(added)} supports added, {len(supports)} in all")


if __name__ == "__main__":
    main()
