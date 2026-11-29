"""The categorical heads' prior biases (queue item 25, author 2026-11-29): each output bias
starts at the log of its target's measured marginal over the bins (Lin et al. 2017's prior
initialisation, RetinaNet), with the last layer's weights small (orthogonal, gain 0.01), so a
fresh head predicts the marginal whatever its input and the first updates are not spent
learning the base rates (docs/rewrite/sections/heads-25.md "Initialisation").

The marginals are in priors.json beside this file, with their source: the mean HL-Gauss
target (sigma 0.75 bins) over measured rows, which is the constant prediction with the least
cross-entropy. Each record holds the support it was measured on (bins, range, knee, circle);
a support that differs from every record has no prior (`log_prior` returns None and the bias
stays 0, uniform), and lean/model/tests/test_priors.py checks that every default support has
one, so a changed range or bin count without a new measurement fails a test, not a run.

A floor mixes in PRIOR_FLOOR of the uniform distribution: no bin starts below PRIOR_FLOOR /
bins (at most -log(1 - PRIOR_FLOOR) = 0.01 nats above the exact marginal's loss), so a bin the
measurement left empty can still be reached.
"""

import functools
import json
import math
from pathlib import Path

import torch
from torch import Tensor

PRIOR_FLOOR = 0.01
PRIORS = Path(__file__).with_name("priors.json")


@functools.cache
def records() -> dict:
    """priors.json's records by name ("value/<level>", "next_state/<column>",
    "geometry/<column>": the geometry and damage columns by their GeometryColumn name)."""
    return json.loads(PRIORS.read_text())["supports"]


def _same(record: dict, bins: int, low: float, high: float, knee: float, circular: bool) -> bool:
    def close(a: float, b: float) -> bool:
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)

    return (
        record["bins"] == bins
        and bool(record.get("circular", False)) == circular
        and close(record["knee"], knee)
        and (circular or (close(record["low"], low) and close(record["high"], high)))
    )


def log_prior(
    name: str, bins: int, low: float, high: float, knee: float, circular: bool = False
) -> Tensor | None:
    """(bins,) float32 log of the recorded marginal (floored, PRIOR_FLOOR) of the support
    `name` when its record matches this support, else None."""
    record = records().get(name)
    if record is None or not _same(record, bins, low, high, knee, circular):
        return None
    marginal = torch.tensor(record["marginal"], dtype=torch.float64)
    marginal = marginal / marginal.sum()
    return torch.log((1.0 - PRIOR_FLOOR) * marginal + PRIOR_FLOOR / bins).float()


def column_log_prior(column) -> Tensor | None:
    """The prior of a geometry column (lean.model.geometry.GeometryColumn)."""
    return log_prior(
        f"geometry/{column.name}",
        column.bins,
        column.low,
        column.high,
        column.knee,
        column.circular,
    )


def value_log_prior(level: str, bins: int) -> Tensor | None:
    """The prior of a critic level ("value/<level>") at `bins` bins. The level's range and knee
    are the learner's (lean.learn.LearnConfig), which the model does not see: lean.train checks
    them against the record (`value_prior_matches`) and keeps a uniform bias where they
    differ."""
    record = records().get(f"value/{level}")
    if record is None or record["bins"] != bins:
        return None
    return log_prior(f"value/{level}", bins, record["low"], record["high"], record["knee"], False)


def value_prior_matches(level: str, bins: int, low: float, high: float, knee: float) -> bool:
    """Whether the recorded marginal of a critic level was measured on this support."""
    return log_prior(f"value/{level}", bins, low, high, knee) is not None
