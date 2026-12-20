"""The categorical heads' recorded priors (lean.model.priors, queue item 25)."""

import math

import torch

from lean.model import ModelConfig
from lean.model.policy import SPREAD_HORIZONS
from lean.model.priors import (
    PRIOR_FLOOR,
    column_log_prior,
    log_prior,
    records,
)


def test_every_default_support_has_a_recorded_prior():
    """Catches a range, knee or bin count changed without a new measurement (the head would
    start uniform without anyone noticing): every default support's record matches it, the
    critic's levels excepted (they start uniform: lean.model.policy initialise_priors)."""
    config = ModelConfig()
    for column in config.next_state_columns:
        prior = log_prior(
            f"next_state/{column.name}",
            config.next_state_bins,
            column.low,
            column.high,
            column.knee,
        )
        assert prior is not None, column.name
    assert column_log_prior(config.damage_column) is not None
    # Only the model's heads have records (queue item 27: the pair, field-edge and map-edge
    # records went with those heads).
    assert {name.split("/")[0] for name in records()} == {"next_state", "geometry"}
    # ... and the optional heads' supports at the measured horizons (branch
    # feat/horizon-event-heads; test_optional_heads checks each against its support).
    geometry = [name for name in records() if name.startswith("geometry/")]
    assert geometry == ["geometry/damage"] + [f"geometry/damage_{h}" for h in SPREAD_HORIZONS]


def test_a_prior_is_a_floored_log_distribution_and_needs_its_own_support():
    """Catches a prior that is not a distribution, a bin below the floor (unreachable), and a
    record used on a support it was not measured on."""
    config = ModelConfig()
    column = config.damage_column
    prior = column_log_prior(column)
    assert prior.shape == (column.bins,)
    assert torch.allclose(prior.exp().sum(), torch.tensor(1.0), atol=1e-5)
    assert prior.min() >= math.log(PRIOR_FLOOR / column.bins) - 1e-5
    assert len(records()["geometry/damage"]["marginal"]) == column.bins
    name = "geometry/damage"
    assert log_prior(name, column.bins, column.low, column.high + 1.0, column.knee) is None
    assert log_prior(name, column.bins + 2, column.low, column.high, column.knee) is None
