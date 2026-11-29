"""The categorical heads' recorded priors (lean.model.priors, queue item 25)."""

import math

import torch

from lean.learn import LearnConfig
from lean.model import ModelConfig
from lean.model.priors import (
    PRIOR_FLOOR,
    column_log_prior,
    log_prior,
    records,
    value_log_prior,
    value_prior_matches,
)


def test_every_default_support_has_a_recorded_prior():
    """Catches a range, knee or bin count changed without a new measurement (the head would
    start uniform without anyone noticing): every default support's record matches it, the
    critic's against the learner's support."""
    config, learn = ModelConfig(), LearnConfig()
    names = ("damage", "kill_death", "objective_progress", "objective", "outcome")
    for level in learn.level_names:
        i = names.index(level)
        assert value_log_prior(level, config.value_bins) is not None, level
        assert value_prior_matches(
            level, config.value_bins, learn.value_low[i], learn.value_high[i], learn.value_knee[i]
        ), level
    for column in config.next_state_columns:
        prior = log_prior(
            f"next_state/{column.name}",
            config.next_state_bins,
            column.low,
            column.high,
            column.knee,
        )
        assert prior is not None, column.name
    for column in (
        *config.pair_columns,
        config.field_column,
        config.edge_column,
        config.damage_column,
    ):
        assert column_log_prior(column) is not None, column.name


def test_a_prior_is_a_floored_log_distribution_and_needs_its_own_support():
    """Catches a prior that is not a distribution, a bin below the floor (unreachable), and a
    record used on a support it was not measured on."""
    config = ModelConfig()
    for column in (*config.pair_columns, config.edge_column, config.damage_column):
        prior = column_log_prior(column)
        assert prior.shape == (column.bins,)
        assert torch.allclose(prior.exp().sum(), torch.tensor(1.0), atol=1e-5)
        assert prior.min() >= math.log(PRIOR_FLOOR / column.bins) - 1e-5
        record = records()[f"geometry/{column.name}"]
        assert len(record["marginal"]) == column.bins
    edge = config.edge_column
    assert log_prior("geometry/map_edge", edge.bins, edge.low, edge.high + 1.0, edge.knee) is None
    assert log_prior("geometry/map_edge", 31, edge.low, edge.high, edge.knee) is None
    assert value_log_prior("damage", 31) is None
