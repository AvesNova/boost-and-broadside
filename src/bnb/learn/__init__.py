"""The learner: rewards, rollout collection, returns, the update of the BC stage and of RL,
weight averages and checkpoints."""

from bnb.contract import LEVEL_NAMES
from bnb.learn.config import LearnConfig, learning_rate
from bnb.learn.pool import League
from bnb.learn.returns import (
    fallen_team_values,
    generalised_advantages,
    normalise_advantages,
    value_centres,
    value_knees,
)
from bnb.learn.rewards import reward_step, tick_events
from bnb.learn.rollout import (
    CollectCarry,
    Opponent,
    Rollout,
    collect,
    draw_team_sizes,
    start,
)
from bnb.learn.store import RolloutStore
from bnb.learn.training import TeacherTerm, make_optimiser, update
from bnb.learn.weights import WeightAverages, load_checkpoint, policy_weights, save_checkpoint

__all__ = [
    "CollectCarry",
    "LEVEL_NAMES",
    "LearnConfig",
    "League",
    "Opponent",
    "Rollout",
    "RolloutStore",
    "TeacherTerm",
    "WeightAverages",
    "collect",
    "draw_team_sizes",
    "fallen_team_values",
    "generalised_advantages",
    "learning_rate",
    "load_checkpoint",
    "make_optimiser",
    "normalise_advantages",
    "policy_weights",
    "reward_step",
    "save_checkpoint",
    "start",
    "tick_events",
    "update",
    "value_centres",
    "value_knees",
]
