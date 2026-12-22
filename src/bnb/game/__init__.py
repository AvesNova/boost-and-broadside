"""The game step: elimination, its zone shrinking until one team is left."""

from .core import (
    GameConfig,
    deal,
    draw_noise,
    field_edge_distance,
    observe,
    reset,
    sighted_by_enemy,
    step,
    take_deal,
    tick,
    tracked_by_enemy,
    train_angle,
    visible_rows,
)

__all__ = [
    "GameConfig",
    "deal",
    "draw_noise",
    "field_edge_distance",
    "observe",
    "train_angle",
    "reset",
    "sighted_by_enemy",
    "step",
    "take_deal",
    "tick",
    "tracked_by_enemy",
    "visible_rows",
]
