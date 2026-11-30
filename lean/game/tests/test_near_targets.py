"""The hit test against each bullet's nearest ships (GameConfig.near_targets, core._hit_test):
the same game as the test against every ship."""

import dataclasses

import pytest
import torch

from lean.contract import BULLET_SLOTS
from lean.game import core
from lean.game.tests.test_ghost_bullets import BASE, play

torch.set_num_threads(1)
PER_TEAM = 10  # more slots than near_targets, so the nearest-ships test runs
TICKS = 6 * BULLET_SLOTS


def test_the_test_covers_every_ship_up_to_near_targets_slots():
    """Every ship is tested when there are no more slots than near_targets, or with 0."""
    near = BASE.near_targets
    assert 0 < near < 2 * PER_TEAM
    assert core.hit_targets(BASE, near) == near
    assert core.hit_targets(BASE, near + 1) == near
    assert core.hit_targets(dataclasses.replace(BASE, near_targets=0), 4 * near) == 4 * near


@pytest.mark.parametrize("deflector", ["circle", "off"])
def test_nearest_ships_give_the_full_tests_game(deflector):
    """From the same deal, actions and noise, the game under the nearest-ships test equals the
    game under the full test on every tick: states, damage, outcomes (with hits, team-mates'
    too, and deflections in it)."""
    config = dataclasses.replace(BASE, deflector=deflector)
    full = dataclasses.replace(config, near_targets=0)
    kept = dict(ticks=TICKS, envs=16, per_team=PER_TEAM, fire_share=0.5)
    hits = damage = 0.0
    for (_, near_state, near_out), (_, full_state, full_out) in zip(
        play(config, **kept), play(full, **kept), strict=True
    ):
        for name in ("ships", "flags", "bullets", "bullet_state", "tick"):
            assert torch.equal(getattr(near_state, name), getattr(full_state, name)), name
        for name in ("bullet_damage", "damage_taken", "shot_outcome", "died", "done"):
            assert torch.equal(getattr(near_out, name), getattr(full_out, name)), name
        hits += float((full_out.shot_outcome > 0).sum())
        damage += float(full_out.bullet_damage.sum())
    assert hits > 100 and damage > 0.0
