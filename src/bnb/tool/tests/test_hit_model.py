"""The hit test (bnb.tool.hit_model) reads the step: with no turn its effective radius is the
graze's closed form, with the deflector circle its hit width is the game's (core.hit_widths),
and the row it is given is the ship that flies, all from the code's own numbers."""

import math
import threading

import numpy as np
import pytest
import torch

from bnb.game import card, core, tuning
from bnb.tool import hit_model

torch.set_num_threads(1)
ROW = tuning.row_of(card.TYPE_NAMES[0])
OFF, CIRCLE = card.DEFLECTOR_PRESETS["off"], card.DEFLECTOR_PRESETS["circle"]


def at(aspect: int) -> int:
    return hit_model.ASPECTS_DEG.index(aspect)


def test_no_turn_is_the_graze_closed_form_of_the_row_it_is_given():
    """A smoothstep from the core to the hit radius integrates to the core plus half the band,
    from astern and from the side, with the deflector's turn off (within 0.3 m: a pass near
    the band's edge is hit one tick later, its bullet slowed by one more tick of drag)."""
    for row in (ROW, ROW | {"hit_radius": 16.0, "core_radius": 9.0}):
        bench = hit_model.measure(row, OFF)
        expected = 0.5 * (row["hit_radius"] + row["core_radius"])
        assert bench.reached.all()
        for aspect in (90, 180):
            measured = hit_model.effective_radius(bench)[at(aspect)]
            assert np.allclose(measured, expected, atol=0.3), (row["hit_radius"], aspect)
    assert ROW == tuning.row_of(card.TYPE_NAMES[0])  # the process's card is back


def test_the_circle_hit_width_is_the_games_and_the_nose_armour_holds():
    """With the circle the band of damaging offsets equals core.hit_widths beyond the nose
    armour, from the side and astern (a still ship there; the target's move at cruise shifts it
    by a few tenths of a metre); head-on, inside the armour's inner angle, no offset does
    damage, so nothing kills."""
    bench = hit_model.measure(ROW, CIRCLE)
    width = float(core.hit_widths(torch.tensor([bench.inputs["hit_radius"]]), bench.inputs)[0])
    measured = (bench.damage > 0.0).sum(-1) * hit_model.OFFSET_STEP
    for aspect in (90, 180):
        assert (np.abs(measured[at(aspect)] - width) < 0.6).all(), (aspect, measured, width)
    assert (measured[at(0)] == 0.0).all()
    assert np.isinf(hit_model.time_to_kill(bench, 10.0)[at(0)]).all()


def test_a_sure_hit_kills_in_the_shields_shots_and_a_worse_aim_hits_less():
    """With no spread and no aim error every bullet from astern is a centred hit: the shield
    over its damage, plus one more, over the fire rate."""
    bench = hit_model.measure(ROW | {"bullet_spread_scale": 0.0}, OFF)
    chance, expected = hit_model.per_bullet(bench, 0.0)
    assert chance[at(180)] == pytest.approx(1.0) and expected[at(180)] == pytest.approx(bench.full)
    shots = bench.max_shield / bench.full + 1.0
    assert hit_model.time_to_kill(bench, 0.0)[at(180)] == pytest.approx(shots / bench.fire_rate)
    assert (hit_model.per_bullet(bench, 30.0)[0][at(180)] < chance[at(180)] - 0.05).any()


def test_a_bullet_that_ends_before_the_range_does_nothing():
    """A slow gun: what is beyond the bullets' life is out of reach, not a weak hit."""
    slow = ROW | {"muzzle_speed": 0.2 * ROW["muzzle_speed"]}
    bench = hit_model.measure(slow, OFF)
    launch = bench.launch_speed
    drag = slow["bullet_drag_scale"] * card.BULLET_DRAG
    reach = math.log1p(drag * launch * slow["bullet_life"]) / drag
    beyond = np.array(hit_model.RANGES) > reach
    assert beyond.any() and not beyond.all()
    assert not bench.reached[:, beyond].any() and (bench.damage[:, beyond] == 0.0).all()
    assert bench.reached[at(90), ~beyond].all()


def test_a_cancelled_measurement_stops_and_leaves_the_card_alone():
    cancel = threading.Event()
    cancel.set()
    before = card.CARD
    with pytest.raises(tuning.SolveCancelled):
        hit_model.measure(ROW | {"hit_radius": 20.0}, cancel=cancel)
    assert card.CARD is before
