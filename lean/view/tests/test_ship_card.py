"""A match description's ship card (`MatchSettings.card`): what it takes, where it is saved
(JSON, a map's file, a replay's meta) and how a match deals and plays it (`match.place`,
`Match.close`, `record`)."""

import dataclasses
import json

import numpy as np
import pytest
import torch

from lean import game
from lean.game import card, core, tuning
from lean.model import draw_position_offset
from lean.view import match as matches
from lean.view import replays
from lean.view.maps import Map, Maps, from_json, to_json
from lean.view.match import (
    FIXED_CARD_FIELDS,
    LATER_ENTRIES,
    SCRIPTED,
    SETTINGS_ENTRIES,
    Match,
    MatchSettings,
    card_differences,
    map_card,
    record,
    settings_from_json,
    settings_to_json,
    tuned_values,
)
from lean.view.play.interface.map_form import MapForm, card_line

TYPE = card.TYPE_NAMES[0]
FIELD = "max_shield"  # a card field the deal shows at once: every ship starts with a full shield
OTHER = "hit_damage"


def own_row() -> dict:
    """The game's own card row of TYPE."""
    return matches.own_row(TYPE)


def tuned(factor: float = 1.5) -> dict:
    """A card that differs from the game's own in FIELD, by `factor`."""
    return {TYPE: {FIELD: factor * own_row()[FIELD]}}


def short(**changes) -> MatchSettings:
    """A match that is over soon: one ship a side, no fields, a sixteenth of the arena and
    the boundary closing sixteen times as fast."""
    own = core.GameConfig()
    settings = {
        "field_count": 0,
        "arena_radius": own.arena_radius / 16,
        "zone_shrink_speed": 16 * own.zone_shrink_speed,
    }
    return MatchSettings((1, 1), 0, game=settings, **changes)


def test_a_card_is_card_fields_by_ship_type_and_nothing_else():
    own = own_row()
    assert map_card({}) == {} == MatchSettings().card
    assert map_card({TYPE: {}}) == {}  # a type that changes nothing is left out
    whole = map_card({TYPE: {FIELD: 3}})  # a whole number stands for a float
    assert whole == {TYPE: {FIELD: 3.0}} and type(whole[TYPE][FIELD]) is float
    assert tuned_values({TYPE: {FIELD: 1.0, OTHER: 2.0}}) == 2
    refused = (
        ["a", "list"],
        {"no-such-type": {FIELD: 1.0}},
        {TYPE: [FIELD]},
        {TYPE: {"no_such_field": 1.0}},
        {TYPE: {FIELD: "1"}},
        {TYPE: {FIELD: True}},
        {TYPE: {FIELD: float("nan")}},
        {TYPE: {FIELD: float("inf")}},
        *({TYPE: {name: own[name]}} for name in FIXED_CARD_FIELDS),
    )
    for bad in refused:
        with pytest.raises(ValueError):
            map_card(bad)
        with pytest.raises(ValueError):
            MatchSettings(card=bad)


def test_the_bullets_life_is_the_one_field_the_game_refuses_to_change():
    """`FIXED_CARD_FIELDS` is what the game's constants refuse (core._per_type): a row with
    another bullet life does not build, and a row with any other field doubled does not fail
    for that field's name."""
    row = {**own_row(), "bullet_life": 2.0 * own_row()["bullet_life"]}
    with tuning.flying(row), pytest.raises(ValueError, match="bullet life"):
        core.per_type_constants(core.GameConfig(), torch.tensor([0]))
    assert FIXED_CARD_FIELDS == ("bullet_life",)
    assert set(FIXED_CARD_FIELDS) < set(card.CARD_FIELDS)


def test_a_cards_row_is_the_games_own_with_the_differences_and_back():
    settings = MatchSettings(card=tuned())
    row = settings.card_row(TYPE)
    assert row == {**own_row(), **tuned()[TYPE]} and set(row) == set(card.CARD_FIELDS)
    assert MatchSettings().card_row(TYPE) == own_row()
    assert card_differences(TYPE, row) == tuned()[TYPE]
    assert card_differences(TYPE, own_row()) == {}
    near = {**own_row(), OTHER: own_row()[OTHER] * (1.0 + 0.1 * matches.SAME)}
    assert card_differences(TYPE, near) == {}  # a rounding error away is the game's own


def test_a_description_with_a_card_comes_back_from_json_a_map_file_and_a_replays_meta(tmp_path):
    settings = short(card=tuned())
    data = settings_to_json(settings)
    assert set(data) == set(SETTINGS_ENTRIES) | set(LATER_ENTRIES)
    assert settings_from_json(json.loads(json.dumps(data))) == settings
    before = {name: value for name, value in data.items() if name not in LATER_ENTRIES}
    assert settings_from_json(before) == dataclasses.replace(settings, card={})  # written before
    with pytest.raises(ValueError):
        settings_from_json(data | {"card": {TYPE: {"no_such_field": 1.0}}})

    game_map = Map.of_match("tuned-sky", settings)
    assert game_map.card == settings.card and game_map.match().card == settings.card
    assert to_json(game_map)["card"] == tuned() and "card" not in to_json(Map("plain"))
    assert from_json("tuned-sky", json.loads(json.dumps(to_json(game_map))), "user") == game_map
    assert from_json("plain", {"ships_per_team": [4, 4], "game": {}}, "user").card == {}
    maps = Maps(tmp_path / "user", tmp_path / "project")
    maps.save(game_map)
    assert maps.find("tuned-sky").card == tuned()
    form = MapForm.of(game_map)  # the map form carries the card it has no row for
    assert form.match().card == tuned() == form.map("again").card
    assert str(tuned_values(tuned())) in card_line(tuned()) and card_line({}) != card_line(tuned())

    live = Match(settings)
    try:
        frames = [live.frame(), live.step()]
    finally:
        live.close()
    path = replays.save(tmp_path / "match.npz", frames, settings)
    assert replays.load(path)[1] == settings


def test_a_dealt_match_flies_its_card_and_leaves_the_games_own_behind():
    own = card.CARD
    live = Match(short(card=tuned()))
    try:
        assert card.CARD[FIELD] == (tuned()[TYPE][FIELD],) and card.CARD is not own
        flown = live.state.constants[FIELD]
        assert float(torch.as_tensor(flown).max()) == pytest.approx(tuned()[TYPE][FIELD])
        assert float(live.state.shield.max()) == pytest.approx(tuned()[TYPE][FIELD])
        assert tuning.row_of(TYPE)[FIELD] == tuned()[TYPE][FIELD] != own_row()[FIELD]
        with pytest.raises(RuntimeError, match="another match"):
            Match(short())  # it would play this match's card
    finally:
        live.close()
    assert card.CARD is own
    plain = Match(short())
    assert float(plain.state.shield.max()) == pytest.approx(own_row()[FIELD])
    plain.close()
    assert card.CARD is own


def test_a_recorded_tuned_match_plays_its_card_to_the_end_and_restores_the_games_own():
    own = card.CARD
    frames, _ = record(short(card=tuned()))
    assert card.CARD is own
    assert frames[-1].result >= 0
    plain, _ = record(short())
    assert len(frames) > len(plain)  # the larger shield outlasts the boundary longer
    with pytest.raises(Exception):  # noqa: B017 (whatever the game raises at the deal)
        record(short(card={TYPE: {"max_lift_coefficient": -1.0}}))
    assert card.CARD is own


def test_a_tuned_card_is_refused_while_the_game_has_more_than_one_ship_type(monkeypatch):
    """lean.game.tuning.flying holds one row; with two types a card would have to guess."""
    monkeypatch.setattr(card, "TYPE_NAMES", (*card.TYPE_NAMES, "another"))
    with pytest.raises(ValueError, match="one ship type"):
        matches.flown_row(tuned())
    own = card.CARD
    with pytest.raises(ValueError, match="one ship type"):
        matches.place(object(), tuned())
    assert card.CARD is own and matches.PLACED.match is None


def test_an_untuned_match_deals_first_and_then_seats_its_network_sides(tmp_path):
    """The generator's draws in the committed order (the deal, then each network side's
    position offset, team 0 first), though the policies are now loaded before the deal."""
    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = tmp_path / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    spec = f"net:{path}:ema"
    settings = MatchSettings((2, 2), 4, (spec, spec), {"field_count": 0})
    live = Match(settings)
    generator = torch.Generator().manual_seed(settings.seed)
    sizes = torch.tensor([list(settings.ships_per_team)])
    dealt = game.deal(settings.game_config(), 1, int(sizes.sum()), sizes, generator, "cpu")
    offsets = [draw_position_offset(side.config, 1, generator, "cpu") for side in live.sides]
    assert torch.equal(live.state.ships, dealt.ships)
    assert all(torch.equal(side.offset, offset) for side, offset in zip(live.sides, offsets))
    assert torch.equal(live.generator.get_state(), generator.get_state())
    assert matches.PLACED.match is None and settings.agents != (SCRIPTED, SCRIPTED)
    assert np.isfinite(live.step().ships.x).all()


def test_a_policy_is_loaded_under_the_games_own_card_at_the_deal_and_when_a_side_joins(
    tmp_path, monkeypatch
):
    """A state critic's scales are read from the process's card when the first policy is
    built and kept (lean.model.state_critic.lineup_scales): no policy is built under a
    tuned card."""
    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = tmp_path / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    spec = f"net:{path}:ema"
    own, load_side, seen = card.CARD, matches.load_side, []

    def watched(spec: str) -> tuple:
        seen.append(card.CARD is own)
        return load_side(spec)

    monkeypatch.setattr(matches, "load_side", watched)
    live = Match(short(card=tuned(), agents=(spec, SCRIPTED)))
    try:
        assert seen == [True] and card.CARD is not own  # loaded first, then the card
        loaded = live.load((spec, spec))
        assert seen == [True, True] and set(loaded) == {1}
        assert card.CARD[FIELD] == (tuned()[TYPE][FIELD],)  # and the tuned card is back
        live.change(dataclasses.replace(live.settings, agents=(spec, spec)), loaded, None)
        assert np.isfinite(live.step().ships.x).all()
    finally:
        live.close()
    assert card.CARD is own
