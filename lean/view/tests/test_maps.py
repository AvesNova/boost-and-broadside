"""The match description and the saved maps (lean.view.match.MatchSettings, lean.view.maps)."""

import dataclasses
import json

import pytest
import torch

from lean.game import core
from lean.view.maps import DEFAULT, PLACES, Map, Maps, from_json, to_json
from lean.view.match import MAP_SETTINGS, SPAWN_RULES, Match, MatchSettings


def a_map(name: str = "big-sky", place: str = "user") -> Map:
    """A map that differs from the game's own in a float, a count, a rule and the fleets."""
    own = core.GameConfig()
    other_rule = next(rule for rule in SPAWN_RULES if rule != own.spawn)
    game = {
        "arena_radius": 1.5 * own.arena_radius,
        "field_count": own.field_count // 2,
        "spawn": other_rule,
        "lineup": own.lineup,
    }
    return Map(name, (2, 3), game, place)


def stores(tmp_path) -> Maps:
    return Maps(tmp_path / "user", tmp_path / "project")


def test_every_map_setting_is_a_game_setting():
    """Catches a map setting the game renamed or dropped: MatchSettings would fail on it only
    when a map used it."""
    names = {field.name for field in dataclasses.fields(core.GameConfig)}
    assert set(MAP_SETTINGS) <= names and len(set(MAP_SETTINGS)) == len(MAP_SETTINGS)


def test_a_match_plays_the_games_own_config_with_its_maps_settings():
    """The game a match plays is GameConfig() with the map's fields and no other change."""
    own, played = core.GameConfig(), a_map().match(seed=3).game_config()
    for field in dataclasses.fields(core.GameConfig):
        expected = a_map().game.get(field.name, getattr(own, field.name))
        assert getattr(played, field.name) == expected, field.name
    assert MatchSettings().game_config() == own == DEFAULT.match().game_config()


def test_the_deal_follows_the_map():
    """The map reaches the game: the match's deal is the game's own deal of the map's config
    and fleets at the match's seed, and not the default map's."""
    game_map = a_map()
    settings = game_map.match(seed=5)
    state = Match(settings).state
    sizes = torch.tensor([list(game_map.ships_per_team)])
    generator = torch.Generator().manual_seed(settings.seed)
    dealt = core.deal(settings.game_config(), 1, int(sizes.sum()), sizes, generator, "cpu")
    assert torch.equal(state.ships, dealt.ships) and torch.equal(state.fields, dealt.fields)
    assert int((state.team == 1).sum()) == game_map.ships_per_team[1]
    own = Match(MatchSettings(game_map.ships_per_team, settings.seed)).state
    assert state.fields.shape != own.fields.shape or not torch.equal(state.fields, own.fields)


@pytest.mark.parametrize(
    "game",
    [
        {"tick_length": 0.05},  # the game's own, not a map's
        {"arena_radius": "wide"},
        {"field_count": 2.5},
        {"fog": 1},
        {"spawn": "corners"},
        {"lineup": ["no-such-ship"]},
        {"lineup": []},
    ],
)
def test_a_setting_no_map_sets_or_of_another_type_is_refused(game):
    with pytest.raises(ValueError):
        MatchSettings(game=game)


def test_fleets_are_two_teams_of_at_least_one_ship():
    for sizes in ((0, 4), (4,), (2, 2, 2)):
        with pytest.raises(ValueError):
            MatchSettings(ships_per_team=sizes)


def test_a_map_is_its_match_without_the_seed_and_the_agents():
    settings = a_map().match(seed=7, agents=("scripted", "net:RUN/rl.pt:ema"))
    assert Map.of_match("big-sky", settings) == a_map()
    assert (settings.seed, settings.agents[1]) == (7, "net:RUN/rl.pt:ema")


def test_a_saved_map_reads_back_as_it_was_written(tmp_path):
    """Through JSON a lineup is a list and a whole radius may come back an int: the read map
    is the saved one all the same."""
    maps = stores(tmp_path)
    game_map = dataclasses.replace(a_map(), game={**a_map().game, "arena_radius": 5000.0})
    path = maps.save(game_map)
    assert maps.find("big-sky") == game_map == from_json("big-sky", to_json(game_map), "user")
    data = json.loads(path.read_text())
    assert set(data) == {"ships_per_team", "game"} and data["game"]["lineup"] == list(
        game_map.game["lineup"]
    )
    data["game"]["arena_radius"] = 5000  # as a hand edit would write it
    path.write_text(json.dumps(data))
    assert maps.find("big-sky") == game_map
    assert isinstance(maps.find("big-sky").game["arena_radius"], float)


def test_names_are_unique_over_both_places_and_the_games_own_is_reserved(tmp_path):
    maps = stores(tmp_path)
    maps.save(a_map())
    with pytest.raises(ValueError, match="saved already"):
        maps.save(a_map(place="project"))
    for name in ("Big Sky", "big_sky", "", DEFAULT.name):
        with pytest.raises(ValueError):
            maps.save(a_map(name))
    assert maps.names() == [DEFAULT.name, "big-sky"] and maps.find(DEFAULT.name) is DEFAULT
    with pytest.raises(ValueError, match="big-sky"):
        maps.find("no-such-map")


def test_an_edited_map_moves_with_its_name_and_its_place(tmp_path):
    maps = stores(tmp_path)
    maps.save(a_map())
    moved = maps.save(a_map("wide-sky", "project"), replacing="big-sky")
    assert moved.parent == maps.directories["project"]
    assert [(m.name, m.place) for m in maps.saved()] == [("wide-sky", "project")]
    maps.rename("wide-sky", "open-sky")
    assert maps.place_of("open-sky") == "project" and maps.place_of("wide-sky") is None
    maps.delete("open-sky")
    assert maps.saved() == [] and all(maps.place_of("open-sky") is None for _ in PLACES)
    with pytest.raises(ValueError):
        maps.rename(DEFAULT.name, "mine")


def test_a_file_that_does_not_read_is_left_out_and_named(tmp_path):
    maps = stores(tmp_path)
    maps.save(a_map())
    directory = maps.directories["user"]
    (directory / "broken.json").write_text("{")
    (directory / "extra.json").write_text(json.dumps({"ships_per_team": [1, 1], "mode": "x"}))
    (directory / "typed.json").write_text(json.dumps({"ships_per_team": [1, 1.5]}))
    assert [game_map.name for game_map in maps.saved()] == ["big-sky"]
    problems = maps.problems()
    assert len(problems) == 3 and all(str(directory) in problem for problem in problems)
