"""The command line's match: `Options.settings` is the named map with the flags over it."""

import dataclasses

import pytest

from lean.game import core
from lean.view.maps import DEFAULT, Map, Maps
from lean.view.match import SCRIPTED, TEMPERATURE_RANGE, MatchSettings

pytest.importorskip("moderngl")
tyro = pytest.importorskip("tyro")

from lean.view.play.app import Options  # noqa: E402

NETWORK = "net:RUN/checkpoints/rl.pt:ema"


def stores(tmp_path) -> Maps:
    maps = Maps(tmp_path / "user", tmp_path / "project")
    own = core.GameConfig()
    maps.save(Map("big-sky", (2, 3), {"arena_radius": 1.5 * own.arena_radius, "field_count": 4}))
    return maps


def parsed(*arguments: str) -> Options:
    return tyro.cli(Options, args=list(arguments))


def test_no_flag_gives_the_games_own_map(tmp_path):
    assert parsed().settings(stores(tmp_path)) == DEFAULT.match() == MatchSettings()


def test_the_smoke_checks_flags_parse_to_a_four_against_four(tmp_path):
    """The flags CI runs the offscreen check with (.github/workflows/ci.yml)."""
    frames = tmp_path / "frames"
    flags = ("--ships-per-team", "4", "--seed", "0", "--offscreen", str(frames), "--frames", "30")
    options = parsed(*flags)
    assert options.settings(stores(tmp_path)) == MatchSettings((4, 4), 0)
    assert (options.offscreen, options.frames) == (frames, 30)


def test_the_temperature_flags_are_the_network_sides_sampling_temperatures(tmp_path):
    low, high = TEMPERATURE_RANGE
    maps = stores(tmp_path)
    flags = ("--agent0", NETWORK, "--agent1", NETWORK)
    assert parsed(*flags).settings(maps).temperatures == MatchSettings().temperatures
    options = parsed(*flags, "--temperature0", str(low), "--temperature1", str(high))
    assert options.settings(maps).temperatures == (low, high)
    with pytest.raises(ValueError, match="temperature"):
        parsed(*flags, "--temperature0", str(high + 1.0)).settings(maps)


def test_the_fly_flag_names_the_ship_flown_from_the_deal():
    assert parsed().fly is None
    assert parsed("--fly", "3").fly == 3


def test_one_size_is_both_teams_and_two_are_each_teams(tmp_path):
    maps = stores(tmp_path)
    assert parsed("--ships-per-team", "3").settings(maps).ships_per_team == (3, 3)
    assert parsed("--ships-per-team", "2", "5").settings(maps).ships_per_team == (2, 5)
    with pytest.raises(ValueError):
        parsed("--ships-per-team", "1", "2", "3").settings(maps)
    with pytest.raises(ValueError):
        parsed("--ships-per-team", "0").settings(maps)


def test_a_named_map_gives_its_fleets_and_settings_and_the_flags_go_over_them(tmp_path):
    maps = stores(tmp_path)
    game_map = maps.find("big-sky")
    assert parsed("--map", "big-sky", "--seed", "7").settings(maps) == game_map.match(seed=7)
    flags = ("--map", "big-sky", "--fields", "0", "--no-tracking", "--ships-per-team", "1")
    settings = parsed(*flags, "--agent1", NETWORK).settings(maps)
    game = {**game_map.game, "field_count": 0, "fog_tracking": False}
    assert settings == MatchSettings((1, 1), 0, (SCRIPTED, NETWORK), game)
    assert parsed("--map", "big-sky", "--tracking").settings(maps) == game_map.match()
    with pytest.raises(ValueError, match="big-sky"):
        parsed("--map", "no-such-map").settings(maps)


def test_a_bad_agent_is_refused_before_a_match_starts(tmp_path):
    for spec in ("imugi", "net:", "net:RUN/rl.pt:ema,live"):
        with pytest.raises(ValueError):
            dataclasses.replace(Options(), agent0=spec).settings(stores(tmp_path))
