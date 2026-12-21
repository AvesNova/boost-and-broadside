"""The New match page's draft, the Maps page and the map form they share, without a frame:
their logic on a stand-in session (the saved maps in a temporary directory)."""

import dataclasses

import pytest

from lean.game import card, core
from lean.view.maps import DEFAULT, PLACES, Map, Maps
from lean.view.match import (
    MAP_SETTINGS,
    OWN_TEMPERATURE,
    SCRIPTED,
    SPAWN_RULES,
    TEMPERATURE_RANGE,
    MatchSettings,
)

pytest.importorskip("imgui_bundle")

from lean.view.play.interface import agents, map_form, menus  # noqa: E402
from lean.view.play.interface.map_editor import THIS_MATCH, MapEditor  # noqa: E402
from lean.view.play.interface.map_form import MapForm  # noqa: E402

NETWORK = "net:RUN/checkpoints/rl.pt:ema"


class StandIn:
    """What the pages use of a session: the maps, the settings, `new_match` (which records
    the match, or refuses it with a notice) and the notice."""

    def __init__(self, maps: Maps, settings: MatchSettings, refuses: str = "") -> None:
        self.maps, self.settings, self.refuses = maps, settings, refuses
        self.notice = ""
        self.started: list[MatchSettings] = []

    def new_match(self, settings: MatchSettings) -> bool:
        if self.refuses:
            self.notice = self.refuses
            return False
        self.started.append(settings)
        self.settings = settings
        return True


def a_map(name: str = "big-sky", place: str = PLACES[0]) -> Map:
    """A map that differs from the game's own in a float, a count, a switch and the fleets."""
    own = core.GameConfig()
    game = {
        "arena_radius": 1.5 * own.arena_radius,
        "field_count": own.field_count // 2,
        "fog_tracking": not own.fog_tracking,
    }
    return Map(name, (2, 3), game, place)


def stores(tmp_path) -> Maps:
    return Maps(tmp_path / "user", tmp_path / "project")


def session(tmp_path, settings: MatchSettings | None = None, refuses: str = "") -> StandIn:
    maps = stores(tmp_path)
    maps.save(a_map())
    return StandIn(maps, MatchSettings(seed=3) if settings is None else settings, refuses)


# The generated rows and the form ----------------------------------------------------------


def test_every_map_setting_has_a_row_and_a_value_in_the_form():
    """A setting added to MAP_SETTINGS cannot be forgotten: the rows and the form's values are
    made from it."""
    assert [row.name for row in map_form.ROWS] == list(MAP_SETTINGS)
    assert list(MapForm.of(DEFAULT).values) == list(MAP_SETTINGS)
    assert all(row.label and row.kind for row in map_form.ROWS)


def test_a_rows_widget_follows_the_type_of_the_games_value():
    own = core.GameConfig()
    kinds = {row.name: row.kind for row in map_form.ROWS}
    for name in MAP_SETTINGS:
        expected = map_form.KINDS[type(getattr(own, name))]
        if expected == "choice" and name not in map_form.CHOICES:
            expected = "text"
        assert kinds[name] == expected, name
    assert kinds["spawn"] == "choice" and map_form.CHOICES["spawn"] == SPAWN_RULES
    assert set(map_form.HELP) <= set(MAP_SETTINGS)


def test_a_form_reads_back_as_its_map_and_holds_only_what_differs():
    game_map = a_map()
    form = MapForm.of(game_map)
    assert form.map(game_map.name, game_map.place) == game_map
    assert MapForm.of(DEFAULT).game() == {}
    own = core.GameConfig()
    form.values["arena_radius"] = own.arena_radius  # back to the game's own: no longer set
    assert "arena_radius" not in form.game()
    assert form.match(7, (SCRIPTED, NETWORK)) == MatchSettings(
        game_map.ships_per_team, 7, (SCRIPTED, NETWORK), form.game()
    )


# The New match draft ----------------------------------------------------------------------


def test_a_draft_of_a_match_reads_back_as_that_match(tmp_path):
    maps = session(tmp_path).maps
    for settings in (MatchSettings(), a_map().match(seed=5, agents=(NETWORK, SCRIPTED))):
        assert menus.Draft.of(settings, maps).settings() == settings
    assert menus.Draft.of(MatchSettings(), maps).map == DEFAULT.name
    assert menus.Draft.of(a_map().match(), maps).map == a_map().name


def test_choosing_a_saved_map_loads_its_fleets_and_settings(tmp_path):
    maps = session(tmp_path).maps
    draft = menus.Draft.of(MatchSettings(seed=3, agents=(SCRIPTED, NETWORK)), maps)
    draft.choose_map(a_map().name, maps)
    assert draft.settings() == a_map().match(seed=3, agents=(SCRIPTED, NETWORK))
    assert draft.map == a_map().name
    draft.form.ships_per_team[0] += 1  # edited away from the map: none is shown chosen
    assert draft.map is None
    with pytest.raises(ValueError):
        draft.choose_map("no-such-map", maps)


def test_the_drafts_match_is_its_form_its_seed_and_its_agents(tmp_path):
    own = core.GameConfig()
    draft = menus.Draft.of(MatchSettings(), session(tmp_path).maps)
    draft.form.ships_per_team[:] = [2, 3]
    draft.form.values["field_count"] = 0
    draft.form.values["fog"] = not own.fog
    draft.form.values["spawn"] = next(rule for rule in SPAWN_RULES if rule != own.spawn)
    draft.form.values["lineup"] = [card.TYPE_NAMES[0], card.TYPE_NAMES[-1]]
    draft.seed = 11
    draft.agents[1] = f"  {NETWORK} "  # as typed: the blanks around it are not the spec's
    game = {name: draft.form.values[name] for name in ("field_count", "fog", "spawn")}
    game["lineup"] = (card.TYPE_NAMES[0], card.TYPE_NAMES[-1])
    assert draft.settings() == MatchSettings((2, 3), 11, (SCRIPTED, NETWORK), game)


def test_the_drafts_temperatures_are_the_matchs_and_stay_over_a_map_and_the_maps_page(tmp_path):
    """A network side's sampling temperature is the draft's to edit; choosing a map, the Maps
    page's Play and the map form's match keep the temperatures they are given."""
    cold = 0.5 * (TEMPERATURE_RANGE[0] + OWN_TEMPERATURE)
    played = MatchSettings(seed=3, agents=(SCRIPTED, NETWORK), temperatures=(OWN_TEMPERATURE, cold))
    shell = session(tmp_path, played)
    draft = menus.Draft.of(played, shell.maps)
    assert draft.temperatures == list(played.temperatures) and draft.settings() == played
    draft.choose_map(a_map().name, shell.maps)
    assert draft.settings().temperatures == played.temperatures
    draft.temperatures[1] = TEMPERATURE_RANGE[1]
    assert draft.settings().temperatures == (OWN_TEMPERATURE, TEMPERATURE_RANGE[1])
    draft.temperatures[1] = TEMPERATURE_RANGE[1] + 1.0  # no description takes it
    with pytest.raises(ValueError, match="temperature"):
        draft.settings()
    editor = MapEditor(shell)
    editor.open()
    editor.play()
    assert shell.started == [played]
    form = MapForm.of(a_map())
    assert form.match(7, played.agents, played.temperatures).temperatures == played.temperatures
    assert form.match(7, played.agents).temperatures == MatchSettings().temperatures


def test_the_agent_dropdown_keeps_a_typed_network_spec():
    assert agents.agent_kind(SCRIPTED) == SCRIPTED and agents.agent_kind(NETWORK) == agents.NETWORK
    assert agents.agent_of_kind(agents.NETWORK, NETWORK) == NETWORK
    assert agents.agent_of_kind(SCRIPTED, NETWORK) == SCRIPTED
    started = agents.agent_of_kind(agents.NETWORK, SCRIPTED)
    assert agents.agent_kind(started) == agents.NETWORK
    with pytest.raises(ValueError):  # a network chosen and no checkpoint typed yet
        MatchSettings(agents=(SCRIPTED, started))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda draft: draft.agents.__setitem__(1, "net:"),
        lambda draft: draft.agents.__setitem__(0, "imugi"),
        lambda draft: draft.agents.__setitem__(0, "net:RUN/rl.pt:ema,live"),
        lambda draft: draft.agents.__setitem__(0, "net:RUN/rl.pt:nearest=4"),
        lambda draft: draft.form.ships_per_team.__setitem__(0, 0),
        lambda draft: draft.form.values.__setitem__("lineup", []),
        lambda draft: draft.form.values.__setitem__("spawn", "corners"),
    ],
)
def test_a_bad_agent_or_setting_shows_as_the_pages_message(tmp_path, spoil):
    shell = session(tmp_path)
    menu = menus.Menu(shell)
    menu.draft = menus.Draft.of(shell.settings, shell.maps)
    spoil(menu.draft)
    assert menu.start_match() is False
    assert menu.message and shell.started == []


def test_start_plays_the_draft_and_a_refused_match_shows_the_sessions_notice(tmp_path):
    shell = session(tmp_path)
    menu = menus.Menu(shell)
    menu.draft = menus.Draft.of(shell.settings, shell.maps)
    menu.choose_map(a_map().name)
    assert menu.start_match() is True and menu.message == ""
    assert shell.started == [a_map().match(seed=shell.started[0].seed)]
    refusing = StandIn(shell.maps, shell.settings, refuses="the match did not start")
    menu = menus.Menu(refusing)
    menu.draft = menus.Draft.of(refusing.settings, refusing.maps)
    assert menu.start_match() is False and menu.message == refusing.refuses
    menu.choose_map("no-such-map")  # a map that does not read: said, not raised
    assert "no-such-map" in menu.message


# The Maps page ----------------------------------------------------------------------------


def test_the_maps_page_starts_from_this_match_and_from_a_map_by_name(tmp_path):
    shell = session(tmp_path, a_map("other").match(seed=4))
    editor = MapEditor(shell)
    editor.open()
    assert editor.chosen == THIS_MATCH and not editor.chosen_saved and editor.name == ""
    assert editor.form == MapForm.of(shell.settings)
    editor.choose(a_map().name)
    assert editor.chosen_saved and (editor.name, editor.place) == (a_map().name, a_map().place)
    assert editor.form.map(editor.name, editor.place) == a_map()
    editor.choose(DEFAULT.name)  # the game's own: a form to save under another name
    assert not editor.chosen_saved and editor.name == "" and editor.form.game() == {}


def test_the_maps_page_saves_renames_plays_and_deletes_a_map(tmp_path):
    shell = session(tmp_path)
    maps, editor = shell.maps, MapEditor(shell)
    editor.open()
    own = core.GameConfig()
    editor.form.values["arena_radius"] = 2.0 * own.arena_radius
    editor.form.ships_per_team[:] = [1, 2]
    editor.name, editor.place = "wide-sky", PLACES[1]
    editor.save()
    saved = Map("wide-sky", (1, 2), {"arena_radius": 2.0 * own.arena_radius}, PLACES[1])
    assert maps.find("wide-sky") == saved and editor.chosen == "wide-sky" and editor.chosen_saved
    editor.form.values["field_count"] = own.field_count + 2  # edit the saved map, in place
    editor.place = PLACES[0]
    editor.save()
    edited = dataclasses.replace(
        saved, game={**saved.game, "field_count": own.field_count + 2}, place=PLACES[0]
    )
    assert maps.find("wide-sky") == edited and maps.place_of("wide-sky") == PLACES[0]
    editor.name = "open-sky"
    editor.rename()
    assert maps.names() == [DEFAULT.name, a_map().name, "open-sky"] and editor.chosen == "open-sky"
    editor.play()
    current = MatchSettings(seed=3)
    assert shell.started == [edited.match(current.seed, current.agents)]
    editor.delete()
    assert maps.names() == [DEFAULT.name, a_map().name] and editor.chosen == THIS_MATCH
    assert editor.form.map("open-sky") == edited.renamed("open-sky")  # the form stays


def test_what_the_maps_page_cannot_do_shows_as_its_message(tmp_path):
    shell = session(tmp_path, refuses="the match did not start")
    maps, editor = shell.maps, MapEditor(shell)
    editor.open()
    for name in ("Big Sky", "", DEFAULT.name, a_map().name):  # bad, reserved, taken
        editor.name = name
        editor.save()
        assert editor.message and maps.names() == [DEFAULT.name, a_map().name], name
    editor.rename()  # this match is no saved map
    assert editor.message
    editor.message = ""
    editor.delete()
    assert editor.message
    editor.message = ""
    editor.play()
    assert editor.message == shell.refuses
    editor.form.ships_per_team[1] = 0
    editor.play()
    assert editor.message != shell.refuses and shell.started == []


def test_the_maps_page_names_the_files_that_do_not_read(tmp_path):
    shell = session(tmp_path)
    broken = shell.maps.directories[PLACES[0]] / "broken.json"
    broken.write_text("{")
    editor = MapEditor(shell)
    editor.open()
    assert str(broken) in editor.message
