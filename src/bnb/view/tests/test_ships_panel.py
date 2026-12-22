"""The Ships panel (bnb.view.play.ships_panel): its rows generated from the solver's "ready"
message, its design solved to the session's ship card, and its drawing in a session.

The fast tests give the panel a hand-made "ready" message and a solver that only records
what it is asked, so no design is solved; the slow ones run the solver process and a session
on an offscreen context."""

import dataclasses
import math
import types

import numpy as np
import pytest

from bnb.game import card
from bnb.tool import hit_model
from bnb.tool.saved import Saved
from bnb.view import match as matches
from bnb.view.match import SCRIPTED, MatchSettings
from bnb.view.play import hit_testing, ships_panel
from bnb.view.play.ships_panel import ShipsPanel, display_factor, row_help, unit_label

KIND = card.TYPE_NAMES[0]
FIELD, OTHER = card.CARD_FIELDS[0], card.CARD_FIELDS[1]  # the fields the hand-made inputs set


def an_input(name: str, sets: str, group: str, value: float, **more) -> dict:
    """A design input as design.inputs gives it, hand-made."""
    row = dict(
        name=name,
        label=name.replace("_", " "),
        unit="",
        kind=None,
        group=group,
        method="closed",
        sets=sets,
        readout=False,
        relative=True,
        source="hand-made",
        value=value,
        reference=value,
        low=0.5 * value,
        high=2.0 * value,
    )
    return row | more


def a_ready() -> dict:
    """A small "ready" message (bnb.tool.worker): two profiles, the first with a read-out
    and an input of a kind with units, and the game's own row a field at 100 each."""
    first = [
        an_input("lift", FIELD, "Wing", 100.0, kind="speed"),
        an_input("load", OTHER, "Wing", 100.0, unit="g", relative=False),
        an_input("reach", "bullet_life", "Guns", 5.0, readout=True),
    ]
    second = [an_input("lift_scale", FIELD, "Wing", 1.0), an_input("load", OTHER, "Wing", 100.0)]
    speed = dict(scale=2.0, time_power=1, label="mph")
    return dict(
        type="ready",
        presets={KIND: dict(profile="first", profiles=dict(first=first, second=second))},
        profiles=dict(first="the first", second="the second"),
        versions=dict(first="a", second="b"),
        rows={KIND: dict.fromkeys(card.CARD_FIELDS, 100.0)},
        units=dict(
            systems=dict(
                game=dict(speed=dict(scale=1.0, time_power=0, label="m/s")),
                real=dict(speed=speed),
            ),
            names=dict(game="Game", real="Real"),
            kinds=["speed"],
            order=("game", "real"),
        ),
        time_factor=2.0,
    )


class Recorder:
    """A solver that answers nothing by itself: `sent` holds the requests, `messages` what
    the next poll hands back."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.messages: list[dict] = [a_ready()]
        self.closed = False

    def send(self, request: dict) -> None:
        self.sent.append(request)

    def poll(self) -> list[dict]:
        messages, self.messages = self.messages, []
        return messages

    def close(self) -> None:
        self.closed = True


def a_session(settings: MatchSettings | None = None) -> types.SimpleNamespace:
    """What the panel reads of a session: its settings, its clock, the loop's settings and
    `retune`, which records the cards it is asked to fly."""
    settings = MatchSettings() if settings is None else settings
    session = types.SimpleNamespace(settings=settings, clock=0.0, retuned=[], aside=None)
    session.loop = types.SimpleNamespace(settings=settings, replaying=False)
    session.retune = lambda tuned: session.retuned.append(tuned) or True
    return session


@pytest.fixture
def panel(tmp_path) -> ShipsPanel:
    """An open panel on a Recorder, before its first update."""
    panel = ShipsPanel(start=Recorder, store=Saved(tmp_path))
    panel.toggle()
    return panel


def solved(panel: ShipsPanel, session, row: dict) -> None:
    """Answer the panel's last request as the solver answers a solve, and let it take it."""
    request = panel.link.sent[-1]
    done = dict(type="done", id=request["id"], row=row, flies={}, warnings=[])
    panel.link.messages.append(done | dict(solve=dict(iterations=3, residual=0.0, condition=1.0)))
    panel.update(session)


def test_the_panel_starts_its_solver_when_first_shown_and_waits_for_ready(panel):
    assert panel.status == "starting" and panel.ready is None
    session = a_session()
    panel.link.messages = []
    panel.update(session)
    assert panel.status == "starting" and panel.link.sent == []
    panel.link.messages = [a_ready()]
    panel.update(session)
    assert panel.status == "ready" and (panel.kind, panel.profile) == (KIND, "first")
    link = panel.link
    panel.toggle()
    panel.toggle()  # shown again: the same solver
    assert panel.link is link and not link.closed
    panel.close()
    assert link.closed and panel.link is None


def test_the_rows_are_the_ready_messages_inputs_that_are_not_read_outs(panel):
    """One row per design input of the profile, in its order; nothing is listed here."""
    panel.update(a_session())
    for profile, inputs in a_ready()["presets"][KIND]["profiles"].items():
        panel.set_profile(profile)
        panel.update(a_session())
        expected = [row["name"] for row in inputs if not row["readout"]]
        assert [row["name"] for row in panel.rows()] == expected == list(panel.values)
        assert [row["name"] for row in panel.inputs()] == [row["name"] for row in inputs]
        assert panel.values == {row["name"]: row["reference"] for row in panel.rows()}
    ready = a_ready()
    ready["presets"][KIND]["profiles"]["first"].append(an_input("new", OTHER, "New", 3.0))
    panel.take(a_session(), ready)  # an input added to the table shows by itself
    assert "new" in panel.values and panel.rows()[-1]["group"] == "New"


def test_a_row_shows_in_the_chosen_units_with_its_source_and_reference():
    ready = a_ready()
    lift, load, reach = ready["presets"][KIND]["profiles"]["first"]
    assert display_factor(ready, lift["kind"], "game") == 1.0
    assert display_factor(ready, lift["kind"], "real") == 2.0 * ready["time_factor"] ** -1
    assert display_factor(ready, load["kind"], "real") == 1.0
    assert (unit_label(ready, lift, "real"), unit_label(ready, load, "real")) == ("mph", "g")
    for row in (lift, load, reach):
        help = row_help(ready, row, "game")
        assert row["label"] in help and row["source"] in help and "reference" in help
    assert "read-out" in row_help(ready, reach, "game")
    assert lift["sets"] in row_help(ready, lift, "game")


def test_a_moved_input_is_solved_and_the_row_becomes_the_sessions_card(panel):
    session = a_session()
    panel.update(session)
    assert panel.link.sent == [] and panel.moved() == {}
    panel.set_value("lift", 150.0)
    panel.update(session)
    (request,) = panel.link.sent
    assert request["type"] == KIND and request["profile"] == "first"
    assert request["values"] == {"lift": 150.0, "load": 100.0} and panel.solving == request["id"]
    assert panel.moved() == {"lift": 150.0}
    own = a_ready()["rows"][KIND]
    solved(panel, session, own | {FIELD: 150.0, OTHER: 100.0 * (1.0 + 0.1 * matches.SAME)})
    assert session.settings.card == {KIND: {FIELD: 150.0}}  # the differences only
    assert panel.solving is None and panel.solve["iterations"] == 3 and session.retuned == []
    assert panel.link.sent == [request]  # its own card: nothing to derive again
    panel.set_live(session, True)
    assert session.retuned == [{KIND: {FIELD: 150.0}}]  # as it is here, from the tick on screen
    panel.set_value("lift", 120.0)
    panel.update(session)
    solved(panel, session, own | {FIELD: 120.0})
    assert session.retuned[-1] == {KIND: {FIELD: 120.0}} == session.settings.card
    panel.reset(session)
    assert session.settings.card == {} == session.retuned[-1]
    assert panel.values == panel.reference() and panel.moved() == {}
    panel.set_value("lift", 130.0)
    panel.update(session)
    solved(panel, session, own | {FIELD: None})  # a row with a field that is no number
    assert session.settings.card == {} and "card" in panel.failure["message"]


def test_a_drag_asks_at_most_one_solve_an_interval_and_takes_the_rows_in_order(panel):
    session = a_session()
    panel.update(session)
    panel.set_value("lift", 110.0)
    panel.update(session)
    first = panel.link.sent[-1]
    panel.set_value("lift", 120.0)
    panel.update(session)  # the first still runs and is young: the second waits
    assert panel.link.sent == [first] and panel.waiting
    session.clock += ships_panel.SOLVE_INTERVAL
    panel.update(session)
    second = panel.link.sent[-1]
    assert second["values"]["lift"] == 120.0 and panel.solving == second["id"] != first["id"]
    own = a_ready()["rows"][KIND]
    done = dict(type="done", flies={}, warnings=[], solve={})
    panel.link.messages = [done | dict(id=first["id"], row=own | {FIELD: 110.0})]
    panel.update(session)  # the first row plays while the second is solved
    assert session.settings.card == {KIND: {FIELD: 110.0}} and panel.solving == second["id"]
    failure = dict(reason="time", message="no solution", unmet=[], nearest=True)
    panel.link.messages = [dict(type="failed", id=second["id"], failure=failure)]
    panel.update(session)
    assert panel.failure == failure and panel.solving is None
    assert session.settings.card == {KIND: {FIELD: 110.0}}  # a failed design changes nothing
    panel.set_value("lift", 130.0)
    panel.update(session)
    third = panel.link.sent[-1]
    panel.reset(session)  # an answer to a solve asked before the reset is of an earlier design
    panel.link.messages = [done | dict(id=third["id"], row=own | {FIELD: 130.0})]
    panel.update(session)
    assert session.settings.card == {} and panel.values == panel.reference()


def test_a_card_set_elsewhere_is_measured_back_into_the_values(panel):
    """A map with a card is chosen: the values are what the card's row flies."""
    session = a_session()
    panel.update(session)
    session.settings = MatchSettings(card={KIND: {FIELD: 180.0}})
    panel.update(session)
    (request,) = panel.link.sent
    assert request["measure"] == a_ready()["rows"][KIND] | {FIELD: 180.0}
    assert request["profile"] == "first"
    measured = dict(lift=180.0, load=100.0, reach=7.0)
    panel.link.messages = [dict(type="done", id=request["id"], values=measured)]
    panel.update(session)
    assert panel.values == {"lift": 180.0, "load": 100.0} and panel.flies["reach"] == 7.0
    assert panel.link.sent == [request]  # once, and no solve: the card is the truth
    session.settings = MatchSettings()  # the game's own again: no solver needed
    panel.update(session)
    assert panel.values == panel.reference() and panel.link.sent == [request]


def test_a_design_is_saved_and_loaded_through_the_solver_and_the_store(panel):
    session = a_session()
    panel.update(session)
    panel.set_value("lift", 150.0)
    panel.update(session)
    own = a_ready()["rows"][KIND]
    solved(panel, session, own | {FIELD: 150.0})
    panel.name = "  "
    panel.save()
    assert "name" in panel.message and len(panel.link.sent) == 1
    panel.name = "faster"
    panel.save()
    request = panel.link.sent[-1]
    assert request["record"] == "faster" and request["state"]["values"] == {"lift": 150.0}
    assert request["state"]["preset"] == KIND and request["state"]["profile"] == "first"
    record = dict(name="faster", state=request["state"], profile="first", row=own | {FIELD: 150.0})
    panel.link.messages = [dict(type="done", id=request["id"], record=record)]
    panel.update(session)
    assert panel.store.find("faster") == record and "saved" in panel.message
    panel.reset(session)
    panel.load("faster")
    request = panel.link.sent[-1]
    assert request["load"] == record
    loaded = record | dict(editable=True)
    panel.link.messages = [dict(type="done", id=request["id"], loaded=loaded)]
    panel.update(session)  # its moved inputs, solved again
    assert panel.values["lift"] == 150.0 and panel.link.sent[-1]["values"]["lift"] == 150.0
    fixed = record | dict(editable=False, measured=dict(lift=150.0, load=100.0, reach=None))
    panel.reset(session)
    panel.load("faster")
    asked = len(panel.link.sent)
    panel.link.messages = [dict(type="done", id=panel.link.sent[-1]["id"], loaded=fixed)]
    panel.update(session)  # another table: the stored row as it is, no solve
    assert session.settings.card == {KIND: {FIELD: 150.0}} and len(panel.link.sent) == asked
    assert panel.values == {"lift": 150.0, "load": 100.0}
    panel.load("missing")
    assert "missing" in panel.message and len(panel.link.sent) == asked


def test_a_solver_that_stops_is_said_and_the_next_showing_starts_another(panel):
    session = a_session()
    panel.update(session)
    link = panel.link
    failure = dict(reason="error", message=ships_panel.STOPPED, unmet=[], nearest=False)
    link.messages = [dict(type="failed", id=None, failure=failure)]
    panel.update(session)
    assert panel.status == "stopped" and link.closed and panel.link is None
    assert panel.message == ships_panel.STOPPED
    panel.toggle()
    panel.toggle()
    assert panel.status == "starting" and panel.link is not link


# The Hit test section -----------------------------------------------------------------------


def a_bench(damage: float = 1.0) -> hit_model.Bench:
    """A hand-made measurement: every offset does this damage, and the last range is out of
    reach."""
    by_range = (len(hit_model.ASPECTS_DEG), len(hit_model.RANGES))
    reached = np.ones(by_range, bool)
    reached[:, -1] = False
    offsets = np.arange(-5.0, 5.0, hit_model.OFFSET_STEP)
    full = np.full(len(hit_model.RANGES), 2.0)
    inputs = dict(bullet_spread=0.0)
    return hit_model.Bench(
        inputs, offsets, np.full((*by_range, len(offsets)), damage), full, reached, 1.0, 30.0, 100.0
    )


def test_the_hit_test_measures_while_unfolded_and_a_solve_goes_first(panel):
    session, hits = a_session(), panel.hits
    panel.update(session)
    assert panel.link.sent == []  # folded: nothing is measured
    hits.unfolded = True
    panel.update(session)
    (own,) = panel.link.sent
    assert own["hits"] == a_ready()["rows"][KIND] and own["inputs"] == hit_testing.DEFLECTOR
    panel.update(session)
    assert panel.link.sent == [own]  # one at a time
    panel.link.messages = [dict(type="cancelled", id=own["id"])]
    panel.update(session)  # a solve overtook it: asked again
    again = panel.link.sent[-1]
    assert again["hits"] == own["hits"] and again["id"] != own["id"]
    panel.link.messages = [dict(type="done", id=again["id"], bench=a_bench())]
    panel.update(session)
    assert hits.own is hits.bench is not None and panel.link.sent[-1] is again

    panel.set_value("lift", 150.0)
    panel.update(session)
    assert panel.link.sent[-1]["type"] == KIND  # the solve, and no measurement beside it
    solved(panel, session, a_ready()["rows"][KIND] | {FIELD: 150.0})
    tuned = panel.link.sent[-1]
    assert tuned["hits"][FIELD] == 150.0 and tuned["hits"][OTHER] == 100.0
    panel.link.messages = [dict(type="done", id=tuned["id"], bench=a_bench(0.5))]
    panel.update(session)
    assert hits.bench is not hits.own and hits.measured == hits.design(panel, session)

    hits.deflector["deflector_turn"] = 0.1  # the test's own: no solve, no card
    session.aside = "the match"  # the hit range is on: it flies what is measured
    panel.update(session)
    session.aside = None
    assert session.loop.row == tuned["hits"] and session.loop.hit_model == hits.deflector
    assert panel.link.sent[-1]["inputs"]["deflector_turn"] == 0.1
    assert hit_testing.DEFLECTOR["deflector_turn"] != 0.1
    assert session.settings.card == {KIND: {FIELD: 150.0}}
    failure = dict(reason="error", message="no such ship", unmet=[], nearest=False)
    panel.link.messages = [dict(type="failed", id=panel.link.sent[-1]["id"], failure=failure)]
    count = len(panel.link.sent)
    panel.update(session)
    assert hits.failure == "no such ship" and len(panel.link.sent) == count  # not asked for ever
    panel.reset(session)
    panel.update(session)
    assert panel.link.sent[-1]["hits"] == own["hits"]
    assert panel.link.sent[-1]["inputs"] == hit_testing.DEFLECTOR


def test_the_hit_tests_readings_and_how_they_are_written():
    radius, chance, rate, kill = hit_testing.readings(a_bench(), 1.0)
    assert radius[0, 0] == pytest.approx(0.5 * 10.0 / 2.0)  # 10 m of half the full damage
    assert chance[0, 0] == pytest.approx(1.0) and rate[0, 0] == pytest.approx(30.0)
    assert kill[0, 0] == pytest.approx((100.0 + 1.0) / 30.0)
    assert all(np.isnan(values[:, -1]).all() for values in (radius, chance, rate, kill))
    wrote = [hit_testing.written(value, "{:.2f}") for value in (math.nan, math.inf, 2e3, 1.234)]
    assert wrote == ["-", "never", "never", "1.23"]


# In a session, with the solver process ----------------------------------------------------


@pytest.fixture(scope="module")
def shell(tmp_path_factory):
    pytest.importorskip("moderngl")
    from bnb.view.play import app

    from .test_session import HEIGHT, WIDTH, Shell

    try:
        context = app.offscreen_context()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no EGL context: {error}")
    options = app.Options(width=WIDTH, height=HEIGHT, ships_per_team=(1,), fields=0)
    session = app.Session(options, context, WIDTH, HEIGHT)
    session.ships_panel.store = Saved(tmp_path_factory.mktemp("designs"))
    target = context.framebuffer(color_attachments=[context.texture((WIDTH, HEIGHT), 4)])
    yield Shell(app, session, target, options, session.loop.settings, 2)
    session.close()
    context.release()


def drawn_until(shell, reached, seconds: float = 180.0) -> None:
    """Draw frames until `reached()`; fails after `seconds` of wall time."""
    import time

    began = time.monotonic()
    while not reached():
        assert time.monotonic() - began < seconds, "the panel did not get there"
        shell.draw()
        time.sleep(0.02)


@pytest.mark.slow
def test_the_session_draws_the_panel_starting_then_its_rows_and_restart_plays_the_card(shell):
    from bnb.game import tuning

    from .test_session import answered

    session, panel = shell.session, shell.session.ships_panel
    before = shell.draw(2)
    assert not panel.open and not shell.controls("ships")
    session.toggle_tuning()
    starting = shell.draw(2)
    assert panel.open and panel.status == "starting" and not shell.controls("ships")
    window = panel.window
    assert (starting != before).any() and window.right <= session.renderer.size[0]
    drawn_until(shell, lambda: panel.status == "ready")
    shell.draw(2)
    profile = tuning.REAL_AIRCRAFT[KIND].profile
    expected = {spec.name for spec in tuning.PROFILES[profile].inputs if not spec.readout}
    assert expected <= shell.controls("ships")  # a row per design input, from the table
    assert {"reset", "restart", "live", "save", "load", "profile", "units"} <= shell.controls(
        "ships"
    )
    assert panel.values == panel.reference() and session.settings.card == {}

    folded = shell.draw()
    shell.click("ships/hits")
    drawn_until(shell, lambda: panel.hits.own is not None)
    assert (shell.draw() != folded).any() and "hits" in shell.controls("ships")
    shell.click("ships/hits")
    assert not panel.hits.unfolded

    shield = panel.values["max_shield"]
    panel.set_value("max_shield", 2.0 * shield)
    drawn_until(shell, lambda: session.settings.card != {})
    tuned = session.settings.card
    assert tuned == {KIND: {"max_shield": pytest.approx(2.0 * shield)}}
    assert session.loop.settings.card == {}  # the match on screen plays on as it was dealt
    assert session.restart() and session.loop.settings.card == tuned  # Restart plays it
    answered(session.loop, 3)
    shell.draw(2)
    assert panel.values["max_shield"] == pytest.approx(2.0 * shield)  # its own card: kept
    session.toggle_map_panel()  # the map form carries the card: its line, with Clear
    shell.draw(2)
    assert "card" in shell.controls("map") and session.settings.card == tuned
    session.toggle_map_panel()

    panel.set_live(session, True)  # live: a solved design plays from the tick on screen
    panel.set_value("max_shield", 3.0 * shield)
    drawn_until(shell, lambda: session.loop.settings.card != tuned and not session.loop.awaiting)
    assert session.loop.settings.card == {KIND: {"max_shield": pytest.approx(3.0 * shield)}}
    assert session.settings.card == session.loop.settings.card

    panel.name = "big-shield"
    panel.save()
    drawn_until(shell, lambda: "big-shield" in panel.store.names())
    record = panel.store.find("big-shield")
    assert record["row"]["max_shield"] == pytest.approx(3.0 * shield)
    assert record["state"]["values"] == {"max_shield": pytest.approx(3.0 * shield)}
    panel.reset(session)
    assert session.settings.card == {} and panel.values == panel.reference()
    panel.load("big-shield")
    drawn_until(shell, lambda: session.settings.card != {})
    assert session.settings.card == {KIND: {"max_shield": pytest.approx(3.0 * shield)}}

    session.settings = dataclasses.replace(session.settings, card=tuned)  # set elsewhere
    drawn_until(shell, lambda: panel.values["max_shield"] == pytest.approx(2.0 * shield))
    assert session.settings.agents == (SCRIPTED, SCRIPTED)
    session.toggle_tuning()
    assert not panel.open and panel.link is not None  # closed: the solver stays for next time
