"""The live hit range: the game's step on two ships held in place, its process's requests, the
bullets' paths, and, offscreen (slow), the range opened, dragged and left again in a session."""

import dataclasses
import math

import numpy as np
import pytest

from bnb.contract import BULLET_SLOTS
from bnb.game import card, tuning
from bnb.view import hit_range
from bnb.view.hit_range import HitRange, Pose
from bnb.view.play import range_loop
from bnb.view.play.range_loop import SHOOTER, TARGET, flights

NEAR, HERE = Pose(-150.0, 20.0, 0.0), Pose(0.0, 20.0, 0.0)


@pytest.fixture(scope="module")
def ticks() -> list[tuple]:
    """Sixty ticks (two seconds) of the shooter 150 m astern of the target."""
    ranged = HitRange()
    return [ranged.advance(NEAR, HERE, aim_error=10.0) for _ in range(60)]


def test_the_ships_stay_where_they_are_put_and_the_target_is_shot(ticks):
    frame, reading = ticks[-1]
    ships = frame.ships
    assert (ships.x[SHOOTER], ships.y[SHOOTER]) == (NEAR.x, NEAR.y)
    assert (ships.x[TARGET], ships.y[TARGET], ships.speed[TARGET]) == (HERE.x, HERE.y, 0.0)
    assert ships.alive.all()
    assert reading.shots == sum(frame.ships.fired[SHOOTER] for frame, _ in ticks) >= 59
    assert 0 < reading.hits < reading.shots
    shield = card.CARD["max_shield"][0]
    assert reading.kill_time == pytest.approx(float(shield) / reading.damage)
    assert reading.mean_kill_time > 0.0  # it died, and stands there again
    assert reading.turned[0] > reading.straight[0] > 0.0  # the deflector spreads them
    assert reading.straight[1] == pytest.approx(1e3 * reading.straight[0] / 150.0)


def test_an_input_of_the_hit_model_is_flown():
    ranged = HitRange({"deflector_turn": 0.0, "deflector_radius": 40.0})
    for _ in range(30):
        _, reading = ranged.advance(NEAR, HERE)
    assert reading.deflector_radius == pytest.approx(40.0)
    assert reading.turned == pytest.approx(reading.straight)


def test_a_path_runs_from_the_muzzle_and_bends_on_the_deflectors_circle(ticks):
    frames = [frame for frame, _ in ticks if frame.ships.fired[SHOOTER]]
    ends, reached, ages = flights(frames, frames[-1])
    muzzle = (ends[:, 0] == NEAR.x) & (ends[:, 1] == NEAR.y)
    assert muzzle.sum() == len(frames)  # one path a shot
    assert reached.any() and not reached[muzzle].any()
    assert ages.min() == 0 and ages.max() == len(frames) - 1
    steps = len(frames) * BULLET_SLOTS - BULLET_SLOTS * (BULLET_SLOTS - 1) // 2
    bent = ends[steps:]  # the second leg of a move with a bend in it
    from_target = np.hypot(bent[:, 0] - HERE.x, bent[:, 1] - HERE.y)
    assert len(bent) > 0
    assert from_target == pytest.approx(ticks[-1][1].deflector_radius, abs=0.05)
    assert (ends[:, 2] > ends[:, 0]).all()  # none turns back


class Requests:
    """A connection with requests waiting, and what was answered."""

    def __init__(self, requests: list) -> None:
        self.requests, self.sent = requests, []

    def recv(self):
        return self.requests.pop(0)

    def send(self, answer) -> None:
        self.sent.append(answer)


def test_the_process_starts_anew_for_another_design_and_says_why_one_fails():
    row = tuning.row_of("p51d")
    first = dict(row=row, inputs={}, shooter=NEAR, target=HERE, aim_error=0.0)
    larger = first | {"row": row | {"hit_radius": 15.0}}
    link, kept = Requests([first, first, larger, first | {"inputs": {"no such": 1.0}}]), card.CARD
    hit_range.run(link)
    *played, (kind, message) = link.sent
    assert [answer[0] for answer in played] == ["tick"] * 3 and kind == "failed"
    readings = [reading for _, (_, reading) in played]
    assert [reading.shots for reading in readings] == [0, 1, 0]  # none on the first tick
    assert readings[-1].hit_radius == 15.0 and "no such" in message
    assert card.CARD is kept


@pytest.mark.slow
def test_the_range_is_dragged_beside_a_match_that_waits(monkeypatch):
    pytest.importorskip("moderngl")
    from imgui_bundle import imgui

    from bnb.view.play import app

    from .test_session import HEIGHT, WIDTH, Shell

    try:
        context = app.offscreen_context()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no EGL context: {error}")
    options = app.Options(width=WIDTH, height=HEIGHT, ships_per_team=(1,), fields=0)
    session = app.Session(options, context, WIDTH, HEIGHT)
    target = context.framebuffer(color_attachments=[context.texture((WIDTH, HEIGHT), 4)])
    shell = Shell(app, session, target, options, session.loop.settings, 2)
    match, io = session.loop, imgui.get_io()
    session.select(app.Selection("ship", 1))
    session.camera.zoom(2.0, 100.0, 100.0)
    view, tick = dataclasses.replace(session.camera), match.position

    row = tuning.row_of("p51d")
    session.open_range(row, {}, 0.0, 200.0)
    loop = session.loop
    assert loop is not match and session.selection is None and not session.retune({})
    loop.receive(block=True)

    def drag(ship: int, button: int, x: float, y: float) -> None:
        ships = session.frame.ships
        io.add_mouse_pos_event(*session.camera.pixel(ships.x[ship], ships.y[ship]))
        shell.draw()
        io.add_mouse_button_event(button, True)
        shell.draw()
        io.add_mouse_pos_event(*session.camera.pixel(x, y))
        shell.draw()
        io.add_mouse_button_event(button, False)
        shell.draw()

    centre = session.camera.centre_x, session.camera.centre_y
    drag(SHOOTER, 0, 0.0, 80.0)
    assert loop.places[SHOOTER] == pytest.approx((0.0, 80.0), abs=1.0)  # a pixel
    assert (session.camera.centre_x, session.camera.centre_y) == centre  # it did not pan
    drag(TARGET, 1, 100.0, 80.0)
    assert loop.heading == pytest.approx(0.5 * math.pi, abs=0.02)
    loop.set_distance(150.0)
    loop.set_angle(math.radians(-30.0))
    assert loop.distance == pytest.approx(150.0)
    assert math.degrees(loop.angle) == pytest.approx(-30.0)
    last = loop.replay.last
    while loop.replay.last < last + 3:
        shell.draw()
    ships = loop.frames[-1].ships
    assert (ships.x[SHOOTER], ships.y[SHOOTER]) == pytest.approx(loop.places[SHOOTER])

    session.toggle_pause()
    before = loop.position
    session.single_step()
    assert loop.position == before + 1 and loop.reading is loop.readings[loop.position]
    monkeypatch.setattr(range_loop, "KEPT", len(loop.frames))
    session.single_step()
    session.single_step()
    assert len(loop.frames) == len(loop.readings) == range_loop.KEPT
    assert loop.position == loop.replay.last == range_loop.KEPT - 1

    session.close_range()
    assert session.loop is match and match.position == tick and session.camera == view
    assert session.selection == app.Selection("ship", 1) and not loop.process.is_alive()
    session.open_range(row, {"no such": 1.0}, 0.0, 200.0)
    assert session.loop is match and "no such" in session.notice
    session.close()
    context.release()
