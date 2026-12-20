"""The prediction overlays on the window's side (`lean.view.play.overlays`,
`render.predictions`): what they read from the frames, which are offered and whose arrays
they draw, and the drawing tables. No window and no game process."""

import dataclasses

import numpy as np
import pytest
import torch

from lean import model
from lean.contract import BULLET_SLOTS
from lean.learn import LearnConfig, WeightAverages, save_checkpoint
from lean.view.match import SCRIPTED, Match, MatchSettings
from lean.view.play import overlays
from lean.view.play.overlays import NAMES, PHYSICS, OverlaySettings, Reading, bullet_paths
from lean.view.snapshot import Predictions, Side, to_v2

SIZES = (2, 2)
SEED = 3


def frames_of(settings: MatchSettings, ticks: int) -> list:
    """The deal's frame and `ticks` more."""
    match = Match(settings)
    return [match.frame()] + [match.step() for _ in range(ticks)]


@pytest.fixture(scope="module")
def network_frames(tmp_path_factory) -> list:
    """A fogged match, a fresh network (team 0) against the scripted agent, long enough
    for the network's bullets to fly their whole life."""
    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = tmp_path_factory.mktemp("net") / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    return frames_of(MatchSettings(SIZES, SEED, (f"net:{path}:ema", SCRIPTED)), 4 * BULLET_SLOTS)


def busy_tick(frames: list, room: int) -> int:
    """A tick with several bullets in flight and `room` frames after it."""
    return next(
        index for index in range(len(frames) - room) if frames[index].bullets.active.sum() >= 3
    )


# True bullet paths ------------------------------------------------------------------------


def test_a_bullets_path_ahead_is_its_positions_in_the_later_frames(network_frames):
    """Each live bullet's path is where its slot is in the next frames, for as long as the
    slot holds the same bullet in flight (its moves left counting down)."""
    frames = network_frames
    tick = busy_tick(frames, BULLET_SLOTS)
    now = frames[tick].bullets
    live = np.flatnonzero(now.active)
    paths = bullet_paths(frames, tick)
    assert paths.x.shape == paths.y.shape == paths.valid.shape
    assert paths.x.shape == (len(live), int(now.moves_left[live].max()))
    np.testing.assert_array_equal(paths.team, now.team[live])
    for row, slot in enumerate(live):
        flown = 0  # the later frames in which this slot still holds this bullet, in flight
        while flown + 1 < now.moves_left[slot]:
            later = frames[tick + flown + 1].bullets
            if not later.active[slot] or later.moves_left[slot] != now.moves_left[slot] - flown - 1:
                break
            flown += 1
        assert paths.valid[row].sum() == flown + 1 and paths.valid[row, : flown + 1].all()
        for step in range(flown + 1):
            later = frames[tick + step].bullets
            assert (paths.x[row, step], paths.y[row, step]) == (later.x[slot], later.y[slot])
    assert (paths.valid.sum(1) > 1).any()  # a bullet that flies on


def test_past_the_last_frame_a_bullets_path_goes_straight_on_from_its_velocity(network_frames):
    """At the live edge the path is the last known position plus the bullet's direction
    times its speed, a tick at a time, for the moves it has left; with a few frames ahead,
    those frames first and then straight on from the last of them."""
    frames = network_frames
    tick = busy_tick(frames, BULLET_SLOTS)
    now = frames[tick].bullets
    live = np.flatnonzero(now.active)
    moves = now.moves_left[live]
    edge = bullet_paths(frames[: tick + 1], tick)
    steps = np.arange(edge.x.shape[1])
    reach = now.speed[live, None] * frames[tick].tick_length * steps[None]
    np.testing.assert_allclose(edge.x, now.x[live, None] + now.direction_x[live, None] * reach)
    np.testing.assert_allclose(edge.y, now.y[live, None] + now.direction_y[live, None] * reach)
    np.testing.assert_array_equal(edge.valid, steps[None] < moves[:, None])
    held = 2  # frames ahead that the window has
    full, part = bullet_paths(frames, tick), bullet_paths(frames[: tick + held + 1], tick)
    np.testing.assert_array_equal(part.x[:, : held + 1], full.x[:, : held + 1])
    last = frames[tick + held].bullets
    for step in range(held + 1, part.x.shape[1]):
        ahead = last.speed[live] * frames[tick].tick_length * (step - held)
        np.testing.assert_allclose(part.x[:, step], last.x[live] + last.direction_x[live] * ahead)
    assert bullet_paths(frames, 0).x.shape == (0, 1)  # a deal: no bullet in flight


def test_a_path_can_start_at_the_drawn_bullet(network_frames):
    frames = network_frames
    tick = busy_tick(frames, BULLET_SLOTS)
    now = frames[tick].bullets
    live = np.flatnonzero(now.active)
    start_x, start_y = now.x - 5.0, now.y + 3.0
    plain, started = bullet_paths(frames, tick), bullet_paths(frames, tick, start_x, start_y)
    assert started.x.shape == (plain.x.shape[0], plain.x.shape[1] + 1)
    np.testing.assert_array_equal(started.x[:, 0], start_x[live])
    np.testing.assert_array_equal(started.y[:, 0], start_y[live])
    np.testing.assert_array_equal(started.x[:, 1:], plain.x)
    assert started.valid[:, 0].all()


# What the frames offer --------------------------------------------------------------------


def test_the_overlays_read_the_next_frames_heads_and_this_frames_memory(network_frames):
    frames = network_frames
    tick = 5
    reading = Reading(frames, tick)
    assert reading.now is frames[tick] and reading.decided is frames[tick + 1]
    assert reading.sides[0].heads is frames[tick + 1].predictions.team0.heads
    assert reading.sides[0].last_seen is frames[tick].predictions.team0.last_seen
    assert reading.sides[1].heads is None
    assert reading.sides[1].dead_reckoning is frames[tick].predictions.team1.dead_reckoning
    last = Reading(frames, len(frames) - 1)  # the live edge: this frame's own heads
    assert last.decided is last.now and last.sides[0].heads is frames[-1].predictions.team0.heads
    heads = reading.sides[0].heads
    assert reading.truth(heads) is frames[tick + int(heads.next_state.ticks)]
    longer = dataclasses.replace(heads.next_state, ticks=np.array(4))
    assert reading.truth(dataclasses.replace(heads, next_state=longer)) is frames[tick + 4]
    assert last.truth(dataclasses.replace(heads, next_state=longer)) is None


def test_an_overlay_is_offered_when_the_frames_hold_its_arrays(network_frames):
    """A default network against the scripted agent under fog: everything but the
    enemy-action head, each from the side that has it; a lone deal frame has no heads; a
    frame without predictions offers only the physics."""
    frames = network_frames
    reading = Reading(frames, 5)
    assert reading.offered() == tuple(name for name in NAMES if name != "enemy_action")
    assert reading.providing("next_state") == (0,) == reading.providing("value")
    assert reading.providing("dead_reckoning") == (1,)
    assert reading.providing("last_seen") == (0, 1)
    assert reading.providing("bullet_paths") == ()
    assert Reading(frames[:1], 0).offered() == ("bullet_paths", "last_seen", "dead_reckoning")
    bare = [dataclasses.replace(frame, predictions=None) for frame in frames]
    assert Reading(bare, 5).offered() == PHYSICS
    heads = reading.sides[0].heads
    with_head = dataclasses.replace(heads, enemy_action=heads.policy)
    both = Predictions(Side(heads=with_head), Side(heads=dataclasses.replace(heads, value=None)))
    made = [dataclasses.replace(frame, predictions=both) for frame in frames]
    assert Reading(made, 5).providing("enemy_action") == (0,)
    assert Reading(made, 5).providing("value") == (0,)
    assert set(Reading(made, 5).offered()) == set(NAMES) - set(overlays.MEMORY)


def test_an_overlay_draws_the_picked_side_or_the_selected_ships_when_it_has_the_arrays(
    network_frames,
):
    reading = Reading(network_frames, 5)
    spectator = -1
    assert reading.provider("next_state", None, None, spectator) == 0
    assert reading.provider("next_state", None, 1, spectator) == 0  # the other side has them
    assert reading.provider("next_state", 1, 0, spectator) is None  # the pick has none
    assert reading.provider("last_seen", None, 1, spectator) == 1
    assert reading.provider("last_seen", None, None, 1) == 1  # nothing selected: the view's
    assert reading.provider("last_seen", 0, 1, 1) == 0
    assert reading.provider("dead_reckoning", None, 0, spectator) == 1
    heads = dataclasses.replace(reading.sides[0].heads, enemy_action=reading.sides[0].heads.policy)
    both = Predictions(Side(heads=heads), Side(heads=heads))
    made = [dataclasses.replace(frame, predictions=both) for frame in network_frames]
    about_enemies = Reading(made, 5)
    assert about_enemies.provider("enemy_action", None, 0, spectator) == 1  # the ship's enemy
    assert about_enemies.provider("policy", None, 0, spectator) == 0


def test_the_overlays_on_give_their_arrays_from_the_frames(network_frames):
    frames = network_frames
    tick = next(
        index
        for index in range(1, len(frames) - 1)
        if frames[index].predictions.team0.last_seen.shown.any()
        and frames[index].predictions.team1.dead_reckoning.shown.any()
    )
    reading = Reading(frames, tick)
    settings = OverlaySettings(enabled=set(NAMES))
    drawn = reading.drawn(settings, None, -1)
    assert set(drawn) == set(reading.offered())
    assert {name: team for name, (team, _) in drawn.items()} == {
        "bullet_paths": -1,
        "next_state": 0,
        "last_seen": 0,
        "dead_reckoning": 1,
        "policy": 0,
        "value": 0,
        "shot": 0,
        "incoming": 0,
        "seen": 0,
    }
    assert reading.drawn(OverlaySettings(enabled={"value"}, side=1), None, -1) == {}
    heads = frames[tick + 1].predictions.team0.heads
    ghosts = drawn["next_state"][1]
    np.testing.assert_array_equal(ghosts.ship, np.flatnonzero(heads.observed))
    np.testing.assert_array_equal(ghosts.x, heads.next_state.x[ghosts.ship])
    np.testing.assert_array_equal(ghosts.sigma, heads.next_state.sigma[ghosts.ship])
    np.testing.assert_array_equal(ghosts.true_x, frames[tick + 1].ships.x[ghosts.ship])
    assert ghosts.true_alive.all()
    sighted = drawn["last_seen"][1]
    kept = frames[tick].predictions.team0.last_seen
    np.testing.assert_array_equal(sighted.ship, np.flatnonzero(kept.shown))
    np.testing.assert_array_equal(sighted.opacity, overlays.fade(kept.age[sighted.ship]))
    np.testing.assert_array_equal(sighted.true_x, frames[tick].ships.x[sighted.ship])
    reckoning = drawn["dead_reckoning"][1]
    theirs = frames[tick].predictions.team1
    np.testing.assert_array_equal(
        reckoning.ghosts.x, theirs.dead_reckoning.x[reckoning.ghosts.ship]
    )
    np.testing.assert_array_equal(reckoning.last_x, theirs.last_seen.x[reckoning.ghosts.ship])
    readout = drawn["value"][1]
    assert readout.heads is heads and readout.frame is frames[tick + 1]
    chosen = drawn["policy"][1]  # the decision behind the action of the frame on screen
    assert chosen.heads is frames[tick].predictions.team0.heads and chosen.frame is frames[tick]
    assert "policy" not in Reading(frames, 0).drawn(settings, None, -1)  # a deal: no decision
    assert "value" in Reading(frames, 0).drawn(settings, None, -1)


def test_a_hidden_enemys_ghost_fades_with_the_time_since_it_was_seen():
    ages = np.array([0.0, 1.0, overlays.FADE_SECONDS, 100.0 * overlays.FADE_SECONDS])
    opacity = overlays.fade(ages)
    assert opacity[0] == 1.0 and (np.diff(opacity) < 0).all()
    assert opacity[-1] == pytest.approx(overlays.FADE_FLOOR)


# The drawing tables -----------------------------------------------------------------------


def test_the_drawing_tables_have_a_row_per_segment_circle_and_ghost(network_frames):
    """Each overlay alone: the bullet paths are segments only, the next-state ghosts a
    silhouette and a sigma circle each, the hidden enemies silhouettes, the dead reckoning
    also a line back to each sighting; the truth adds a ring and a connector per living
    ghost."""
    pytest.importorskip("moderngl")
    from lean.view.play import themes
    from lean.view.play.render import arcs, lines
    from lean.view.play.render.predictions import GHOST_COLUMNS, overlay_drawing

    frames = network_frames
    theme = themes.Library().load(themes.DEFAULT)
    tick = next(
        index
        for index in range(1, len(frames) - 1)
        if frames[index].predictions.team0.last_seen.shown.any()
        and frames[index].predictions.team1.dead_reckoning.shown.any()
        and frames[index].bullets.active.any()
    )
    reading = Reading(frames, tick)
    frame = to_v2(frames[tick])
    drawn = reading.drawn(OverlaySettings(enabled=set(NAMES)), None, -1)

    def tables(name: str, truth: bool = False):
        made = overlay_drawing(theme, OverlaySettings(truth=truth), {name: drawn[name]}, frame, 3.0)
        assert made.segments.shape[1] == lines.FLOATS and made.circles.shape[1] == arcs.FLOATS
        assert made.segments.dtype == made.circles.dtype == np.float32
        assert set(made.ghosts) == set(GHOST_COLUMNS)
        assert len({len(column) for column in made.ghosts.values()}) == 1
        return len(made.segments), len(made.circles), len(made.ghosts["x"])

    paths = drawn["bullet_paths"][1]
    joined = int((paths.valid[:, 1:] & paths.valid[:, :-1]).sum())
    assert tables("bullet_paths") == (joined, 0, 0) and joined > 0
    ghosts = len(drawn["next_state"][1].ship)
    living = int(drawn["next_state"][1].true_alive.sum())
    assert tables("next_state") == (0, ghosts, ghosts) and ghosts > 0
    assert tables("next_state", truth=True) == (living, ghosts + living, ghosts)
    hidden = len(drawn["last_seen"][1].ship)
    seen_living = int(drawn["last_seen"][1].true_alive.sum())
    assert tables("last_seen") == (0, 0, hidden) and hidden > 0
    assert tables("last_seen", truth=True) == (seen_living, seen_living, hidden)
    reckoned = len(drawn["dead_reckoning"][1].ghosts.ship)
    assert tables("dead_reckoning") == (reckoned, 0, reckoned) and reckoned > 0
    everything = {name: drawn[name] for name in drawn if name not in overlays.READOUTS}
    whole = overlay_drawing(theme, OverlaySettings(), everything, frame, 3.0)
    assert len(whole.ghosts["x"]) == ghosts + hidden + reckoned
    assert len(whole.segments) == joined + reckoned and len(whole.circles) == ghosts
    empty = overlay_drawing(theme, OverlaySettings(), {}, frame, 3.0)
    assert (len(empty.segments), len(empty.circles), len(empty.ghosts["x"])) == (0, 0, 0)


def test_the_overlay_flags_name_the_overlays_on_at_the_start():
    pytest.importorskip("moderngl")
    tyro = pytest.importorskip("tyro")
    from lean.view.play.app import Options

    assert (Options().overlays, Options().overlay_side, Options().truth) == ((), None, False)
    flags = ["--overlays", NAMES[0], NAMES[-1], "--overlay-side", "1", "--truth"]
    options = tyro.cli(Options, args=flags)
    assert (options.overlays, options.overlay_side, options.truth) == (
        (NAMES[0], NAMES[-1]),
        1,
        True,
    )
    with pytest.raises(SystemExit):
        tyro.cli(Options, args=["--overlays", "no such overlay"])
