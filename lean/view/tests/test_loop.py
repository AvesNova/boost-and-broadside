"""The match loop on a real game process, without a window: branching, the hold until the
process answers, a flown ship's one tick per input, a changed side and a refused one, and
another ship card from the tick on screen.

The file is slow: every loop spawns a process that imports torch."""

import dataclasses

import pytest

from lean.view.match import OWN_TEMPERATURE, SCRIPTED
from lean.view.play import flight
from lean.view.play.game_process import Game
from lean.view.play.loop import MatchLoop

from .test_branching import BRANCH, FLOWN, SETTINGS, TICKS, held_action, retuned, same, tempered

pytestmark = pytest.mark.slow


def received(loop: MatchLoop, last: int) -> None:
    """Wait until the loop holds tick `last` (and no branch waits for its answer)."""
    while loop.awaiting or (loop.replay.last < last and not loop.finished):
        loop.receive(block=True)
    assert loop.failure is None and loop.replay.last >= last


@pytest.fixture
def loop():
    loop = MatchLoop(SETTINGS)
    yield loop
    loop.close()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    """The `net:` spec of a fresh untrained network's checkpoint."""
    import torch

    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = tmp_path_factory.mktemp("net") / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    return f"net:{path}:ema"


def test_a_branch_with_no_change_holds_the_screen_then_replays_the_same_frames(loop):
    received(loop, TICKS)
    before = list(loop.frames[: TICKS + 1])
    loop.seek(BRANCH)
    loop.fly(None)  # a branch that changes nothing
    assert loop.awaiting == 1 and loop.replay.last >= TICKS  # the old frames are still there
    assert not loop.step() and loop.position == BRANCH  # and the screen does not show them
    loop.seek(TICKS)
    assert loop.position == BRANCH  # nor does a seek forward
    while loop.awaiting:
        loop.receive(block=True)
        assert loop.position == BRANCH
    assert loop.answers == [("branched", BRANCH)]
    assert all(old is new for old, new in zip(before, loop.frames[: BRANCH + 1]))  # untouched
    received(loop, TICKS)
    assert all(frame.tick == tick for tick, frame in enumerate(loop.frames))
    assert all(same(*pair) for pair in zip(before, loop.frames[: TICKS + 1], strict=True))
    assert loop.settings == SETTINGS and loop.pilot is None
    assert loop.step() and loop.position == BRANCH + 1


def test_a_branch_drops_the_timeline_after_its_tick(loop):
    """The events and the last tick after a branch are those of the frames kept."""
    while not loop.finished:
        loop.receive(block=True)
    last, events = loop.replay.last, list(loop.replay.events)
    assert events[-1].kind == "end" and events[-1].tick == last
    loop.seek(BRANCH)
    loop.fly(None)
    while loop.awaiting:
        loop.receive(block=True)
    assert not loop.finished and loop.replay.last < last
    assert all(event.tick <= loop.replay.last for event in loop.replay.events)
    while not loop.finished:
        loop.receive(block=True)
    assert loop.replay.last == last and loop.replay.events == events  # the same match again


def test_a_flown_ship_gets_one_tick_per_input_and_release_runs_ahead_again(loop):
    received(loop, TICKS)
    unflown = list(loop.frames[: TICKS + 1])
    loop.seek(BRANCH)
    loop.fly(FLOWN)
    received(loop, BRANCH)
    assert loop.pilot == FLOWN and loop.replay.last == BRANCH == loop.position
    assert loop.wanted == (SETTINGS, FLOWN)
    for name in ("left", "snap"):
        loop.inputs[flight.INPUT[name]] = True
    for tick in range(BRANCH, BRANCH + 6):
        assert not loop.step() and loop.asked == tick  # asks for the next tick, once
        assert not loop.step()
        received(loop, tick + 1)
        assert loop.replay.last == tick + 1  # one tick per input: the game does not run ahead
        assert loop.step() and loop.position == tick + 1
        assert tuple(loop.frames[tick + 1].ships.action[FLOWN]) == held_action()
    assert not same(loop.frames[BRANCH + 6], unflown[BRANCH + 6])
    flown = list(loop.frames)
    loop.fly(None)  # release at the tick on screen
    received(loop, TICKS)
    assert loop.pilot is None and loop.replay.last >= TICKS  # it runs ahead by itself
    assert all(old is new for old, new in zip(flown, loop.frames))
    after = [tuple(frame.ships.action[FLOWN]) for frame in loop.frames[BRANCH + 7 : TICKS]]
    assert any(row != held_action() for row in after)  # the side's agent flies it again


def test_a_changed_side_plays_from_the_tick_on_screen_and_updates_the_settings(loop, checkpoint):
    received(loop, TICKS)
    before = list(loop.frames[: TICKS + 1])
    loop.seek(BRANCH)
    agents = (checkpoint, SCRIPTED)
    loop.play(agents)
    assert loop.settings == SETTINGS  # until the process answers
    received(loop, TICKS)
    assert loop.settings == dataclasses.replace(SETTINGS, agents=agents) and loop.sides == agents
    assert all(old is new for old, new in zip(before, loop.frames[: BRANCH + 1]))
    assert not all(same(*pair) for pair in zip(before[BRANCH + 1 :], loop.frames[BRANCH + 1 :]))


def test_a_spec_that_does_not_load_leaves_the_match_and_the_settings_unchanged(loop, tmp_path):
    received(loop, TICKS)
    frames = list(loop.frames)
    with pytest.raises(ValueError):  # the wrong form: nothing is asked
        loop.play(("net:", SCRIPTED))
    assert loop.awaiting == 0 and loop.wanted == (SETTINGS, None)
    loop.seek(BRANCH)
    loop.play((f"net:{tmp_path / 'missing.pt'}", SCRIPTED))
    assert loop.awaiting == 1
    while loop.awaiting:
        loop.receive(block=True)
    (kind, said), *more = loop.answers
    assert kind == "refused" and "missing.pt" in said and not more
    assert loop.settings == SETTINGS and loop.wanted == (SETTINGS, None)
    assert all(old is new for old, new in zip(frames, loop.frames)) and loop.failure is None
    assert loop.replay.last >= len(frames) - 1
    assert loop.step() and loop.position == BRANCH + 1  # the screen plays the match on


def test_a_temperature_changed_mid_match_samples_at_it_from_the_tick_on_screen(checkpoint):
    """Through the game process: the frames up to the tick stay the ones played, the frames
    after it are the ones the match plays in this process when branched the same way (whose
    actions the branching tests check against the network's logits), the settings take the
    temperatures when the process answers, and the policy's own temperature again plays the
    match as it went."""
    own = tempered(checkpoint, OWN_TEMPERATURE)
    greedy = tempered(checkpoint)
    assert greedy.temperatures[0] != OWN_TEMPERATURE
    expected = Game(own)
    for _ in range(BRANCH):
        expected.step()
    expected.branch(BRANCH, greedy, None)
    after = [expected.step() for _ in range(TICKS - BRANCH)]
    loop = MatchLoop(own)
    try:
        received(loop, TICKS)
        before = list(loop.frames[: TICKS + 1])
        loop.seek(BRANCH)
        loop.temper(greedy.temperatures)
        assert loop.settings == own and loop.awaiting == 1  # until the process answers
        received(loop, TICKS)
        assert loop.settings == greedy and loop.wanted == (greedy, None)
        assert loop.answers == [("branched", BRANCH)]
        assert all(old is new for old, new in zip(before, loop.frames[: BRANCH + 1]))
        played = loop.frames[BRANCH + 1 : TICKS + 1]
        assert all(same(*pair) for pair in zip(played, after, strict=True))
        assert not all(same(*pair) for pair in zip(played, before[BRANCH + 1 :], strict=True))
        with pytest.raises(ValueError):  # no description takes it: nothing is asked
            loop.temper((greedy.temperatures[0] - 1.0, OWN_TEMPERATURE))
        assert loop.awaiting == 0 and loop.wanted == (greedy, None)
        loop.seek(BRANCH)
        loop.temper(own.temperatures)
        received(loop, TICKS)
        assert loop.settings == own
        assert all(same(*pair) for pair in zip(before, loop.frames[: TICKS + 1], strict=True))
    finally:
        loop.close()


def test_a_match_dealt_with_a_pilot_waits_for_its_inputs():
    flown = MatchLoop(SETTINGS, pilot=FLOWN)
    try:
        assert flown.pilot == FLOWN and flown.replay.last == 0
        assert not flown.step() and flown.asked == 0
        received(flown, 1)
        assert flown.replay.last == 1
    finally:
        flown.close()
    with pytest.raises(ValueError):
        MatchLoop(SETTINGS, pilot=sum(SETTINGS.ships_per_team))


def test_a_live_retune_flies_the_new_card_from_the_tick_on_screen(loop):
    """Through the game process: the frames up to the tick stay the ones flown, the frames
    after it fly the new card (the shields, full before, are half of the doubled maximum),
    and the settings take the card when the process answers."""
    received(loop, TICKS)
    before = list(loop.frames[: TICKS + 1])
    loop.seek(BRANCH)
    tuned = retuned()
    loop.retune(tuned.card)
    assert loop.settings == SETTINGS and loop.awaiting == 1  # until the process answers
    received(loop, TICKS)
    assert loop.settings == tuned and loop.wanted == (tuned, None)
    assert loop.answers == [("branched", BRANCH)]
    assert all(old is new for old, new in zip(before, loop.frames[: BRANCH + 1]))
    assert before[BRANCH + 1].ships.shield.max() == pytest.approx(1.0)
    assert loop.frames[BRANCH + 1].ships.shield.max() == pytest.approx(0.5)
    loop.seek(BRANCH - 5)  # and back before it, with the game's own card: as it went
    loop.retune({})
    received(loop, TICKS)
    assert loop.settings == SETTINGS
    assert all(same(*pair) for pair in zip(before, loop.frames[: TICKS + 1], strict=True))


def test_a_card_the_game_cannot_fly_is_refused_and_the_match_plays_on(loop):
    received(loop, TICKS)
    frames = list(loop.frames)
    with pytest.raises(ValueError):  # no description takes it: nothing is asked
        loop.retune({"no-such-type": {}})
    assert loop.awaiting == 0 and loop.wanted == (SETTINGS, None)
    loop.seek(BRANCH)
    loop.retune(retuned("max_lift_coefficient", -1.0).card)
    while loop.awaiting:
        loop.receive(block=True)
    (kind, _), *more = loop.answers
    assert kind == "refused" and not more and loop.settings == SETTINGS
    assert all(old is new for old, new in zip(frames, loop.frames)) and loop.failure is None
