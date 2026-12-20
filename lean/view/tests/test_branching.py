"""The game process's match without a process (`game_process.Game`): going back to a tick, a
flown ship, a changed side, and the bounded history."""

import dataclasses

import numpy as np
import pytest
import torch

from lean.contract import FIRES
from lean.view.match import NEUTRAL, SCRIPTED, MatchSettings
from lean.view.play import flight
from lean.view.play.game_process import Game, Refused

SETTINGS = MatchSettings((2, 2), 3, game={"field_count": 0})
TICKS = 36  # the ticks of the match the tests compare against
BRANCH = 13  # the tick they go back to
FLOWN = 1  # the ship they fly
FULL_LEFT = tuple(flight.INPUTS.index(name) for name in ("left", "snap"))


def same(first, second) -> bool:
    """Whether two frames are equal: the tick, the result and every array of the ships, the
    bullets and the events."""
    if (first.tick, first.result) != (second.tick, second.result):
        return False
    for part in ("ships", "bullets", "events"):
        one, other = getattr(first, part), getattr(second, part)
        for field in dataclasses.fields(one):
            if not np.array_equal(getattr(one, field.name), getattr(other, field.name)):
                return False
    return True


def played(settings: MatchSettings, ticks: int = TICKS, **options) -> tuple[Game, list]:
    """A game played `ticks` ticks from its deal, and its frames (the deal's first)."""
    game = Game(settings, **options)
    return game, [game.first] + [game.step() for _ in range(ticks)]


@pytest.fixture(scope="module")
def unbranched() -> list:
    """The frames of SETTINGS' match played straight through."""
    return played(SETTINGS)[1]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> str:
    """The `net:` spec of a fresh untrained network's checkpoint."""
    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = tmp_path_factory.mktemp("net") / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    return f"net:{path}:ema"


def held_action() -> tuple[int, int, int]:
    """A full left turn, as the inputs give it."""
    held = [index in FULL_LEFT for index in range(len(flight.INPUTS))]
    return flight.action(held)


def test_a_branch_that_changes_nothing_plays_the_same_frames_again(unbranched):
    game, frames = played(SETTINGS)
    assert all(same(*pair) for pair in zip(frames, unbranched, strict=True))
    assert sorted(game.moments) == list(range(TICKS + 1))  # within the budget: every tick kept
    game.branch(BRANCH, SETTINGS.agents, None)
    assert game.tick == BRANCH == max(game.moments) and BRANCH in game.pinned
    again = [game.step() for _ in range(TICKS - BRANCH)]
    assert all(same(*pair) for pair in zip(again, unbranched[BRANCH + 1 :], strict=True))


def test_a_thinned_history_branches_between_its_kept_ticks_to_the_same_frames(unbranched):
    """Over its budget the history keeps every `stride`th tick; a branch at a tick it dropped
    plays the ticks from the kept one before it again."""
    budget = 4 * Game(SETTINGS).moments[0].size()
    game, frames = played(SETTINGS, budget=budget)
    assert game.stride > 1 and game.held <= budget
    assert all(tick % game.stride == 0 for tick in game.moments)
    assert all(same(*pair) for pair in zip(frames, unbranched, strict=True))
    tick = next(tick for tick in range(BRANCH, TICKS) if tick not in game.moments)
    game.branch(tick, SETTINGS.agents, None)
    assert game.tick == tick and tick in game.pinned
    again = [game.step() for _ in range(TICKS - tick)]
    assert all(same(*pair) for pair in zip(again, unbranched[tick + 1 :], strict=True))
    assert tick in game.moments  # a branch's own tick is never thinned


def test_a_network_sides_match_branches_to_the_same_frames(checkpoint):
    """The carry, the offset and the generator's state are kept with the game state."""
    settings = dataclasses.replace(SETTINGS, agents=(checkpoint, SCRIPTED))
    game, frames = played(settings)
    assert game.moments[BRANCH].sides[0].carry.abs().sum() > 0.0  # a carry that has moved on
    game.branch(BRANCH, settings.agents, None)
    again = [game.step() for _ in range(TICKS - BRANCH)]
    assert all(same(*pair) for pair in zip(again, frames[BRANCH + 1 :], strict=True))
    assert not all(same(*pair) for pair in zip(again, played(SETTINGS)[1][BRANCH + 1 :]))


def test_a_pilots_input_replaces_only_the_flown_ships_action(unbranched):
    game, _ = played(SETTINGS, BRANCH)
    game.branch(BRANCH, SETTINGS.agents, FLOWN)
    row = held_action()
    frame = game.step(row)
    others = np.arange(len(frame.ships.x)) != FLOWN
    assert (
        tuple(frame.ships.action[FLOWN]) == row != tuple(unbranched[BRANCH + 1].ships.action[FLOWN])
    )
    theirs = unbranched[BRANCH + 1].ships.action
    assert np.array_equal(frame.ships.action[others], theirs[others])  # the agents' own
    assert game.flown == {BRANCH: row}


def test_a_held_full_turn_turns_the_flown_ship_away_from_the_unflown_match(unbranched):
    game, _ = played(SETTINGS, BRANCH)
    game.branch(BRANCH, SETTINGS.agents, FLOWN)
    frames = [game.step(held_action()) for _ in range(TICKS - BRANCH)]
    flown, unflown = frames[-1].ships, unbranched[TICKS].ships
    assert flown.alive[FLOWN] and unflown.alive[FLOWN]
    turned = np.unwrap([frame.ships.heading[FLOWN] for frame in frames])
    assert turned[-1] - turned[0] > 0.5  # left: the heading grows, counter-clockwise
    assert abs(flown.heading[FLOWN] - unflown.heading[FLOWN]) > 0.1
    assert all(tuple(frame.ships.action[FLOWN]) == held_action() for frame in frames)


def test_a_flown_ship_with_no_input_given_flies_neutral():
    game, _ = played(SETTINGS, BRANCH, pilot=FLOWN)
    assert game.pilot == FLOWN and tuple(game.step().ships.action[FLOWN]) == NEUTRAL


def test_releasing_at_the_tick_control_was_taken_plays_the_unflown_match(unbranched):
    game, _ = played(SETTINGS, BRANCH)
    game.branch(BRANCH, SETTINGS.agents, FLOWN)
    for _ in range(5):
        game.step(held_action())
    game.branch(BRANCH, SETTINGS.agents, None)
    assert game.pilot is None and game.flown == {}
    again = [game.step() for _ in range(TICKS - BRANCH)]
    assert all(same(*pair) for pair in zip(again, unbranched[BRANCH + 1 :], strict=True))


def test_releasing_returns_the_ship_to_its_sides_agent():
    """After a release the flown ship's row is what its side decides, whatever input comes."""
    game, _ = played(SETTINGS, BRANCH)
    game.branch(BRANCH, SETTINGS.agents, FLOWN)
    for _ in range(5):
        game.step(held_action())
    game.branch(game.tick, SETTINGS.agents, None)
    assert game.pilot is None
    match = game.match
    before = match.moment()
    with torch.no_grad():
        decided = match.decide(match.state)[0].numpy()  # the agents' moves for this tick
    match.restore(before)
    held = (held_action()[0], held_action()[1], FIRES - 1)
    frame = game.step(held)
    assert np.array_equal(frame.ships.action, decided)
    assert BRANCH + 5 not in game.flown  # nothing is recorded for a ship no one flies


def test_a_side_changed_at_a_tick_plays_the_new_agent_from_a_zero_carry(unbranched, checkpoint):
    game, _ = played(SETTINGS)
    agents = (checkpoint, SCRIPTED)
    game.branch(BRANCH, agents, None)
    assert game.agents == agents and game.tick == BRANCH
    joined = game.match.sides[0].carry
    assert not joined.any() and game.match.sides[1] is None
    again = [game.step() for _ in range(TICKS - BRANCH)]
    assert game.match.sides[0].carry.any() and not joined.any()  # moved on, never in place
    team = unbranched[0].ships.team == 0
    theirs = [frame.ships.action[team] for frame in unbranched[BRANCH + 1 :]]
    assert not np.array_equal([frame.ships.action[team] for frame in again], theirs)
    game.branch(BRANCH, SETTINGS.agents, None)  # and back: the scripted side plays it again
    assert game.agents == SETTINGS.agents and game.match.sides == [None, None]


def test_a_spec_that_does_not_load_leaves_the_game_as_it_was(unbranched, tmp_path):
    game, _ = played(SETTINGS, BRANCH + 5)
    kept = dict(game.moments)
    for agents, pilot, tick in (
        ((f"net:{tmp_path / 'missing.pt'}", SCRIPTED), None, BRANCH),
        ((SCRIPTED, "net:"), None, BRANCH),
        (SETTINGS.agents, sum(SETTINGS.ships_per_team), BRANCH),
        (SETTINGS.agents, None, game.tick + 1),
    ):
        with pytest.raises(Refused):
            game.branch(tick, agents, pilot)
        assert (game.tick, game.agents, game.pilot) == (BRANCH + 5, SETTINGS.agents, None)
        assert game.moments == kept
    assert same(game.step(), unbranched[BRANCH + 6])
