"""The game process's match without a process (`game_process.Game`): going back to a tick, a
flown ship, a changed side, another sampling temperature, another ship card, and the bounded
history."""

import dataclasses

import numpy as np
import pytest
import torch

from lean import game as rules
from lean.contract import FIRES, split_joint
from lean.game import card
from lean.view import predictions
from lean.view.match import (
    NEUTRAL,
    OWN_TEMPERATURE,
    PLACED,
    SCRIPTED,
    TEMPERATURE_RANGE,
    MatchSettings,
    own_row,
)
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
    game.branch(BRANCH, SETTINGS, None)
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
    game.branch(tick, SETTINGS, None)
    assert game.tick == tick and tick in game.pinned
    again = [game.step() for _ in range(TICKS - tick)]
    assert all(same(*pair) for pair in zip(again, unbranched[tick + 1 :], strict=True))
    assert tick in game.moments  # a branch's own tick is never thinned


def test_a_network_sides_match_branches_to_the_same_frames(checkpoint):
    """The carry, the offset and the generator's state are kept with the game state."""
    settings = dataclasses.replace(SETTINGS, agents=(checkpoint, SCRIPTED))
    game, frames = played(settings)
    assert game.moments[BRANCH].sides[0].carry.abs().sum() > 0.0  # a carry that has moved on
    game.branch(BRANCH, settings, None)
    again = [game.step() for _ in range(TICKS - BRANCH)]
    assert all(same(*pair) for pair in zip(again, frames[BRANCH + 1 :], strict=True))
    assert not all(same(*pair) for pair in zip(again, played(SETTINGS)[1][BRANCH + 1 :]))


def test_a_pilots_input_replaces_only_the_flown_ships_action(unbranched):
    game, _ = played(SETTINGS, BRANCH)
    game.branch(BRANCH, SETTINGS, FLOWN)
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
    game.branch(BRANCH, SETTINGS, FLOWN)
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
    game.branch(BRANCH, SETTINGS, FLOWN)
    for _ in range(5):
        game.step(held_action())
    game.branch(BRANCH, SETTINGS, None)
    assert game.pilot is None and game.flown == {}
    again = [game.step() for _ in range(TICKS - BRANCH)]
    assert all(same(*pair) for pair in zip(again, unbranched[BRANCH + 1 :], strict=True))


def test_releasing_returns_the_ship_to_its_sides_agent():
    """After a release the flown ship's row is what its side decides, whatever input comes."""
    game, _ = played(SETTINGS, BRANCH)
    game.branch(BRANCH, SETTINGS, FLOWN)
    for _ in range(5):
        game.step(held_action())
    game.branch(game.tick, SETTINGS, None)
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
    game.branch(BRANCH, dataclasses.replace(SETTINGS, agents=agents), None)
    assert game.agents == agents and game.tick == BRANCH
    joined = game.match.sides[0].carry
    assert not joined.any() and game.match.sides[1] is None
    again = [game.step() for _ in range(TICKS - BRANCH)]
    assert game.match.sides[0].carry.any() and not joined.any()  # moved on, never in place
    team = unbranched[0].ships.team == 0
    theirs = [frame.ships.action[team] for frame in unbranched[BRANCH + 1 :]]
    assert not np.array_equal([frame.ships.action[team] for frame in again], theirs)
    game.branch(BRANCH, SETTINGS, None)  # and back: the scripted side plays it again
    assert game.agents == SETTINGS.agents and game.match.sides == [None, None]


def test_a_spec_that_does_not_load_leaves_the_game_as_it_was(unbranched, tmp_path):
    game, _ = played(SETTINGS, BRANCH + 5)
    kept = dict(game.moments)
    for agents, pilot, tick in (
        ((f"net:{tmp_path / 'missing.pt'}", SCRIPTED), None, BRANCH),
        (SETTINGS.agents, sum(SETTINGS.ships_per_team), BRANCH),
        (SETTINGS.agents, None, game.tick + 1),
    ):
        with pytest.raises(Refused):
            game.branch(tick, dataclasses.replace(SETTINGS, agents=agents), pilot)
        assert (game.tick, game.settings, game.pilot) == (BRANCH + 5, SETTINGS, None)
        assert game.moments == kept
    assert same(game.step(), unbranched[BRANCH + 6])


# Another sampling temperature from a tick ---------------------------------------------------


def tempered(checkpoint: str, temperature: float = TEMPERATURE_RANGE[0]) -> MatchSettings:
    """SETTINGS with a network on team 0, sampling at `temperature` (the greedy one when not
    given), against the scripted agent."""
    return dataclasses.replace(
        SETTINGS, agents=(checkpoint, SCRIPTED), temperatures=(temperature, OWN_TEMPERATURE)
    )


def test_a_temperature_changed_at_a_tick_samples_at_it_from_there_and_keeps_the_carry(checkpoint):
    """From the branch's tick a greedy side's ships take the most likely joint action of the
    network's own logits there (worked out here from the kept moment); the frames up to the
    tick are another match's no more than before, the side keeps its carry, and going back
    to the policy's own temperature plays the match as it went."""
    own = tempered(checkpoint, OWN_TEMPERATURE)
    game, before = played(own)
    kept = game.moments[BRANCH]
    greedy = tempered(checkpoint)
    game.branch(BRANCH, greedy, None)
    match = game.match
    assert game.settings == greedy and game.tick == BRANCH
    assert match.sides[0].carry is kept.sides[0].carry  # the side stays: no zero carry
    with torch.no_grad():
        view = rules.observe(match.config, kept.state, 0)
        decided = predictions.network_decision(
            kept.sides[0], view, kept.state, 0, torch.Generator()
        )
    likely = split_joint(decided.step.logits.argmax(-1))[0][match.ship_slots].numpy()
    again = [game.step() for _ in range(TICKS - BRANCH)]
    team = before[0].ships.team == 0
    assert np.array_equal(again[0].ships.action[team], likely[team])
    theirs = [frame.ships.action[team] for frame in before[BRANCH + 1 :]]
    assert not np.array_equal([frame.ships.action[team] for frame in again], theirs)
    game.branch(BRANCH, own, None)
    assert all(same(game.step(), frame) for frame in before[BRANCH + 1 :])
    with pytest.raises(Refused):  # no description takes it: the game stays as it was
        game.branch(BRANCH, dataclasses.replace(own, seed=own.seed + 1), None)


# Another ship card from a tick --------------------------------------------------------------


def retuned(field: str = "max_shield", factor: float = 2.0) -> MatchSettings:
    """SETTINGS with one card field of the game's one ship type times `factor`."""
    name = card.TYPE_NAMES[0]
    return dataclasses.replace(SETTINGS, card={name: {field: factor * own_row(name)[field]}})


def flown_value(game: Game, constant: str) -> float:
    """A ship constant as the game's state holds it now (the largest over the ships)."""
    return float(torch.as_tensor(game.match.state.constants[constant]).max())


@pytest.fixture
def closing():
    """Games to close at the test's end: a tuned one holds the process's ship card."""
    games = []
    yield games.append
    for game in games:
        game.close()
    assert PLACED.match is None


def test_a_retune_at_a_tick_flies_the_new_card_from_there_and_leaves_the_ticks_before(
    unbranched, closing
):
    game, frames = played(SETTINGS)
    closing(game)
    before = dict(game.moments)
    tuned = retuned()
    shield = tuned.card[card.TYPE_NAMES[0]]["max_shield"]
    assert flown_value(game, "max_shield") == pytest.approx(shield / 2.0)
    game.branch(BRANCH, tuned, None)
    assert game.settings == tuned and game.tick == BRANCH and BRANCH in game.pinned
    assert flown_value(game, "max_shield") == pytest.approx(shield)
    assert card.CARD["max_shield"] == (shield,)  # in place for the ticks to come
    assert all(game.moments[tick] is before[tick] for tick in range(BRANCH))
    assert game.moments[BRANCH].settings == tuned != before[BRANCH].settings
    again = [game.step() for _ in range(TICKS - BRANCH)]
    # The shields were full and stay as they were: half of the new maximum.
    assert unbranched[BRANCH + 1].ships.shield.max() == pytest.approx(1.0)
    assert again[0].ships.shield.max() == pytest.approx(0.5)
    assert not any(same(*pair) for pair in zip(again, unbranched[BRANCH + 1 :], strict=True))
    game.branch(BRANCH, SETTINGS, None)  # the game's own again, from the same tick
    assert card.CARD["max_shield"] == (shield / 2.0,) and PLACED.match is None
    assert flown_value(game, "max_shield") == pytest.approx(shield / 2.0)


def test_a_smaller_maximum_brings_a_fuller_shield_down_to_it(closing):
    game, _ = played(SETTINGS, BRANCH)
    closing(game)
    tuned = retuned(factor=0.25)
    game.branch(BRANCH, tuned, None)
    shield = tuned.card[card.TYPE_NAMES[0]]["max_shield"]
    assert float(game.match.state.shield.max()) == pytest.approx(shield)


def test_branching_back_before_a_retune_replays_the_match_as_it_went(unbranched, closing):
    """A moment remembers its card: going back to a tick puts the card of that tick in place,
    whatever card the match flies by now."""
    game, _ = played(SETTINGS)
    closing(game)
    first, second = retuned(factor=2.0), retuned("vision_ahead", 0.5)
    game.branch(BRANCH, first, None)
    flown = [game.step() for _ in range(TICKS - BRANCH)]
    later = BRANCH + 10
    game.branch(later, second, None)
    assert flown_value(game, "max_shield") != first.card[card.TYPE_NAMES[0]]["max_shield"]
    [game.step() for _ in range(TICKS - later)]
    between = BRANCH + 5  # under the first card: it plays the first card's ticks again
    game.branch(between, game.moments[between].settings, None)
    name = card.TYPE_NAMES[0]
    assert game.settings == first
    assert card.CARD["vision_ahead"] == (own_row(name)["vision_ahead"],)  # the second is gone
    again = [game.step() for _ in range(TICKS - between)]
    assert all(same(*pair) for pair in zip(again, flown[between - BRANCH :], strict=True))
    early = BRANCH - 5  # before any retune: the game's own card, the unbranched match
    game.branch(early, game.moments[early].settings, None)
    assert game.settings == SETTINGS and PLACED.match is None
    again = [game.step() for _ in range(TICKS - early)]
    assert all(same(*pair) for pair in zip(again, unbranched[early + 1 :], strict=True))


def test_a_thinned_history_replays_a_retuned_match_between_its_kept_ticks(closing):
    budget = 4 * Game(SETTINGS).moments[0].size()
    game, _ = played(SETTINGS, BRANCH, budget=budget)
    closing(game)
    tuned = retuned()
    game.branch(BRANCH, tuned, None)
    flown = [game.step() for _ in range(TICKS - BRANCH)]
    assert game.stride > 1
    tick = next(tick for tick in range(BRANCH + 1, TICKS) if tick not in game.moments)
    game.branch(tick, tuned, None)
    again = [game.step() for _ in range(TICKS - tick)]
    assert all(same(*pair) for pair in zip(again, flown[tick - BRANCH :], strict=True))


def test_a_description_the_match_cannot_play_on_as_leaves_the_game_as_it_was(unbranched, closing):
    """Only the agents and the card change between ticks; a card the game does not build is
    refused with the card in place as it was."""
    game, _ = played(SETTINGS, BRANCH + 5)
    closing(game)
    kept = dict(game.moments)
    name = card.TYPE_NAMES[0]
    for wanted in (
        dataclasses.replace(SETTINGS, seed=SETTINGS.seed + 1),
        dataclasses.replace(SETTINGS, ships_per_team=(3, 3)),
        dataclasses.replace(SETTINGS, game={}),
        dataclasses.replace(SETTINGS, card={name: {"max_lift_coefficient": -1.0}}),
    ):
        with pytest.raises(Refused):
            game.branch(BRANCH, wanted, None)
        assert (game.tick, game.settings, game.pilot) == (BRANCH + 5, SETTINGS, None)
        assert game.moments == kept and PLACED.match is None
    assert same(game.step(), unbranched[BRANCH + 6])
