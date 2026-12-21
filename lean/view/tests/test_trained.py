"""The game a checkpoint records it was trained on, against the match its network is seated
in (`lean.view.trained`): the plan is laid out by the trainer's own section names and the
recorded game rebuilt by the trainer's own functions."""

import dataclasses

import torch

from lean import model, train
from lean.game import card, core
from lean.learn import LearnConfig, WeightAverages, save_checkpoint
from lean.view import match as matches
from lean.view import trained
from lean.view.match import SCRIPTED, Match, MatchSettings

TYPE = card.TYPE_NAMES[0]


def plan(**game) -> dict:
    """A run's plan as far as the comparison reads it: its settings by section, the game's
    being `game`."""
    return {"settings": {section: {} for section in train.SETTINGS_SECTIONS} | {"game": game}}


def other_game() -> dict:
    """Map settings that differ from the game's own: a count, a switch and the lineup."""
    own = core.GameConfig()
    return {
        "field_count": own.field_count // 2,
        "fog": not own.fog,
        "lineup": (*own.lineup, TYPE),
    }


def tuned() -> dict:
    """A ship card with one value off the game's own."""
    return {TYPE: {"max_shield": 2.0 * matches.own_row(TYPE)["max_shield"]}}


def test_a_checkpoints_recorded_game_is_the_trainers_game_with_the_plans_settings():
    recorded = trained.recorded_game({"plan": plan(**other_game())})
    trainer = train.with_settings(core.GameConfig(training_spawn=True), other_game())
    assert recorded.game == dataclasses.asdict(trainer) and not recorded.unread
    assert set(recorded.game) == {field.name for field in dataclasses.fields(core.GameConfig)}
    for nothing in ({}, {"plan": None}, {"plan": {}}):  # a stage's final file holds no plan
        assert trained.recorded_game(nothing) is None
    assert trained.differences(None, MatchSettings(game=other_game(), card=tuned())) == ()


def test_the_comparison_names_each_difference_and_none_for_the_games_own():
    """Each game setting that differs is named with the trained value and the match's, a
    tuned ship card is named, and the trainer's own spawn is never a difference."""
    own, other = core.GameConfig(), other_game()
    plain = trained.recorded_game({"plan": plan()})
    assert set(trained.TRAINING_ONLY) < set(plain.game)
    assert plain.game["training_spawn"] != own.training_spawn  # training's, not a difference
    assert trained.differences(plain, MatchSettings()) == ()
    assert trained.differences(plain, MatchSettings((2, 3), 7)) == ()  # the fleets and the seed
    found = trained.differences(plain, MatchSettings(game=other))
    assert len(found) == len(other)
    for name, value in other.items():
        (line,) = [line for line in found if line.startswith(f"{name} ")]
        assert repr(getattr(own, name)) in line and repr(value) in line
        assert line.index(repr(getattr(own, name))) < line.index(repr(value))  # trained first
    elsewhere = trained.recorded_game({"plan": plan(**other)})
    assert trained.differences(elsewhere, MatchSettings(game=other)) == ()  # its own game
    back = trained.differences(elsewhere, MatchSettings())
    assert {line.split()[0] for line in back} == set(other)
    partly = MatchSettings(game=other | {"fog": own.fog})  # the match shares all but the fog
    (line,) = trained.differences(elsewhere, partly)
    assert line.startswith("fog ")
    (card_line,) = trained.differences(plain, MatchSettings(card=tuned()))
    assert str(matches.tuned_values(tuned())) in card_line and "card" in card_line
    assert (
        len(trained.differences(plain, MatchSettings(game=other, card=tuned()))) == len(other) + 1
    )


def test_recorded_settings_the_game_no_longer_takes_are_one_difference_saying_so():
    recorded = trained.recorded_game({"plan": plan(no_such_setting=1)})
    assert recorded.game is None and "no_such_setting" in recorded.unread
    (line,) = trained.differences(recorded, MatchSettings())
    assert "no_such_setting" in line


def test_a_match_warns_of_a_side_whose_checkpoint_records_another_game(tmp_path):
    """Through a checkpoint file and the match: the side loads and plays, the match names
    what differs for its team alone, and a checkpoint without a plan, a scripted side and a
    match on the checkpoint's own game give none."""
    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    learn = LearnConfig()
    averages = WeightAverages(policy, learn)
    save_checkpoint(tmp_path / "final.pt", policy, averages, learn)
    save_checkpoint(tmp_path / "resumable.pt", policy, averages, learn, plan=plan(**other_game()))
    final, resumable = (f"net:{tmp_path / name}.pt:ema" for name in ("final", "resumable"))
    assert matches.load_side(final)[-1] is None
    assert matches.load_side(resumable)[-1] == trained.recorded_game({"plan": plan(**other_game())})
    expected = trained.differences(matches.load_side(resumable)[-1], MatchSettings())
    assert len(expected) == len(other_game())
    for agents, warned in (
        ((resumable, SCRIPTED), (expected, ())),
        ((final, resumable), ((), expected)),
        ((final, SCRIPTED), ((), ())),
    ):
        match = Match(MatchSettings((2, 2), 3, agents))
        assert match.warnings() == warned
        match.step()  # a warning, not a refusal: the side plays
        match.close()
    at_home = Match(MatchSettings((2, 2), 3, (resumable, SCRIPTED), other_game()))
    assert at_home.warnings() == ((), ())
    at_home.change(dataclasses.replace(at_home.settings, card=tuned()), {}, None)
    try:
        ((card_line,), nothing) = at_home.warnings()  # a live retune: the warning follows
        assert "card" in card_line and nothing == ()
    finally:
        at_home.close()
