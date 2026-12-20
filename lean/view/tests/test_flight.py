"""The pilot's inputs as an action: the key map on the game's own levels."""

import itertools

import pytest

from lean.contract import FIRES, POWERS, STICKS
from lean.game import card

pytest.importorskip("imgui_bundle")

from lean.view.play import flight  # noqa: E402
from lean.view.play.interface import shortcuts  # noqa: E402


def held(*names: str) -> list[bool]:
    return [name in names for name in flight.INPUTS]


def every_action() -> set[tuple[int, int, int]]:
    """The action of every combination of held inputs."""
    combinations = itertools.product((False, True), repeat=len(flight.INPUTS))
    return {flight.action(combination) for combination in combinations}


def test_the_inputs_reach_every_stick_power_and_fire_level_of_the_game():
    actions = every_action()
    assert {stick for stick, _, _ in actions} == set(range(STICKS))
    assert {power for _, power, _ in actions} == set(range(POWERS))
    assert {fire for _, _, fire in actions} == set(range(FIRES))
    assert len(flight.POWER_NAMES) == POWERS


def test_nothing_held_is_the_neutral_action():
    from lean.view.match import NEUTRAL

    assert flight.action(held()) == NEUTRAL
    assert card.STICK_LEVELS[NEUTRAL[0]] == 0.0


def test_a_turn_is_max_unless_snap_or_sustain_is_held_and_snap_wins():
    levels = {name: card.LEVEL_NAMES.index(name) + 1 for name in card.LEVEL_NAMES}
    for side, sign in (("left", flight.LEFT), ("right", flight.RIGHT)):
        for extra, name in (((), "Max"), (("snap",), "Snap"), (("sustain",), "Sustain")):
            stick, power, fire = flight.action(held(side, *extra))
            assert card.STICK_LEVELS[stick] == sign * levels[name], (side, name)
            assert (power, fire) == (flight.COAST, 0)
            assert flight.stick_name(stick) == f"{name} {side}"
        both = flight.action(held(side, "snap", "sustain"))
        assert both == flight.action(held(side, "snap"))
    assert flight.action(held("left", "right", "snap"))[0] == flight.action(held())[0]
    assert flight.stick_name(flight.action(held())[0]) == "straight"


def test_dive_and_climb_cancel_to_coast_and_fire_is_its_own_input():
    assert flight.action(held("dive"))[1] == flight.POWER_NAMES.index("dive")
    assert flight.action(held("climb"))[1] == flight.POWER_NAMES.index("climb")
    assert flight.action(held("dive", "climb"))[1] == flight.POWER_NAMES.index("coast")
    assert flight.action(held("fire")) == (0, flight.COAST, FIRES - 1)


def test_every_stick_index_has_a_turn_and_a_name_of_its_own():
    turns = [flight.turn(stick) for stick in range(STICKS)]
    assert sorted(turns) == list(range(-len(card.LEVEL_NAMES), len(card.LEVEL_NAMES) + 1))
    assert len({flight.stick_name(stick) for stick in range(STICKS)}) == STICKS


def test_every_flight_input_has_a_key_and_no_key_flies_and_calls_a_shortcut():
    assert set(shortcuts.FLIGHT_KEYS) == set(flight.INPUTS)
    flight_keys = [key for keys in shortcuts.FLIGHT_KEYS.values() for key in keys]
    assert len(flight_keys) == len(set(flight_keys)) and flight_keys
    assert not set(flight_keys) & {key for key, _, _, _ in shortcuts.SHORTCUTS}
