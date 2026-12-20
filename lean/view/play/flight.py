"""The pilot's inputs: the held flight inputs as one ship's action.

The window reads the keys into a bool array ordered as `INPUTS`
(`interface.shortcuts.FLIGHT_KEYS` names each input's keys) and `action` turns it into the flown
ship's [stick, power, fire] in the game's levels (lean.contract, lean.game.card), so the map
is testable without a window. Power: dive or climb while its input is held, coast with neither
or both. Stick: left or right at Max, at Snap with `snap`, at Sustain with `sustain` (Snap when
both are held); both sides at once cancel. Fire while `fire` is held.

The names the interface writes an action with are here too (`stick_name`, `POWER_NAMES`),
and the stick indices in the order of their turns (`STICK_ORDER`).
"""

from collections.abc import Sequence

from lean.game import card

INPUTS = ("dive", "climb", "left", "right", "snap", "sustain", "fire")
INPUT = {name: index for index, name in enumerate(INPUTS)}

# The power indices (lean/CONTRACT.md: 0 coast, 1 dive, 2 climb) and their names.
POWER_NAMES = ("coast", "dive", "climb")
COAST, DIVE, CLIMB = (POWER_NAMES.index(name) for name in POWER_NAMES)
# The stick levels by name (1 Sustain, 2 Max, 3 Snap: lean.game.card.LEVEL_NAMES).
SUSTAIN, MAX, SNAP = (card.LEVEL_NAMES.index(name) + 1 for name in ("Sustain", "Max", "Snap"))
LEFT, RIGHT = 1.0, -1.0  # the sign of a turn's level in lean.game.card.STICK_LEVELS


def stick_index(level: int, side: float) -> int:
    """The stick index of a turn at `level` (1 to 3) to `side` (LEFT or RIGHT)."""
    return card.STICK_LEVELS.index(side * level)


def action(held: Sequence[bool]) -> tuple[int, int, int]:
    """The flown ship's [stick, power, fire] for the inputs held, in INPUTS order."""
    on = {name: bool(held[index]) for name, index in INPUT.items()}
    power = COAST
    if on["dive"] != on["climb"]:
        power = DIVE if on["dive"] else CLIMB
    stick = 0
    if on["left"] != on["right"]:
        level = SNAP if on["snap"] else SUSTAIN if on["sustain"] else MAX
        stick = stick_index(level, LEFT if on["left"] else RIGHT)
    return stick, power, int(on["fire"])


def turn(stick: int) -> int:
    """A stick index as a signed level, right positive: 0 straight, 1 to 3 Sustain to Snap."""
    return -round(card.STICK_LEVELS[stick])


def stick_name(stick: int) -> str:
    """A stick index in words: "straight", or its level and its side ("Max left")."""
    level = turn(stick)
    if level == 0:
        return "straight"
    return f"{card.LEVEL_NAMES[abs(level) - 1]} {'right' if level > 0 else 'left'}"


# The stick indices from the hardest left turn to the hardest right one.
STICK_ORDER = tuple(sorted(range(len(card.STICK_LEVELS)), key=turn))
