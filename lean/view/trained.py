"""What a network was trained on, against the match it is seated in.

A checkpoint the trainer writes in a run's `checkpoints/` holds the run's plan, and the plan
the game settings the run changed (`plan["settings"]["game"]`). The game it trained on is
those over the trainer's game of this tree, rebuilt by the run registry's own reading
(`lean.runcodes.resolve.game_defaults`). A stage's final file (`rl.pt`, `bc.pt`) and an
averaged checkpoint hold no plan: they record nothing to compare, and nothing is said of
them.

`differences` names what differs between a recorded game and a match: every GameConfig
field but the trainer's own spawn (`TRAINING_ONLY`), the lineup among them, and a tuned ship
card (no checkpoint records a card: training flies the game's own). It is a warning, never a
refusal: flying a network on another map is a thing to do on purpose.

Not compared, since no checkpoint records them as a game: the team sizes a run was dealt
(LearnConfig's team size range) against the match's fleets.
"""

import dataclasses

from lean.game import core
from lean.runcodes import resolve

# GameConfig fields only training sets: the varied spawn of its deals and that spawn's share.
TRAINING_ONLY = ("training_spawn", "standard_spawn_share")


@dataclasses.dataclass(frozen=True)
class Recorded:
    """The game a checkpoint records: its GameConfig fields by name (`game`), or why the
    recorded settings do not rebuild under this tree (`unread`: a field the game no longer
    has)."""

    game: dict | None = None
    unread: str = ""


def recorded_game(checkpoint: dict) -> Recorded | None:
    """The game a loaded checkpoint says it was trained on, or None when it records none (a
    file without the run's plan)."""
    plan = checkpoint.get("plan")
    if not plan or "settings" not in plan:
        return None
    try:
        return Recorded(resolve.game_defaults(plan["settings"].get("game", {})))
    except (ValueError, TypeError) as error:
        return Recorded(unread=str(error))


def differences(recorded: Recorded | None, settings) -> tuple[str, ...]:
    """What differs between the game a checkpoint records and the match `settings` (a
    `lean.view.match.MatchSettings`), one line each: a game setting with both values, the
    ships' tuned card, or that the recorded game does not read. None for the game's own
    match, and for a checkpoint that records nothing."""
    if recorded is None:
        return ()
    if recorded.game is None:
        return (f"its recorded game settings do not read here: {recorded.unread}",)
    match = dataclasses.asdict(settings.game_config())
    found = [
        f"{field.name} {recorded.game.get(field.name)!r} (this match: {match[field.name]!r})"
        for field in dataclasses.fields(core.GameConfig)
        if field.name not in TRAINING_ONLY and recorded.game.get(field.name) != match[field.name]
    ]
    tuned = sum(len(fields) for fields in settings.card.values())
    if tuned:
        found.append(f"the game's own ship card (this match: {tuned} card values tuned)")
    return tuple(found)
