"""The prediction overlays: what each side knows and predicts, drawn on the battlefield or
read out in the selection card beside what is true.

Every frame of a match carries the arrays (`lean.view.snapshot.Predictions`, made where the
game runs by `lean.view.predictions`), so the overlays read frames and nothing else: they
work at any tick the window holds, a toggle never touches the match, and a saved match
keeps them. An overlay is offered when the frames on screen hold its arrays (`Reading`):

- true bullet paths (every match): a bullet keeps its slot while it flies, so its path
  ahead is its positions in the later frames the window already holds (the game runs
  ahead of the screen); past the last frame received, straight on from its velocity (an
  approximation: a bullet slows as it flies and bends in a field);
- next-state ghosts, and the readouts of a network side's heads (its policy beside the
  action taken, the critic's value per level, the hit head's shot outcome, the incoming hit
  and its damage, the seen head, the enemy-action head when the network has one): a network
  side's `Heads`;
- last seen (a fogged match, either kind of side): each enemy the team does not see, where
  it last saw it, fainter with the time since;
- dead reckoning (a scripted side in a fogged match): the same enemies where the scripted
  agent's dead reckoning puts them now.

A frame's `Heads` are the outputs of the tick that led to it: the network read the state of
the frame before. So with tick p on screen the overlays read the heads of frame p + 1 (what
the side predicts from the state on screen) and the memory of frame p itself. At the last
frame received (always, while a ship is flown) frame p + 1 is not there yet and they read
frame p's heads, one tick old. The truth beside a next-state ghost is the frame at the
ghost's own tick, once the window has it. The two action readouts (the policy, the enemy
action) are the exception: they read frame p's own heads, the decision that chose the action
the selection card shows for the tick on screen, which they outline.

An overlay draws one side's arrays: the side the viewer picked, or by default the selected
ship's side when it has them, else the other side when it does (`Reading.provider`).
Everything here is numpy on the frames' arrays: no model and no game state.
"""

import dataclasses

import numpy as np

from ..snapshot import Heads, Hidden, Side
from ..snapshot import Snapshot as Frame

# Every overlay in the order the popup lists them: name, label, what it shows.
OVERLAYS = (
    (
        "bullet_paths",
        "True bullet paths",
        "Each live bullet's flight ahead, from the ticks the game has already played",
    ),
    (
        "next_state",
        "Next-state ghosts",
        "Where the side's next-state head expects each ship it sees, at its longest "
        "horizon, with a one-sigma circle",
    ),
    (
        "last_seen",
        "Last seen",
        "Each enemy the side does not see, where it last saw it; fainter with the time since",
    ),
    (
        "dead_reckoning",
        "Dead reckoning",
        "Each enemy the scripted side does not see, where its dead reckoning puts it now, "
        "with a line back to the last sighting; fainter with the time since",
    ),
    (
        "policy",
        "Policy",
        "The side's action distribution for the selected ship beside the action it took, "
        "in the selection card",
    ),
    (
        "value",
        "Value",
        "The critic's value per level for the selected ship, in the critic's units, in "
        "the selection card",
    ),
    (
        "shot",
        "Shot outcome",
        "The hit head's chances that the selected ship's bullet of the tick hits an enemy "
        "or a team-mate, in the selection card",
    ),
    (
        "incoming",
        "Incoming hit",
        "The chances that a bullet or a collision hits the selected ship on the tick, and "
        "the damage expected of a hit, in the selection card",
    ),
    (
        "seen",
        "Seen by the enemy",
        "The seen head's chance that the selected ship is in an enemy's sight, in the "
        "selection card",
    ),
    (
        "enemy_action",
        "Enemy action",
        "The enemy-action head's distribution for the selected enemy beside the action it "
        "took, in the selection card",
    ),
)
NAMES = tuple(name for name, _, _ in OVERLAYS)
LABELS = {name: label for name, label, _ in OVERLAYS}
HELP = {name: text for name, _, text in OVERLAYS}
PHYSICS = ("bullet_paths",)  # what every match offers
MEMORY = ("last_seen", "dead_reckoning")  # a team's memory of the frame on screen
READOUTS = ("policy", "value", "shot", "incoming", "seen", "enemy_action")  # the card's
ABOUT_ENEMIES = ("enemy_action",)  # a side's arrays about the other team's ships only
ACTIONS = ("policy", "enemy_action")  # read with the action of the frame on screen
TRUTH = ("next_state", "last_seen", "dead_reckoning", "seen")  # what the truth option adds to
# A hidden enemy's ghost fades with the seconds since it was seen, to a floor.
FADE_SECONDS = 10.0
FADE_FLOOR = 0.2


@dataclasses.dataclass
class OverlaySettings:
    """The viewer's choices: the overlays on, whose arrays they draw (a team, or None for
    the default, `Reading.provider`) and the truth beside the predictions."""

    enabled: set[str] = dataclasses.field(default_factory=set)
    side: int | None = None
    truth: bool = False


@dataclasses.dataclass(frozen=True)
class BulletPaths:
    """Each live bullet's flight ahead (P bullets), from its position now: x, y (P, A + 1)
    m, valid (P, A + 1) (the bullet still flies there), and the shooter's team (P,)."""

    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    team: np.ndarray


@dataclasses.dataclass(frozen=True)
class Ghosts:
    """Ships drawn where a side expects or remembers them (G of them): the ship (sim
    index), position x, y (m), heading (rad), sigma (m, per axis, 0 for none), opacity in
    [0, 1], and the truth at the ghost's own time (true_x, true_y, m; true_alive: the ship
    lives there and the window has that tick, so there is a truth to draw)."""

    ship: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    sigma: np.ndarray
    opacity: np.ndarray
    true_x: np.ndarray
    true_y: np.ndarray
    true_alive: np.ndarray


@dataclasses.dataclass(frozen=True)
class Reckoning:
    """The enemies a scripted side dead reckons (G): its ghosts (`Ghosts`, no sigma) and
    each one's last sighting last_x, last_y (m)."""

    ghosts: Ghosts
    last_x: np.ndarray
    last_y: np.ndarray


@dataclasses.dataclass(frozen=True)
class Readout:
    """A network side's heads for the selection card: `heads`, the outputs of the tick
    that led to `frame` (so the action taken is that frame's `Ships.action` and the seen
    head's truth its `Ships.visible`). For an action readout (ACTIONS) the frame is the one
    on screen, for the others the next."""

    heads: Heads
    frame: Frame


def bullet_paths(
    frames: list[Frame],
    position: int,
    start_x: np.ndarray | None = None,
    start_y: np.ndarray | None = None,
) -> BulletPaths:
    """The flight ahead of each bullet live at `frames[position]`: its slot's positions in
    the later frames for the moves it has left (the slot is its own until then) while it
    still flies; past the last frame held, straight on at its last direction and speed.
    start_x, start_y ((N K,), every bullet slot): where each path starts when that is not
    the frame's own position (a frame drawn between two ticks); the frame's positions
    follow."""
    now = frames[position]
    bullets = now.bullets
    live = np.flatnonzero(bullets.active)
    moves = bullets.moves_left[live]
    count = len(live)
    ahead = int(moves.max()) - 1 if count else 0
    x = np.zeros((count, ahead + 1), np.float32)
    y = np.zeros((count, ahead + 1), np.float32)
    valid = np.zeros((count, ahead + 1), bool)
    x[:, 0], y[:, 0], valid[:, 0] = bullets.x[live], bullets.y[live], True
    flying = np.ones(count, bool)  # in flight at every frame read so far
    last, read = bullets, 0  # the last frame's bullets read, and how many ticks ahead it is
    for step in range(1, ahead + 1):
        if read == step - 1 and position + step < len(frames):
            last, read = frames[position + step].bullets, step
            flying &= last.active[live]
            x[:, step], y[:, step] = last.x[live], last.y[live]
        else:  # straight on from the last frame read
            reach = last.speed[live] * now.tick_length * (step - read)
            x[:, step] = last.x[live] + last.direction_x[live] * reach
            y[:, step] = last.y[live] + last.direction_y[live] * reach
        valid[:, step] = flying & (step < moves)
    if start_x is not None and start_y is not None:
        x = np.concatenate([start_x[live, None].astype(np.float32), x], 1)
        y = np.concatenate([start_y[live, None].astype(np.float32), y], 1)
        valid = np.concatenate([np.ones((count, 1), bool), valid], 1)
    return BulletPaths(x=x, y=y, valid=valid, team=bullets.team[live])


def fade(age: np.ndarray) -> np.ndarray:
    """A hidden enemy's opacity by the seconds since it was seen: 1 just hidden, falling
    to FADE_FLOOR with the time constant FADE_SECONDS."""
    return (FADE_FLOOR + (1.0 - FADE_FLOOR) * np.exp(-age / FADE_SECONDS)).astype(np.float32)


def next_state_ghosts(heads: Heads, truth: Frame | None) -> Ghosts:
    """The next-state head's ghosts: each ship the side saw, at the pose the head expects
    at its horizon, the position's spread as sigma. truth: the frame at that tick (None:
    the window does not hold it yet)."""
    forecast = heads.next_state
    ship = np.flatnonzero(heads.observed)
    if truth is None:
        true_x = true_y = np.zeros(len(ship), np.float32)
        alive = np.zeros(len(ship), bool)
    else:
        true_x, true_y, alive = truth.ships.x[ship], truth.ships.y[ship], truth.ships.alive[ship]
    return Ghosts(
        ship=ship,
        x=forecast.x[ship],
        y=forecast.y[ship],
        heading=forecast.heading[ship],
        sigma=forecast.sigma[ship],
        opacity=np.ones(len(ship), np.float32),
        true_x=true_x,
        true_y=true_y,
        true_alive=alive,
    )


def hidden_ghosts(hidden: Hidden, frame: Frame) -> Ghosts:
    """A team's hidden enemies as ghosts at `hidden`'s poses, fading with the time since
    they were seen; the truth is `frame`'s (the frame the memory is of)."""
    ship = np.flatnonzero(hidden.shown)
    return Ghosts(
        ship=ship,
        x=hidden.x[ship],
        y=hidden.y[ship],
        heading=hidden.heading[ship],
        sigma=np.zeros(len(ship), np.float32),
        opacity=fade(hidden.age[ship]),
        true_x=frame.ships.x[ship],
        true_y=frame.ships.y[ship],
        true_alive=frame.ships.alive[ship],
    )


def holds(side: Side | None, name: str) -> bool:
    """Whether a side's arrays are there for overlay `name`."""
    if side is None or name in PHYSICS:
        return False
    if name in MEMORY:
        return getattr(side, name) is not None
    if side.heads is None:
        return False
    if name in ("value", "enemy_action"):
        return getattr(side.heads, name) is not None
    return True


class Reading:
    """What the overlays read with tick `position` of `frames` on screen: `now`, the frame
    on screen (its bullets and each team's memory), and `decided`, the frame whose heads
    they read: the next one, whose network outputs were made from the state on screen, or
    `now` itself at the last frame held (one tick old). `sides` is each team's `Side` put
    together from the two."""

    def __init__(self, frames: list[Frame], position: int) -> None:
        self.frames, self.position = frames, position
        self.now = frames[position]
        self.following = min(position + 1, len(frames) - 1)  # the index of `decided`
        self.decided = frames[self.following]
        self.sides = tuple(self._side(team) for team in (0, 1))

    def _side(self, team: int) -> Side | None:
        kept = None if self.now.predictions is None else self.now.predictions.of(team)
        made = None if self.decided.predictions is None else self.decided.predictions.of(team)
        heads = None if made is None else made.heads
        if kept is None:
            return None if heads is None else Side(heads=heads)
        return dataclasses.replace(kept, heads=heads)

    def offered(self) -> tuple[str, ...]:
        """The overlays these frames hold arrays for, in the popup's order: the physics
        ones, and every overlay a side's arrays are there for."""
        return tuple(name for name in NAMES if name in PHYSICS or self.providing(name))

    def providing(self, name: str) -> tuple[int, ...]:
        """The teams whose arrays are there for overlay `name`."""
        return tuple(team for team, side in enumerate(self.sides) if holds(side, name))

    def provider(
        self, name: str, chosen: int | None, selected_team: int | None, view_team: int
    ) -> int | None:
        """The team whose arrays overlay `name` draws, or None when neither has them.
        chosen: the viewer's pick; else the selected ship's team (selected_team) when it has
        them, else the other team when it does (the other team first for an overlay about
        a side's enemies, ABOUT_ENEMIES); with nothing selected the view's team (view_team,
        -1 for the spectator) first, then team 0."""
        providing = self.providing(name)
        if chosen is not None:
            return chosen if chosen in providing else None
        first = selected_team if selected_team is not None else max(view_team, 0)
        if selected_team is not None and name in ABOUT_ENEMIES:
            first = 1 - first
        for team in (first, 1 - first):
            if team in providing:
                return team
        return None

    def truth(self, heads: Heads) -> Frame | None:
        """The frame at the tick a next-state ghost of `heads` is of: the tick the network
        read (the one before `decided`) plus the head's horizon. None when the window does
        not hold it."""
        index = self.following - 1 + int(heads.next_state.ticks)
        return self.frames[index] if 0 <= index < len(self.frames) else None

    def arrays(self, name: str, team: int | None, start=None):
        """Overlay `name`'s arrays: `BulletPaths` for the bullet paths (start: the drawn
        bullets' (x, y), `bullet_paths`), else from `team`'s side (`provider`'s) `Ghosts`,
        `Reckoning`, or for a readout a `Readout`; None for an action readout at a frame
        without heads of its own (a deal)."""
        if name == "bullet_paths":
            return bullet_paths(self.frames, self.position, *(start or (None, None)))
        side = self.sides[team]
        if name == "last_seen":
            return hidden_ghosts(side.last_seen, self.now)
        if name == "dead_reckoning":
            shown = np.flatnonzero(side.dead_reckoning.shown)
            return Reckoning(
                ghosts=hidden_ghosts(side.dead_reckoning, self.now),
                last_x=side.last_seen.x[shown],
                last_y=side.last_seen.y[shown],
            )
        if name == "next_state":
            return next_state_ghosts(side.heads, self.truth(side.heads))
        if name in ACTIONS:
            kept = None if self.now.predictions is None else self.now.predictions.of(team)
            if kept is None or kept.heads is None or getattr(kept.heads, name) is None:
                return None
            return Readout(kept.heads, self.now)
        return Readout(side.heads, self.decided)

    def drawn(
        self, settings: OverlaySettings, selected_team: int | None, view_team: int, start=None
    ) -> dict:
        """Each overlay on that these frames hold arrays for: its name to (the providing
        team, or -1 for physics, and its arrays; `arrays`). selected_team, view_team: as
        `provider`'s; start: the drawn bullets' (x, y)."""
        drawn = {}
        for name in self.offered():
            if name not in settings.enabled:
                continue
            if name in PHYSICS:
                drawn[name] = (-1, self.arrays(name, None, start))
                continue
            team = self.provider(name, settings.side, selected_team, view_team)
            arrays = None if team is None else self.arrays(name, team)
            if arrays is not None:
                drawn[name] = (team, arrays)
        return drawn
