"""The loops: a match shown from its frames, played in a child process or read from a replay.

`Playback` is what both share and all the screen needs: the frames kept, played back on the
display's clock with a fixed timestep. Each frame adds the elapsed time (times the playback
speed) to an accumulator, the shown tick moves on while the accumulator holds a whole tick,
and the frame draws at alpha = accumulator / tick between the last two shown ticks. Because
the frames are kept, pause, single steps, the speeds, the scrubber and seeking work on a
match while it is played. It has no game process: more frames come only through `receive`.

`MatchLoop` is the live match. The game runs ahead of the screen in its own process
(`game_process.produce`: lean.view.match.Match on the CPU). It sends the deal (the first frame
and the fields' index grid), then the ticks in batches, so a frame never waits on the game.
When the screen catches up with the game, it holds on the last tick received.

`ReplayLoop` is a saved match (`lean.view.replays`): the playback of its frames, whole from
the start, with nothing behind it to branch.

Changing who plays, how a network samples, or what the ships fly, is a branch
(`MatchLoop.fly`, `MatchLoop.play`, `MatchLoop.temper`, `MatchLoop.retune`): the window asks
the game process to go back to the tick on screen and play on from there with other agents,
other sampling temperatures, another ship card or a flown ship. The screen holds on
that tick until the process answers; on its answer every frame after the tick is dropped (the
frames, the timeline's events, the counts) and the new ones follow. After a seek back, a
branch therefore replaces everything that was played after the tick on screen: that is
intended, it is how a match is played again from a moment with another side, other ships or
by hand. A branch the process refuses (an agent that does not load, a card the game cannot
fly) leaves the match as it was.

While a ship is flown (`pilot`) the game does not run ahead: each time the screen needs the
next tick the loop sends the pilot's action (`flight.action` of the held `inputs`) and the
process plays that one tick, so the screen holds on the last tick for the round trip. There is
no prediction and no rollback: a process slower than the display shows as a slower game.

Each tick's kills and the match's end are `MatchEvent`s, for the kill feed and the scrubber's
markers.
"""

import dataclasses
import datetime
import multiprocessing
import queue

import numpy as np

from ..index_map import IndexGrid, build
from ..match import MatchSettings, checked_agent
from ..snapshot import Snapshot as Frame
from ..snapshot import to_v2
from . import flight
from .game_process import produce
from .interpolate import interpolate
from .snapshot import Snapshot

TIME_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)  # playback speeds, times real time
TIME_SCALE_LABELS = {0.25: "×¼", 0.5: "×½"}  # the others are written "×<n>"
CATCH_UP_TICKS = 4  # at most this many ticks of backlog per unit of time scale
POLL_SECONDS = 0.5  # how often a wait on the game process checks that it still runs
STOPPED = ("failed", "the game process stopped")  # stands for the message it never sent


@dataclasses.dataclass(frozen=True)
class MatchEvent:
    """Something the feed and the markers show: at `tick` (ticks into the match, the state
    after that many ticks), a "kill" (`ship` killed by `other`, -1 for the boundary) or the
    match's "end" (`team` won, -1 for a draw)."""

    tick: int
    kind: str  # "kill" or "end"
    ship: int = -1
    other: int = -1
    team: int = -1


@dataclasses.dataclass
class Timeline:
    """The match as far as it has arrived: the last tick received and every event up to it
    (the scrubber's length and markers)."""

    last: int = 0
    events: list[MatchEvent] = dataclasses.field(default_factory=list)


def match_events(frame: Frame) -> list[MatchEvent]:
    """The events of the tick that led to a frame: its kills, and the end with the result."""
    events = frame.events
    found = [
        MatchEvent(frame.tick, "kill", ship=int(ship), other=int(events.killer[ship]))
        for ship in np.flatnonzero(events.died)
    ]
    if frame.result >= 0:
        found.append(MatchEvent(frame.tick, "end", team=frame.result if frame.result < 2 else -1))
    return found


class Playback:
    """A match shown from the frames kept of it, with no game process.

    `settings` is the match as it plays now and `started` when it was dealt (UTC). `frames`
    holds every frame kept and `shown` the same ticks as the renderer draws them; `index` is
    the fields' index grid (lean.view.index_map.IndexGrid). `position` is the tick on screen,
    `current` and `previous` the last two shown, `replay` the timeline so far. `ticks` counts
    every tick shown (it only grows, so game time never runs backwards over a seek);
    `restarted` (N,) collects the ships whose trails must restart since the session last
    cleared it (every ship, after a seek). `kills` and `deaths` count per ship up to the tick
    on screen. `on_tick`, when set, is called with each newly shown tick's events.
    `finished`: no more frames will come; `failure`: why they stopped early, if they did.

    What only a live match changes reads the same here, so the session and the interface
    ask one kind of loop: `pilot` (the flown ship: None), `inputs` (the flight inputs held
    now, which the interface fills each frame), `wanted` (the description and the pilot
    asked for), `awaiting` (the branches not answered yet: 0), `answers` (what was said to
    them: none) and `warnings` (per team, how the match differs from the game its network
    was trained on: none, since only a game process loads a checkpoint). `replaying` says
    the match is a saved one.
    """

    replaying = False

    def __init__(
        self,
        settings: MatchSettings,
        frames: list[Frame],
        index: IndexGrid,
        started: datetime.datetime | None = None,
    ) -> None:
        """Show `frames` (the deal's first, at least it) from the deal on."""
        self.settings = settings
        self.started = datetime.datetime.now(datetime.UTC) if started is None else started
        self.index = index
        self.tick_length = frames[0].tick_length
        self.frames: list[Frame] = []
        self.shown: list[Snapshot] = []
        self.replay = Timeline()
        self.finished = False
        self.failure: str | None = None
        self._keep(frames)
        self.pilot: int | None = None
        self.inputs = np.zeros(len(flight.INPUTS), bool)
        self.wanted: tuple[MatchSettings, int | None] = (settings, None)
        self.awaiting = 0
        self.answers: list[tuple[str, object]] = []
        self.warnings: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
        self.owed = False  # a single step waits for its tick
        self.time_scale = 1.0
        self.paused = False
        self.accumulator = 0.0
        self.position = 0
        self.current = self.previous = self.shown[0]
        self.ticks = 0
        ships = len(frames[0].ships.x)
        self.restarted = np.ones(ships, dtype=bool)
        self.kills = np.zeros(ships, np.int64)
        self.deaths = np.zeros(ships, np.int64)
        self.on_tick = None

    @property
    def sides(self) -> tuple[str, str]:
        """Each team's agent spec."""
        return self.settings.agents

    def _keep(self, frames: list[Frame]) -> None:
        for frame in frames:
            self.frames.append(frame)
            self.shown.append(to_v2(frame))
            self.replay.events += match_events(frame)
        self.replay.last = len(self.frames) - 1

    def receive(self, block: bool = False) -> None:
        """Take the frames that have come since the last call. None come here."""

    def close(self) -> None:
        """Let go of what feeds the loop. Nothing does here."""

    def _starved(self) -> None:
        """The screen needs a tick that has not come yet. Nothing can be done here."""

    # Time -------------------------------------------------------------------------------------

    @property
    def alpha(self) -> float:
        """How far the drawn frame is from the previous tick to the current one, in [0, 1]."""
        return min(self.accumulator / self.tick_length, 1.0)

    @property
    def game_time(self) -> float:
        """Seconds of play shown so far, to the drawn frame (it only grows)."""
        return (self.ticks - 1 + self.alpha) * self.tick_length

    def _count(self, events: list[MatchEvent]) -> None:
        for event in events:
            if event.kind == "kill":
                self.deaths[event.ship] += 1
                if event.other >= 0:
                    self.kills[event.other] += 1

    def step(self) -> bool:
        """Show the next tick, if it has arrived; returns whether it did. At the match's end
        the loop pauses. While a branch waits for its answer nothing moves. With no tick left
        to show before the end, a live match is told (`_starved`)."""
        self.receive()
        if self.awaiting:
            return False
        if self.position >= self.replay.last:
            if self.finished:
                self.paused = True
            else:
                self._starved()
            return False
        self.position += 1
        self.previous, self.current = self.current, self.shown[self.position]
        self.ticks += 1
        events = match_events(self.frames[self.position])
        if self.on_tick is not None:
            self.on_tick(events)
        self._count(events)
        return True

    def advance(self, elapsed: float) -> int:
        """Show the ticks `elapsed` seconds of display time hold; returns how many. Paused,
        nothing moves. A backlog beyond CATCH_UP_TICKS per unit of time scale is dropped, so
        a stall does not snowball; a tick that has not arrived yet holds the screen on the
        last one."""
        if self.paused:
            self.receive()  # the timeline keeps growing under a paused screen
            if self.owed:
                self.single_step()
            return 0
        self.owed = False
        limit = CATCH_UP_TICKS * self.time_scale * self.tick_length
        self.accumulator = min(self.accumulator + elapsed * self.time_scale, limit)
        ticks = 0
        while self.accumulator >= self.tick_length:
            if not self.step():
                self.accumulator = self.tick_length
                break
            self.accumulator -= self.tick_length
            ticks += 1
        return ticks

    def single_step(self) -> None:
        """While paused, show exactly one more tick (drawn without interpolation). A flown
        ship's next tick is played on this step's input and shown when it arrives (`owed`)."""
        if self.paused:
            self.owed = not self.step() and self.pilot is not None and not self.finished
            self.accumulator = self.tick_length

    def seek(self, tick: int) -> None:
        """Show tick `tick` (clamped to what has arrived; while a branch waits for its answer,
        to the tick it was asked at), with the counts as of then."""
        if not self.awaiting:
            self.receive()
        last = min(self.replay.last, self.position) if self.awaiting else self.replay.last
        self._show(min(max(int(tick), 0), last))

    def _show(self, tick: int) -> None:
        self.owed = False
        self.position = tick
        self.current = self.shown[tick]
        self.previous = self.shown[max(tick - 1, 0)]
        self.accumulator = self.tick_length
        self.restarted[:] = True
        self.kills[:] = 0
        self.deaths[:] = 0
        self._count([event for event in self.replay.events if event.tick <= tick])

    def markers(self) -> list[MatchEvent]:
        """Every event received so far, for the scrubber."""
        return self.replay.events

    def frame(self) -> Snapshot:
        """The state to draw now."""
        return interpolate(self.previous, self.current, self.alpha)

    def faster(self) -> None:
        """The next larger time scale (the largest stays)."""
        index = TIME_SCALES.index(self.time_scale)
        self.time_scale = TIME_SCALES[min(index + 1, len(TIME_SCALES) - 1)]

    def slower(self) -> None:
        """The next smaller time scale (the smallest stays)."""
        index = TIME_SCALES.index(self.time_scale)
        self.time_scale = TIME_SCALES[max(index - 1, 0)]


class MatchLoop(Playback):
    """One live match, shown from the frames its game process sends.

    `settings` is the match as it plays now (a branch that changes a side changes its
    `agents`, one that changes a side's sampling its `temperatures`, one that retunes the
    ships its `card`); `index` comes with the deal.
    `finished`: the game process has sent the whole match; `failure`: why it stopped early,
    if it did.

    `pilot` is the flown ship as the game process plays it (None: none) and `inputs` the
    flight inputs held now (bool, in `flight.INPUTS` order; the interface fills them each
    frame). `wanted` is the description and the pilot last asked for, which become `settings`
    and `pilot` when the process answers; `awaiting` counts the branches not answered yet (the
    screen holds meanwhile) and `answers` collects what the process said to each, ("branched",
    tick) or ("refused", text), for the session to read and clear. `warnings` is, per team,
    what the game process said differs between the game the team's network was trained on
    and the match as it plays now (`lean.view.match.Match.warnings`).
    """

    def __init__(self, settings: MatchSettings, threads: int = 2, pilot: int | None = None) -> None:
        """Start the game process (`threads` torch threads; `pilot`: a ship flown from the
        deal) and wait for the deal. Fails with what the game process said when the match
        cannot be dealt (an agent that does not load, a setting the game refuses, a pilot that
        is no ship)."""
        context = multiprocessing.get_context("spawn")
        self.queue = context.Queue()
        self.commands = context.Queue()
        self.process = context.Process(
            target=produce, args=(settings, threads, self.queue, self.commands, pilot), daemon=True
        )
        self.process.start()
        kind, payload = self._message(block=True)
        if kind != "deal":
            self.close()
            raise ValueError(f"the match did not start: {payload}")
        frame, index, warnings = payload
        super().__init__(settings, [frame], index)
        self.warnings = warnings
        self.pilot = pilot
        self.wanted = (settings, pilot)
        self.asked = -1  # the tick the pilot's last action was sent for

    # The game process -----------------------------------------------------------------------

    def _message(self, block: bool):
        """The next message from the game process. With nothing waiting: None (not `block`),
        or wait for it (`block`); STOPPED once the process has ended without sending more."""
        while True:
            try:
                return self.queue.get(block=block, timeout=POLL_SECONDS if block else None)
            except queue.Empty:
                if self.process.is_alive():
                    if block:
                        continue
                    return None
                try:  # what it sent just before it ended
                    return self.queue.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    return STOPPED

    def _branched(
        self, tick: int, settings: MatchSettings, pilot: int | None, warnings: tuple
    ) -> None:
        """The game process went back to `tick`: drop every frame after it, and take the
        description and the pilot it plays on with, and its warnings as of there."""
        del self.frames[tick + 1 :], self.shown[tick + 1 :]
        self.replay.events = [event for event in self.replay.events if event.tick <= tick]
        self.replay.last = tick
        if self.position > tick:
            self._show(tick)
        self.settings = settings
        self.pilot = pilot
        self.warnings = warnings
        self.finished, self.asked = False, -1

    def receive(self, block: bool = False) -> None:
        """Take what the game process has sent; with `block`, wait for its next message
        first. A finished match is read on only while a branch waits for its answer."""
        while not self.finished or self.awaiting:
            message = self._message(block)
            if message is None:
                return
            kind, payload = message
            if kind == "ticks":
                self._keep(payload)
            elif kind == "branched":
                self.awaiting -= 1
                self._branched(*payload)
                self.answers.append((kind, payload[0]))
            elif kind == "refused":
                self.awaiting -= 1
                self.answers.append((kind, payload[1]))
            else:
                self.finished = True
                self.failure = payload if kind == "failed" else None
                if kind == "failed":
                    self.awaiting = 0  # the process is gone: nothing will answer
            if not self.awaiting:
                self.wanted = (self.settings, self.pilot)
            block = False

    def _branch(self) -> None:
        """Ask the game process to play on from the tick on screen as `wanted`. Everything
        after that tick is replaced when the process answers (`receive`); the screen holds on
        it until then."""
        self.commands.put(("branch", self.position, *self.wanted))
        self.awaiting += 1

    def fly(self, ship: int | None) -> None:
        """From the tick on screen, fly this ship (None: no ship, so the flown one returns to
        its side's agent and the game runs ahead again). A branch: what was played after the
        tick on screen is replaced."""
        self.wanted = (self.wanted[0], ship)
        self._branch()

    def play(self, agents: tuple[str, str]) -> None:
        """From the tick on screen, these agents play the two teams. A branch: what was
        played after the tick on screen is replaced. A network side that joins starts from a
        zero carry. Fails, with nothing asked, for a spec of the wrong form; a spec that does
        not load is refused by the game process (`answers`) and the match stays as it was."""
        agents = tuple(checked_agent(spec) for spec in agents)
        self.wanted = (dataclasses.replace(self.wanted[0], agents=agents), self.wanted[1])
        self._branch()

    def temper(self, temperatures: tuple[float, float]) -> None:
        """From the tick on screen, each team's network samples its actions at these
        temperatures (`MatchSettings.temperatures`). A branch: what was played after the tick
        on screen is replaced; a side keeps its carry. Fails, with nothing asked, for a
        temperature no description takes."""
        wanted = dataclasses.replace(self.wanted[0], temperatures=tuple(temperatures))
        self.wanted = (wanted, self.wanted[1])
        self._branch()

    def retune(self, card: dict) -> None:
        """From the tick on screen, the ships fly this card (`MatchSettings.card`: by ship
        type, the fields that differ from the game's own; {}: the game's own). A branch: what
        was played after the tick on screen is replaced; the ticks up to it stay as they were
        flown. Fails, with nothing asked, for a card no description takes; one the game
        cannot fly is refused by the game process (`answers`)."""
        self.wanted = (dataclasses.replace(self.wanted[0], card=card), self.wanted[1])
        self._branch()

    def close(self) -> None:
        """Stop the game process."""
        self.process.terminate()
        self.process.join(timeout=1.0)
        for channel in (self.queue, self.commands):
            channel.cancel_join_thread()
            channel.close()

    def _starved(self) -> None:
        """With a ship flown and no tick left to show, send the pilot's action for the next
        one (once per tick): the game process plays one tick per input."""
        if self.pilot is not None and self.asked != self.replay.last:
            self.asked = self.replay.last
            self.commands.put(("input", self.asked, flight.action(self.inputs)))


class ReplayLoop(Playback):
    """A saved match played back (`lean.view.replays.load` gives its frames and settings):
    the whole match from the start, `finished` from the first frame. The fields' index grid
    is built again from the first frame's fields. Nothing feeds it and nothing branches: no
    ship is flown and no side changes (the session says so when asked)."""

    replaying = True

    def __init__(
        self,
        frames: list[Frame],
        settings: MatchSettings,
        started: datetime.datetime | None = None,
    ) -> None:
        super().__init__(settings, frames, build(frames[0].fields, frames[0].arena_radius), started)
        self.finished = True
