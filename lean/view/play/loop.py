"""The match loop: one match played in a child process and shown from the frames it sends.

The game runs ahead of the screen in its own process (`produce`: lean.view.match.Match on the
CPU). It sends the deal (the first frame and the fields' index grid), then the ticks in
batches, so a frame never waits on the game. The window keeps every frame it has received and
plays them back on the display's clock with a fixed timestep: each frame adds the elapsed time
(times the playback speed) to an accumulator, the shown tick moves on while the accumulator
holds a whole tick, and the frame draws at alpha = accumulator / tick between the last two
shown ticks. Because the frames are kept, pause, single steps, the speeds, the scrubber and
seeking work on a match while it is played. When the screen catches up with the game, it holds
on the last tick received.

Each tick's kills and the match's end are `MatchEvent`s, for the kill feed and the scrubber's
markers.
"""

import dataclasses
import multiprocessing
import queue

import numpy as np
import torch

from ..match import Match, MatchSettings
from ..snapshot import Snapshot as Frame
from ..snapshot import to_v2
from .interpolate import interpolate
from .snapshot import Snapshot

TIME_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)  # playback speeds, times real time
TIME_SCALE_LABELS = {0.25: "×¼", 0.5: "×½"}  # the others are written "×<n>"
CATCH_UP_TICKS = 4  # at most this many ticks of backlog per unit of time scale
BATCH = 30  # ticks per message from the game process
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


def produce(settings: MatchSettings, threads: int, out) -> None:
    """The game process: deal the match and send ("deal", (frame, index grid)), then its ticks
    as ("ticks", frames) in batches of BATCH, then ("end", None). An error at any point is sent
    as ("failed", text) and ends the process, so the window can say it."""
    torch.set_num_threads(threads)
    try:
        match = Match(settings)
        frames = match.snapshots()
        out.put(("deal", (next(frames), match.index)))
        batch = []
        for frame in frames:
            batch.append(frame)
            if len(batch) == BATCH:
                out.put(("ticks", batch))
                batch = []
        out.put(("ticks", batch))
        out.put(("end", None))
    except Exception as error:  # every failure crosses the process boundary as text
        out.put(("failed", f"{type(error).__name__}: {error}"))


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


class MatchLoop:
    """One match, shown from the frames its game process sends.

    `settings` is the match; `sides` each team's agent spec (the game process plays them).
    `frames` holds every frame received and `shown` the same ticks as the renderer draws them;
    `index` is the fields' index grid (lean.view.index_map.IndexGrid), sent with the deal.
    `position` is the tick on screen, `current` and `previous` the last two shown, `replay`
    the timeline so far. `ticks` counts every tick shown (it only grows, so game time never
    runs backwards over a seek); `restarted` (N,) collects the ships whose trails must restart
    since the session last cleared it (every ship, after a seek). `kills` and `deaths` count
    per ship up to the tick on screen. `on_tick`, when set, is called with each newly shown
    tick's events. `finished`: the game process has sent the whole match; `failure`: why it
    stopped early, if it did.

    No ship is flown and no saved match is played back yet: `pilot` is None and `replaying`
    False.
    """

    replaying = False

    def __init__(self, settings: MatchSettings, threads: int = 2) -> None:
        """Start the game process (`threads` torch threads) and wait for the deal. Fails with
        what the game process said when the match cannot be dealt (an agent that does not
        load, a setting the game refuses)."""
        self.settings = settings
        self.tick_length = settings.game_config().tick_length
        context = multiprocessing.get_context("spawn")
        self.queue = context.Queue()
        self.process = context.Process(
            target=produce, args=(settings, threads, self.queue), daemon=True
        )
        self.process.start()
        self.frames: list[Frame] = []
        self.shown: list[Snapshot] = []
        self.replay = Timeline()
        self.finished = False
        self.failure: str | None = None
        kind, payload = self._message(block=True)
        if kind != "deal":
            self.close()
            raise ValueError(f"the match did not start: {payload}")
        frame, self.index = payload
        self._keep([frame])
        self.pilot = None
        self.time_scale = 1.0
        self.paused = False
        self.accumulator = 0.0
        self.position = 0
        self.current = self.previous = self.shown[0]
        self.ticks = 0
        ships = len(frame.ships.x)
        self.restarted = np.ones(ships, dtype=bool)
        self.kills = np.zeros(ships, np.int64)
        self.deaths = np.zeros(ships, np.int64)
        self.on_tick = None

    @property
    def sides(self) -> tuple[str, str]:
        """Each team's agent spec."""
        return self.settings.agents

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

    def _keep(self, frames: list[Frame]) -> None:
        for frame in frames:
            self.frames.append(frame)
            self.shown.append(to_v2(frame))
            self.replay.events += match_events(frame)
        self.replay.last = len(self.frames) - 1

    def receive(self, block: bool = False) -> None:
        """Take what the game process has sent; with `block`, wait for its next message
        first."""
        while not self.finished:
            message = self._message(block)
            if message is None:
                return
            kind, payload = message
            if kind == "ticks":
                self._keep(payload)
            else:
                self.finished = True
                self.failure = payload if kind == "failed" else None
            block = False

    def close(self) -> None:
        """Stop the game process."""
        self.process.terminate()
        self.process.join(timeout=1.0)
        self.queue.cancel_join_thread()
        self.queue.close()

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
        the loop pauses."""
        self.receive()
        if self.position >= self.replay.last:
            if self.finished:
                self.paused = True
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
            return 0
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
        """While paused, show exactly one more tick (drawn without interpolation)."""
        if self.paused:
            self.step()
            self.accumulator = self.tick_length

    def seek(self, tick: int) -> None:
        """Show tick `tick` (clamped to what has arrived), with the counts as of then."""
        self.receive()
        tick = min(max(int(tick), 0), self.replay.last)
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
