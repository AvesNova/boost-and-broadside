"""The game process of the live window: the match, played ahead of the screen, that can go
back to any tick it has played and play on from there with other agents, other sampling
temperatures, another ship card or a flown ship.

`Game` is the match with its history. It keeps a `lean.view.match.Moment` of the ticks it has
played (the game state, the generator's state, each network side's carry and offset, the
description as of the tick and the flown ship) and the action the pilot gave on each flown
tick. `branch(tick, settings, pilot)` goes back to `tick`, plays on from there as the
description `settings` (its agents, their temperatures and its card may differ from the
match's: `lean.view.match.BRANCHED`) with this pilot, and drops everything after the tick; a branch
that changes nothing plays the same ticks again, which is the test that a moment holds all
the match consumes.

The ship card is this process's (`lean.view.match.place`): a tuned match's card is in place
from its deal, a branch to another card swaps it between two ticks, and going back to a
moment puts that moment's card back, so the ticks before a retune play again as they went.

The history is bounded in bytes (`HISTORY_BYTES`). While it fits, every tick's moment is kept
and a branch is immediate. Over the budget the moments are thinned to every 2nd, 4th, ... tick
(`stride`), and a branch at a tick without a moment starts from the last one before it and
plays the ticks between again, the same way they went (the pilot's actions from the record);
that takes the time of up to `stride - 1` ticks before the branch answers, and the screen
holds on the tick meanwhile. A branch's own tick always keeps its moment, since the agents
or the card change there: those moments are counted in the budget but never thinned, so many
branches of a large match can hold more than the budget.

`produce` is the process: it deals the match and sends ("deal", (frame, index grid,
warnings)), then plays ahead and sends ("ticks", frames) in batches of BATCH and ("end", None)
at the match's end, and then waits for commands. It takes the window's commands between ticks:

    ("branch", tick, settings, pilot) go back to `tick` and play on as this description (a
                                      MatchSettings: the match's with other agents, other
                                      temperatures, another card, or none of them) with
                                      this flown ship (None: none).
                                      Answer: ("branched", (tick, settings, pilot,
                                      warnings)), then the new ticks; or ("refused", (tick,
                                      text)) when an agent does not load, the description
                                      differs in more than
                                      lean.view.match.BRANCHED, the game cannot fly the card,
                                      or the tick or the ship is not the match's, with
                                      nothing changed.
    ("input", tick, row)              the pilot's action [stick, power, fire] for the tick
                                      after `tick`. While a ship is flown the process does not
                                      play ahead: it plays one tick per input and sends it at
                                      once. An input for another tick than the last played (one
                                      sent before a branch) is dropped.

`warnings` is `Game.warnings`: per team, what differs between the game its network was
trained on and the match as it plays from there (none for most sides); the window shows them.

An error outside a branch is sent as ("failed", text) and ends the process.
"""

import multiprocessing
import queue

import torch

from ..match import Match, MatchSettings, Moment
from ..snapshot import Snapshot as Frame

BATCH = 30  # ticks per message while the game plays ahead
POLL_SECONDS = 0.5  # how often a wait for a command checks that the window still runs
HISTORY_BYTES = 128 * 2**20  # the most the kept moments may hold


class Refused(ValueError):
    """A branch the game does not take (an agent that does not load, a tick it has not
    played, a ship it does not have), with the reason; nothing has changed."""


class Game:
    """A match and its history. `tick` is the last tick played, `done` whether the game is
    over there, `pilot` the flown ship, `settings` the description as of that tick and
    `agents` its agent specs; `first` is the deal's frame. `moments` holds the kept ticks'
    moments, `pinned` the ticks that always keep theirs (the deal and every branch), `flown`
    the pilot's action by the tick it was given on, `stride` the spacing of the kept ticks
    and `held` their bytes."""

    def __init__(
        self, settings: MatchSettings, pilot: int | None = None, budget: int = HISTORY_BYTES
    ) -> None:
        self.match = Match(settings, pilot)
        self.budget = budget
        self.stride = 1
        self.moments: dict[int, Moment] = {}
        self.pinned: set[int] = set()
        self.flown: dict[int, tuple[int, int, int]] = {}
        self.held = 0
        self.first = self.match.frame()
        self._keep(pin=True)

    @property
    def tick(self) -> int:
        """The last tick played."""
        return self.match.tick

    @property
    def done(self) -> bool:
        """Whether the game is over at the last tick played."""
        return self.match.done

    @property
    def pilot(self) -> int | None:
        """The flown ship, or None."""
        return self.match.pilot

    @property
    def settings(self) -> MatchSettings:
        """The description the match plays as, as of the last tick played."""
        return self.match.settings

    @property
    def agents(self) -> tuple[str, str]:
        """Each team's agent spec, as of the last tick played."""
        return self.match.settings.agents

    @property
    def warnings(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Per team, how the match as of the last tick played differs from the game its
        network was trained on (`Match.warnings`)."""
        return self.match.warnings()

    def close(self) -> None:
        """Let go of the process's ship card (`Match.close`); the game plays no more."""
        self.match.close()

    @property
    def index(self):
        """The deal's index grid for the fields."""
        return self.match.index

    def _drop(self, tick: int) -> None:
        self.held -= self.moments.pop(tick).size()
        self.pinned.discard(tick)

    def _keep(self, pin: bool = False) -> None:
        """Keep the moment of the tick just played when it is on the stride (or `pin`: always,
        and never thinned), then thin the history while it is over the budget."""
        tick = self.match.tick
        if pin or tick % self.stride == 0:
            if tick in self.moments:
                self._drop(tick)
            moment = self.match.moment()
            self.moments[tick] = moment
            self.held += moment.size()
            if pin:
                self.pinned.add(tick)
        while self.held > self.budget:
            loose = [kept for kept in self.moments if kept not in self.pinned]
            if len(loose) <= 1:
                return
            self.stride *= 2
            for kept in loose:
                if kept % self.stride:
                    self._drop(kept)

    def step(self, row: tuple[int, int, int] | None = None) -> Frame:
        """Play one tick and return its frame. `row`: the pilot's action for it, recorded so
        that a later branch can play the tick again."""
        if self.match.pilot is not None and row is not None:
            self.flown[self.match.tick] = tuple(int(value) for value in row)
        frame = self.match.step(self.flown.get(self.match.tick))
        self._keep()
        return frame

    def branch(self, tick: int, settings: MatchSettings, pilot: int | None) -> None:
        """Go back to `tick` and play on from there as the description `settings` with this
        flown ship: every tick after it is dropped. A side whose agent is the one it had at
        `tick` keeps its carry and a card that is the one in place at `tick` stays, so a
        branch that changes nothing plays the same match again. Fails, with nothing changed
        (`Refused`), when the tick was not played, the ship is not the match's, an agent does
        not load, the description differs in more than `lean.view.match.BRANCHED`, or the game
        cannot fly the card."""
        match = self.match
        if not 0 <= tick <= match.tick:
            raise Refused(f"tick {tick}: the match has played ticks 0 to {match.tick}")
        base = max(kept for kept in self.moments if kept <= tick)
        try:
            match.checked_change(settings)
            loaded = match.load(settings.agents, self.moments[base].settings.agents)
            match.checked_pilot(pilot)
        except Exception as error:  # whatever a checkpoint's loading raises
            raise Refused(f"{type(error).__name__}: {error}") from error
        latest = match.moment()
        try:
            match.restore(self.moments[base])
            for again in range(base, tick):  # the ticks between, as they went
                match.advance(self.flown.get(again))
            match.change(settings, loaded, pilot)
        except Exception as error:  # a card the game does not build: back to where it was
            match.restore(latest)
            raise Refused(f"{type(error).__name__}: {error}") from error
        for kept in [kept for kept in self.moments if kept > tick]:
            self._drop(kept)
        self.flown = {given: row for given, row in self.flown.items() if given < tick}
        self._keep(pin=True)


def _command(commands, block: bool):
    """The window's next command: None with nothing waiting (not `block`), or wait for it
    (`block`). Raises SystemExit when the window's process is gone."""
    while True:
        try:
            return commands.get(block=block, timeout=POLL_SECONDS if block else None)
        except queue.Empty:
            if not block:
                return None
            parent = multiprocessing.parent_process()
            if parent is not None and not parent.is_alive():
                raise SystemExit(0) from None


def produce(settings: MatchSettings, threads: int, out, commands, pilot: int | None = None) -> None:
    """The game process (this module's docstring has the messages): deal the match, play it
    ahead of the screen (or one tick per input while a ship is flown), and take the window's
    commands between ticks, for as long as the window runs."""
    torch.set_num_threads(threads)
    try:
        game = Game(settings, pilot)
        out.put(("deal", (game.first, game.index, game.warnings)))
        batch: list[Frame] = []
        ended = False  # this branch's "end" is sent

        def flush() -> None:
            nonlocal batch
            if batch:
                out.put(("ticks", batch))
                batch = []

        while True:
            if game.done and not ended:
                flush()
                out.put(("end", None))
                ended = True
            waits = game.done or game.pilot is not None
            if waits:
                flush()
            command = _command(commands, block=waits)
            if command is None:
                batch.append(game.step())
                if len(batch) == BATCH:
                    flush()
            elif command[0] == "branch":
                _, tick, wanted, flown = command
                try:
                    game.branch(tick, wanted, flown)
                except Refused as error:  # said; the match plays on as it was
                    out.put(("refused", (tick, str(error))))
                    continue
                batch, ended = [], False  # the frames not sent yet were all after `tick`
                out.put(("branched", (tick, game.settings, game.pilot, game.warnings)))
            elif command[0] == "input":
                _, tick, row = command
                if game.pilot is not None and tick == game.tick and not game.done:
                    out.put(("ticks", [game.step(row)]))
    except Exception as error:  # every failure crosses the process boundary as text
        out.put(("failed", f"{type(error).__name__}: {error}"))
