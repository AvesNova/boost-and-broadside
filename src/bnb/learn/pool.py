"""The league: a pool of members with their tallies, every member resident (a network's
weights in its slots, a scripted agent's parameters in its row), and each game's draw of its
member at its own start (option 3, author 2026-11-29). Also v2's snapshot schedule and
retention.

The pool (host memory). Members have fixed indices (`League.kinds`): the yardstick scripted
agent (member 0), the EMA and the uniform average of the live weights (bnb.learn.weights),
up to `snapshot_members` snapshots, then the scripted personas (LearnConfig.league_personas:
named points of the scripted agent's parameters). Scripted members and networks are sampled
alike. A member is present (sampled) when it exists: the yardstick always; the personas and
the EMA from RL's start (`open`); the uniform average once it holds an update; each snapshot
from its step until retention drops it. A snapshot's weights stay in host memory (and on
disk once, `snapshot_directory`); the averages' come from bnb.learn.weights.

Win rates are kept as in AlphaStar's pseudocode (`Payoff`): per member, decaying tallies of
games, wins and draws; each game first decays its member's tallies by `decay` (0.99) and then
adds itself; p = (wins + draws / 2) / games, an unplayed member reading 0.5. The target
shares are PFSP: (1 - floor) * (1 - p)^2 / sum + floor / present (AlphaStar's `squared`,
floor 1/8), over the members present. A game whose member left the pool (RETIRED) is not
tallied.

Slots. A scripted member needs no network: its games take the one scripted call over every
league environment with its parameter row (`persona_table`, row 0 the yardstick), so it has
one scripted slot entry (S + its row) and no row limit. The networks have S = 2 +
snapshot_members + league_spare_slots network slots (the network members' cap plus spares),
each with C = ceil(capacity_factor * L / S) rows (L the league environments), both fixed for
the run: the total is capacity_factor * L as with the one-slot-per-share design before, on
more, smaller calls. A network slot is free, loaded (counts towards its member's capacity),
closing (its member's, takes no new rows; freed once empty) or draining (a member that left
the pool: its RETIRED games finish there; freed once empty). A slot holds a copy of its
member's weights on the device (graph inputs: a load is a copy, never a compile).

Level 2 (`draw`, at every game's end, in the tick: no host reads): the game draws its member
by the PFSP target shares among the members with a free row (member_draws: a member's
capacity is its loaded slots times C; a scripted member's is L): one draw, accepted within
the free rows (earlier environments first), a second for the rest, then the rest by the
scripted members' shares (they never fill). A member at its capacity is skipped, so its share
of the games is capped by its capacity and the excess spreads over the others by their
shares. Then every game of a present member is routed over its slots (member_routes, every
tick): its k-th row (in environment order) plays in the member's slot k // C, loaded slots
first, then closing ones. The recurrent carry is per environment, so a game moving between two
slots of one member (same weights) changes nothing; the routing packs each member's rows into
its first slots, so a closing slot empties as soon as the member's rows fit the others.

Level 1 (`allocate`, host side: at `open`, after every update and at every segment's start):
every present network member holds at least one loaded slot (a new snapshot is loaded into a
free slot as it joins, so it takes games from its first tick; one slot is kept free for it,
`reserve`). The other slots go one at a time to the member with the most rows short, q L - n C
(q its target share, n its slots), while some member is short: so a member holds about
ceil(q L / C) slots, as many as the spares allow (a share 0.19 at C = L / 14.4 needs 3). A
member with more loaded slots than that closes the surplus (its fewest-rows slots first; a
closing slot it needs again reopens), and a short member takes free slots (a copy of its
weights). A member that leaves the pool (retention) stops at once; its slots with games
drain (the games RETIRED), the others free. If no slot is free for a new member (every spare
held or draining), level 1 closes a surplus slot of the most served member and loads the new
one when it frees (`unhoused` counts such members; with the reserve it should stay 0).

The tick: every network slot runs on W = C rows in one batched call over the S slots' stacked
weights (bnb.learn.rollout.league_networks; `prepare` stacks them once per segment, a free
slot's a filler no row reads), routing and merge in the same graph; the scripted members'
rows take the scripted call
(bnb.learn.rollout.scripted_rows). The shapes are fixed for the run, and the EMA is present
from RL's first tick, so the routing compiles there once.

Exploitation (`fix`, bnb.train --exploit): the pool is one frozen network, the target,
held as snapshot member FIRST_SNAPSHOT (labelled "target", its weights under `stored`
TARGET_STEPS); the yardstick and every other member are absent, and after_update takes no
snapshot and changes no weights (level 1 still runs). The target's share is 1, so level 1
gives it slots until its rows cover every league environment.

Snapshot schedule (`SnapshotSchedule`, v2-final:src/bnb/runtime/snapshots.py): v2's
LEAGUE_SNAPSHOTS, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 110, 130 and 160M environment
steps, then every 30M (the last gap). Retention (`retained`, v2-final:src/bnb/league/pool.py):
the newest `recent_snapshots` (8) snapshots, plus of the older ones the snapshot nearest
each age 2^k snapshots back for k >= `snapshot_history_from` (3); then at most
`snapshot_members` (12), the oldest dropped past it.
"""

import dataclasses
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional

from bnb.contract import random_keywords
from bnb.learn.config import LearnConfig
from bnb.model.agent import Stepper, split_weights, stepper_weights, template
from bnb.model.temporal import FLOAT32_LINEARS
from bnb.scripted import ScriptedConfig
from bnb.scripted.parameters import PARAMETERS, SAMPLED

SCRIPTED = 0
EMA = 1
UNIFORM = 2
FIRST_SNAPSHOT = 3
RETIRED = -1  # the member of a league game whose member has left the league (not tallied)
TARGET_STEPS = 0  # the frozen target's key in League.stored (exploitation, League.fix)
TARGET_LABEL = "target"
SCRIPTED_KIND, EMA_KIND, UNIFORM_KIND, SNAPSHOT_KIND, PERSONA_KIND = (
    "scripted",
    "ema",
    "uniform",
    "snapshot",
    "persona",
)
FREE, LOADED, CLOSING, DRAINING = "free", "loaded", "closing", "draining"


@dataclasses.dataclass(frozen=True)
class SnapshotSchedule:
    """The environment steps at which a snapshot is due: each of `steps` (ascending,
    positive), then every `every` steps after the last (None: the last gap between `steps`).
    v2's SnapshotSchedule."""

    steps: tuple[int, ...]
    every: int | None = None

    def __post_init__(self) -> None:
        if (
            not self.steps
            or any(step < 1 for step in self.steps)
            or any(
                later <= earlier for earlier, later in zip(self.steps, self.steps[1:], strict=False)
            )
        ):
            raise ValueError(f"snapshot steps {list(self.steps)} must be positive and ascending")

    @property
    def period(self) -> int:
        if self.every is not None:
            return self.every
        return self.steps[-1] if len(self.steps) == 1 else self.steps[-1] - self.steps[-2]

    def count(self, environment_steps: int) -> int:
        """The snapshots due at or before `environment_steps`."""
        listed = sum(step <= environment_steps for step in self.steps)
        return listed + max(0, environment_steps - self.steps[-1]) // self.period

    def due(self, before: int, after: int) -> bool:
        """Whether a snapshot falls in (before, after]: the update that took the run from
        `before` to `after` environment steps keeps one (at most one per update)."""
        return self.count(after) > self.count(before)

    def points(self, until: int) -> list[int]:
        """Every snapshot step at or before `until`, in order."""
        tail = range(self.steps[-1] + self.period, until + 1, self.period)
        return [step for step in self.steps if step <= until] + list(tail)


def retained(ordinals, recent: int, history_from: int, cap: int) -> set[int]:
    """The snapshots retention keeps, by ordinal (`retained` in
    v2-final:src/bnb/league/pool.py, then the cap): the newest `recent`, plus of the older ones the
    snapshot nearest each age 2^k snapshots back for k >= history_from (an equal distance keeps the
    older); ages counted from the newest. Past `cap` the oldest go."""
    ordinals = set(ordinals)
    if not ordinals:
        return set()
    newest = max(ordinals)
    keep = {ordinal for ordinal in ordinals if newest - ordinal < recent}
    older = sorted(newest - ordinal for ordinal in ordinals if newest - ordinal >= recent)
    if older:
        power = history_from
        while True:
            target = 1 << power
            nearest = min(older, key=lambda age: (abs(age - target), -age))
            keep.add(newest - nearest)
            if target >= older[-1]:
                break
            power += 1
    return set(sorted(keep)[-cap:])


def persona_rows(personas) -> tuple[str, ...]:
    """The scripted parameter rows the league's per-row table holds: the sampled rows and any
    other row a persona names, in the table's order (bnb.scripted.PARAMETERS)."""
    named = {name for _, rows in personas for name, _ in rows}
    unknown = named - set(PARAMETERS)
    if unknown:
        raise ValueError(f"league personas name rows not in the table: {sorted(unknown)}")
    return tuple(name for name in PARAMETERS if name in SAMPLED or name in named)


def linear_weights(template_: nn.Module) -> set[str]:
    """The names of the template's nn.Linear weights and biases that autocast casts to its
    dtype at every call (its matmuls), so a bf16 copy gives the same values: every nn.Linear
    but those the recurrence reads in float32 (bnb.model.temporal.FLOAT32_LINEARS)."""
    return {
        f"{module_name}.{name}"
        for module_name, module in template_.named_modules()
        if isinstance(module, nn.Linear) and module_name.rpartition(".")[2] not in FLOAT32_LINEARS
        for name, _ in module.named_parameters(recurse=False)
    }


@dataclasses.dataclass
class NetworkTable:
    """One segment's network table (League.prepare): `slots` the network slots holding weights
    (their indices); every one of the S slots' weights stacked, `parameters` and `buffers`
    {name: (S, ...)} by the template's names (a slot holding none takes the first listed
    slot's, a filler no row reads), so the batched league call (bnb.learn.rollout.
    league_networks) has one shape for the run; `positions` (W,) arange of the rows a slot runs
    on (W = C, fixed for the run); `count` S."""

    slots: list[int]
    parameters: dict[str, Tensor]
    buffers: dict[str, Tensor]
    positions: Tensor
    count: int


class League:
    """The opponents of league games (see the module's docstring).

    Device tensors read in the tick (no host reads there): `present` (members,) bool, `games`,
    `wins`, `draws` (members,) the tallies, `ended` (members,) the games ended against each
    member and `decided` (members,) those decided (a win or a loss, draws left out; the
    teacher gate's evidence), both not decayed, `dealt` (members,) the games dealt to each
    member (not decayed: the realised shares), `scripted` (members,) bool (the scripted
    members), `member_capacity` (members,) long (the rows a member may hold: loaded slots times
    C, L for a scripted member, 0 when absent), `member_slots` (members, S) long (a member's
    slots in routing order, padded with its last; a scripted member's its scripted entry); per
    slot entry (S network slots, then 1 + personas scripted ones) `slot_network` bool (a
    network's weights are there) and `slot_persona` long (a scripted entry's parameter row; 0
    for the networks'); `capacity` () long (C, set by `prepare`); `persona_table` (1 + personas,
    rows) float32 (row 0 the yardstick; in the BC stage only row 0 plays).

    Host side: `kinds`, per network slot `slot_state`, `slot_holder` (the member of a loaded
    or closing slot, else None), `slot_source` (what its weights are: ("ema",), ("uniform",),
    ("snapshot", steps); None when free), `slot_weights` (device buffers, allocated once per
    slot and reused), the snapshots' ordinals and steps, `stored` (snapshot steps -> host
    weights).

    Data-parallel (`processes` above 1, bnb.learn.parallel): every process holds a League
    over its own league environments, with the same members, snapshots and tallies and its
    own slots. A process sees every `processes`-th game of the run, so its tallies decay by
    league_decay ** processes per game; `merge` after each collect sums the processes' new
    games into the tallies every process then holds. Only the process with
    `writes_snapshots` writes snapshot files.
    """

    def __init__(
        self,
        config: LearnConfig,
        device=None,
        processes: int = 1,
        writes_snapshots: bool = True,
    ):
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.floor = config.league_floor
        self.decay = config.league_decay**processes
        self.processes = processes
        self.writes_snapshots = writes_snapshots
        self.capacity_factor = config.league_capacity_factor
        # The networks' matmul weights stacked in bf16 when they run under bf16 autocast on a
        # GPU (bnb.model.agent.precision): the values autocast would cast them to at every
        # call, cast once per segment (prepare).
        self.bf16 = config.bf16 and self.device.type == "cuda"
        self.schedule = SnapshotSchedule(
            config.league_snapshot_steps, config.league_snapshot_period
        )
        self.recent, self.history_from = config.recent_snapshots, config.snapshot_history_from
        self.snapshot_members = config.snapshot_members
        self.personas = tuple(config.league_personas)
        self.first_persona = FIRST_SNAPSHOT + config.snapshot_members
        self.kinds = (
            [SCRIPTED_KIND, EMA_KIND, UNIFORM_KIND]
            + [SNAPSHOT_KIND] * config.snapshot_members
            + [PERSONA_KIND] * len(self.personas)
        )
        self.labels = (
            ["yardstick", "ema", "uniform"]
            + [f"snapshot{index}" for index in range(config.snapshot_members)]
            + [label for label, _ in self.personas]
        )
        self.members = len(self.kinds)
        self.network_members = [EMA, UNIFORM, *range(FIRST_SNAPSHOT, self.first_persona)]
        self.slot_count = len(self.network_members) + config.league_spare_slots  # S
        self.entries = self.slot_count + 1 + len(self.personas)  # with the scripted entries
        self.reserve = 1  # network slots kept free for a joining member
        device = self.device
        self.present = torch.zeros(self.members, dtype=torch.bool, device=device)
        self.present[SCRIPTED] = True
        self.games = torch.zeros(self.members, device=device)
        self.wins = torch.zeros(self.members, device=device)
        self.draws = torch.zeros(self.members, device=device)
        self.ended = torch.zeros(self.members, device=device)
        self.decided = torch.zeros(self.members, device=device)
        self.dealt = torch.zeros(self.members, device=device)
        # The lopsided league (lopsided_rungs; off: no rungs, nothing below is made).
        self.rungs = lopsided_rungs(config)
        self.lopsided = bool(self.rungs)
        if self.lopsided:
            self.log_ratios = rung_log_ratios(self.rungs, device)
            self.handicap_top = float(self.log_ratios[-1])
            self.lopsided_config = config
            # handicap (members,) doublings of the ship ratio; handicap_step () the
            # controller's step per game, 0 until the league opens (so the BC stage keeps
            # rung 0); split_dealt, split_games and split_score (members, K) the games dealt,
            # ended and their scores (a draw 1/2) per rung, not decayed.
            self.handicap = torch.zeros(self.members, device=device)
            self.handicap_step = torch.zeros((), device=device)
            rungs = len(self.rungs)
            self.split_dealt = torch.zeros(self.members, rungs, device=device)
            self.split_games = torch.zeros(self.members, rungs, device=device)
            self.split_score = torch.zeros(self.members, rungs, device=device)
        self.scripted = torch.tensor(
            [kind in (SCRIPTED_KIND, PERSONA_KIND) for kind in self.kinds], device=device
        )
        self.member_capacity = torch.zeros(self.members, dtype=torch.long, device=device)
        self.member_slots = torch.zeros(
            self.members, self.slot_count, dtype=torch.long, device=device
        )
        self.slot_network = torch.zeros(self.entries, dtype=torch.bool, device=device)
        self.slot_persona = torch.zeros(self.entries, dtype=torch.long, device=device)
        self.slot_persona[self.slot_count :] = torch.arange(1 + len(self.personas))
        self.capacity = torch.zeros((), dtype=torch.long, device=device)
        # The scripted members' parameter rows, row 0 the yardstick: built for every stage (the
        # BC stage reads row 0 only), so both stages run one scripted graph.
        self.parameter_rows = persona_rows(self.personas)
        self.persona_table = self._persona_table(ScriptedConfig())
        self.width = 0  # W = C, the network slots' row capacity (prepare)
        self.league_envs = 0  # L (prepare)
        # With the league games in several batches (prepare_parts): each batch's L_k, C_k, C_k
        # as a 0-d device tensor and its table positions (W_k,); None otherwise.
        self.part_envs: list[int] | None = None
        self.part_widths: list[int] | None = None
        self.part_capacity: list[Tensor] | None = None
        self.part_positions: list[Tensor] | None = None
        self.slot_state = [FREE] * self.slot_count
        self.slot_holder: list[int | None] = [None] * self.slot_count
        self.slot_source: list[tuple | None] = [None] * self.slot_count
        self.slot_weights: list[dict[str, Tensor] | None] = [None] * self.slot_count
        self.snapshot_directory: Path | None = None  # where each snapshot is written once
        self.ordinal: dict[int, int] = {}  # snapshot member -> its ordinal (0 the first)
        self.snapshot_step: dict[int, int] = {}  # snapshot member -> its environment steps
        self.stored: dict[int, dict[str, Tensor]] = {}  # snapshot steps -> host weights
        self.taken = 0  # snapshots taken so far
        self.loads = 0  # network slot loads so far (level 1)
        self.opened = False
        self.frozen = False  # the pool is the one frozen target (fix)
        self.template: Stepper | None = None  # the network the slots' weights fill
        self.table: NetworkTable | None = None
        self._sync()

    # ---- members

    @property
    def snapshots(self) -> int:
        """Snapshot members present."""
        return len(self.ordinal)

    def present_count(self) -> int:
        return int(self.present.sum())

    def win_rates(self) -> Tensor:
        """(members,) the live policy's win rate against each member, draws as half,
        0.5 where unplayed."""
        played = self.games > 0
        rate = (self.wins + 0.5 * self.draws) / self.games.clamp(min=1e-12)
        return torch.where(played, rate, torch.full_like(rate, 0.5))

    def yardstick_win_rate(self) -> float:
        """The live policy's share of wins in its decided games against the yardstick (wins
        over wins and losses, from the decaying tallies; draws left out), the teacher gate's
        reading; 0 until a decided game has ended (the policy is assumed to lose them)."""
        decided = float(self.games[SCRIPTED] - self.draws[SCRIPTED])
        if decided <= 1e-9:
            return 0.0
        return float(self.wins[SCRIPTED]) / decided

    def yardstick_decided_games(self) -> float:
        """Decided games ended against the yardstick so far (not decayed): the teacher gate
        trips only with at least LearnConfig.teacher_gate_games of them
        (bnb.learn.training.TeacherTerm)."""
        return float(self.decided[SCRIPTED])

    def probabilities(self) -> Tensor:
        """(members,) the PFSP target shares: (1 - floor) by (1 - p)^2, floor uniform, both
        over the members present. Uniform in place of the first part when its weights sum
        below 1e-10 (AlphaStar's rule)."""
        return pfsp(self.win_rates(), self.present, self.floor)

    def held(self) -> list[int]:
        """Loaded network slots per member (host)."""
        counts = [0] * self.members
        for slot, state in enumerate(self.slot_state):
            if state == LOADED:
                counts[self.slot_holder[slot]] += 1
        return counts

    def scripted_entry(self, member: int) -> int:
        """A scripted member's slot entry: S + its parameter row."""
        return self.slot_count + (0 if member == SCRIPTED else 1 + member - self.first_persona)

    # ---- level 2 and the tallies (in the tick: no host reads)

    def draw(self, member: Tensor, slot: Tensor, done: Tensor, generator) -> tuple[Tensor, Tensor]:
        """New members for the league environments in `done` (L,) bool, drawn by the target
        shares within the members' capacities (the rest keep `member` (L,) long), and every
        present member's games routed over its slots (`slot` (L,) long kept only for RETIRED
        games, which finish in their draining slots). Level 2 (module docstring)."""
        drawn = member_draws(
            self.probabilities(), self.member_capacity, self.scripted, member, done, generator
        )
        self.dealt = self.dealt.index_add(0, drawn, done.to(self.dealt.dtype))
        new_member = torch.where(done, drawn, member)
        return new_member, member_routes(new_member, slot, self.member_slots, self.capacity)

    def draw_splits(self, member: Tensor, split: Tensor, done: Tensor, generator) -> Tensor:
        """The lopsided league's rung for the league environments in `done` (L,) bool, drawn
        from their (new) `member`'s handicap h: h' = h + Normal(0, lopsided_spread) within
        [0, the top rung's log2 ratio] (h itself at spread 0, no draw), then the two rungs
        around h' (rung_weights); the others keep `split` (L,) long. Counts the draws in
        split_dealt. In the tick: no host reads."""
        handicap = spread_handicap(
            self.handicap.index_select(0, member.clamp(min=0)),
            self.lopsided_config.lopsided_spread,
            self.handicap_top,
            generator,
        )
        lower, fraction = lower_rung(handicap, self.log_ratios)
        uniform = torch.rand(
            member.shape[0], dtype=handicap.dtype, **random_keywords(generator, handicap.device)
        )
        drawn = lower + (uniform < fraction).long()
        rungs = len(self.rungs)
        flat = member.clamp(min=0) * rungs + drawn
        self.split_dealt = (
            self.split_dealt.flatten()
            .index_add(0, flat, (done & (member >= 0)).to(self.split_dealt.dtype))
            .view_as(self.split_dealt)
        )
        return torch.where(done, drawn, split)

    def record(
        self,
        member: Tensor,
        finished: Tensor,
        won: Tensor,
        drawn: Tensor,
        split: Tensor | None = None,
    ) -> None:
        """Add the league games that ended: member, finished, won, drawn are (L,) over the
        league environments. Each game decays its member's tallies by `decay` before it
        counts. Games of one member ending on the same tick are taken in every order
        equally: n games give games * d^n + (1 - d^n) / (1 - d), and each win counts
        (1 - d^n) / (n (1 - d)), which is exact for n = 1. RETIRED members are skipped.
        With the lopsided league, `split` (L,) the games' rungs: each game moves its member's
        handicap by handicap_step x (score - lopsided_target) within [0, the top rung's
        log2 ratio] and adds to the per-rung tallies."""
        counted = (finished & (member >= 0)).to(self.games.dtype)
        index = torch.where(member >= 0, member, self.members)  # RETIRED to a spare entry
        spare = torch.zeros(self.members + 1, device=self.games.device, dtype=self.games.dtype)
        count = spare.index_add(0, index, counted)[:-1]
        wins = spare.index_add(0, index, counted * won.to(counted.dtype))[:-1]
        draws = spare.index_add(0, index, counted * drawn.to(counted.dtype))[:-1]
        factor = self.decay**count
        added = (1.0 - factor) / (1.0 - self.decay)
        per_game = added / count.clamp(min=1.0)
        self.games = self.games * factor + added
        self.ended = self.ended + count
        self.decided = self.decided + count - draws
        self.wins = self.wins * factor + wins * per_game
        self.draws = self.draws * factor + draws * per_game
        if self.lopsided and split is not None:
            score = counted * (won.to(counted.dtype) + 0.5 * drawn.to(counted.dtype))
            target = self.lopsided_config.lopsided_target
            excess = spare.index_add(0, index, score - counted * target)
            self.handicap = (self.handicap + self.handicap_step * excess[:-1]).clamp(
                0.0, self.handicap_top
            )
            rungs = len(self.rungs)
            flat = index * rungs + split
            spare_rungs = torch.zeros(
                (self.members + 1) * rungs, device=self.games.device, dtype=self.games.dtype
            )
            shape = self.split_games.shape
            self.split_games = self.split_games + spare_rungs.index_add(0, flat, counted)[
                : self.members * rungs
            ].view(shape)
            self.split_score = self.split_score + spare_rungs.index_add(0, flat, score)[
                : self.members * rungs
            ].view(shape)

    LOPSIDED_TALLIES = ("handicap", "split_dealt", "split_games", "split_score")

    def tally_names(self) -> tuple[str, ...]:
        """The tallies `tallies`, `merge` and `membership` carry: TALLIES, then with the
        lopsided league LOPSIDED_TALLIES."""
        return self.TALLIES + (self.LOPSIDED_TALLIES if self.lopsided else ())

    TALLIES = ("games", "wins", "draws", "ended", "decided", "dealt")

    def tallies(self) -> dict[str, Tensor]:
        """Copies of the tallies (TALLIES), for `merge` after the next collect."""
        return {name: getattr(self, name).clone() for name in self.tally_names()}

    def merge(self, previous: dict[str, Tensor], sum_many) -> None:
        """Data-parallel: the tallies of every process's games since `previous` (`tallies`,
        the same on every process), on every process. Each process's new games add their
        decayed weights (its tallies less `previous` decayed by its own games, n); the
        previous tallies decay by the run's games, decay ** (sum n / processes) (the per-game
        decay is league_decay ** processes); `ended`, `decided` and `dealt` add up. `sum_many`
        (bnb.learn.parallel.DataParallel.sum_many) sums over the processes."""
        count = self.ended - previous["ended"]
        kept = self.decay**count
        count, games, wins, draws, decided, dealt = sum_many(
            [
                count,
                self.games - previous["games"] * kept,
                self.wins - previous["wins"] * kept,
                self.draws - previous["draws"] * kept,
                self.decided - previous["decided"],
                self.dealt - previous["dealt"],
            ]
        )
        factor = self.decay ** (count / self.processes)
        self.games = previous["games"] * factor + games
        self.wins = previous["wins"] * factor + wins
        self.draws = previous["draws"] * factor + draws
        self.ended = previous["ended"] + count
        self.decided = previous["decided"] + decided
        self.dealt = previous["dealt"] + dealt
        if self.lopsided:
            # Each process's handicap steps and per-rung counts since `previous` add up.
            changes = sum_many(
                [getattr(self, name) - previous[name] for name in self.LOPSIDED_TALLIES]
            )
            for name, change in zip(self.LOPSIDED_TALLIES, changes, strict=True):
                setattr(self, name, previous[name] + change)
            self.handicap = self.handicap.clamp(0.0, self.handicap_top)

    def membership(self) -> Tensor:
        """(1-D float) the pool's members and snapshots: present, each snapshot member's
        steps (-1 for none), the snapshots taken, the tallies (for DataParallel.agree)."""
        steps = [float(self.snapshot_step.get(member, -1)) for member in range(self.members)]
        return torch.cat(
            [
                self.present.double().cpu(),
                torch.tensor(steps + [float(self.taken)], dtype=torch.float64),
                *(getattr(self, name).double().cpu().flatten() for name in self.tally_names()),
            ]
        )

    # ---- slots (host side)

    def slot_rows(self, slot: Tensor) -> list[int]:
        """Rows (league environments) per slot entry (the S network slots, then the scripted
        ones), from the carry's `slot` (L,): one host read."""
        counts = torch.zeros(self.entries, dtype=torch.long, device=slot.device)
        counts.index_add_(0, slot.clamp(min=0), (slot >= 0).long())
        return counts.tolist()

    def listed(self, member: int) -> list[int]:
        """A network member's slots in routing order: loaded, then closing, each by index."""
        return [
            slot
            for state in (LOADED, CLOSING)
            for slot in range(self.slot_count)
            if self.slot_state[slot] == state and self.slot_holder[slot] == member
        ]

    def _loaded(self, member: int) -> list[int]:
        return [
            slot
            for slot in range(self.slot_count)
            if self.slot_state[slot] == LOADED and self.slot_holder[slot] == member
        ]

    def _free_slots(self) -> list[int]:
        return [slot for slot in range(self.slot_count) if self.slot_state[slot] == FREE]

    def _sync(self) -> None:
        """The device tables (member_capacity, member_slots, slot_network) from the host
        state, copied in place."""
        present = self.present.tolist()
        capacity = [0] * self.members
        routes = [[0] * self.slot_count for _ in range(self.members)]
        for member in range(self.members):
            if self.kinds[member] in (SCRIPTED_KIND, PERSONA_KIND):
                routes[member] = [self.scripted_entry(member)] * self.slot_count
                capacity[member] = self.league_envs if present[member] else 0
                continue
            listed = self.listed(member)
            if listed:
                routes[member] = listed + [listed[-1]] * (self.slot_count - len(listed))
            if present[member]:
                capacity[member] = len(self._loaded(member)) * self.width
        network = [state != FREE for state in self.slot_state]
        network += [False] * (self.entries - self.slot_count)
        self.member_capacity.copy_(torch.tensor(capacity))
        self.member_slots.copy_(torch.tensor(routes))
        self.slot_network.copy_(torch.tensor(network))

    def free_drained(self, rows: list[int]) -> None:
        """Free the closing and draining slots no game plays any more."""
        for slot in range(self.slot_count):
            if self.slot_state[slot] in (CLOSING, DRAINING) and rows[slot] == 0:
                self._free(slot)
        self._collect_stored()

    def _free(self, slot: int) -> None:
        self.slot_state[slot] = FREE
        self.slot_holder[slot] = None
        self.slot_source[slot] = None

    def _source(self, member: int) -> tuple:
        kind = self.kinds[member]
        if kind == SNAPSHOT_KIND:
            return ("snapshot", self.snapshot_step[member])
        return (kind,)

    def _fill(self, slot: int, weights: dict[str, Tensor]) -> None:
        """Copy `weights` into the slot's device buffers (allocated on its first network)."""
        if self.slot_weights[slot] is None:
            self.slot_weights[slot] = {
                name: value.to(self.device, copy=True) for name, value in weights.items()
            }
            return
        for name, value in weights.items():
            self.slot_weights[slot][name].copy_(value)

    def _load(self, member: int, slot: int, weights: dict[str, Tensor]) -> None:
        self._fill(slot, weights)
        self.slot_state[slot] = LOADED
        self.slot_holder[slot] = member
        self.slot_source[slot] = self._source(member)
        self.loads += 1

    def _weights(self, member: int, averages, policy) -> dict[str, Tensor] | None:
        """A member's weights for a new slot: a copy of one it holds, a snapshot's stored
        ones, an average's from `averages` (None when not given)."""
        listed = self.listed(member)
        if listed:
            return self.slot_weights[listed[0]]
        source = self._source(member)
        if source[0] == "snapshot":
            return self.stored[source[1]]
        if averages is None:
            return None
        return stepper_weights(policy, getattr(averages, source[0]))

    def unhoused(self) -> list[int]:
        """Present network members holding no loaded slot (they take no games)."""
        present = self.present.tolist()
        return [
            member
            for member in self.network_members
            if present[member] and not self._loaded(member)
        ]

    def allocate(self, rows: list[int], averages=None, policy=None) -> None:
        """Level 1 (module docstring): house every present network member, then give the
        spare slots to the members most short of their target rows, keeping `reserve` free.
        `rows` per slot entry (slot_rows); `averages` and `policy` give an average's weights
        to its first slot."""
        present = self.present.tolist()
        share = self.probabilities().tolist()
        network = [member for member in self.network_members if present[member]]
        for member in self.unhoused():
            closing = [slot for slot in self.listed(member) if self.slot_state[slot] == CLOSING]
            if closing:
                self.slot_state[closing[0]] = LOADED
                continue
            weights = self._weights(member, averages, policy)
            if weights is None:  # an average between updates: housed after the next one
                continue
            if not self._free_slots():
                self._close_surplus(network, share, rows)
            free = self._free_slots()
            if free:
                self._load(member, free[0], weights)
        if self.width > 0:
            desired = self._desired(network, share)
            for member in network:
                loaded = self._loaded(member)
                for slot in sorted(loaded, key=lambda slot: (rows[slot], -slot))[
                    : max(0, len(loaded) - max(desired[member], 1))
                ]:
                    self._close(slot, rows)
                for slot in self.listed(member):
                    if len(self._loaded(member)) >= desired[member]:
                        break
                    if self.slot_state[slot] == CLOSING:
                        self.slot_state[slot] = LOADED
            while len(self._free_slots()) > self.reserve:
                short = [
                    member for member in network if 0 < len(self._loaded(member)) < desired[member]
                ]
                if not short:
                    break
                member = max(short, key=lambda member: (self._short(member, share), -member))
                self._load(member, self._free_slots()[0], self._weights(member, None, None))
        self._sync()

    def _short(self, member: int, share: list[float], slots: int | None = None) -> float:
        """Rows a member is short of its target share: q L - n C (n its loaded slots, or
        `slots`)."""
        held = len(self._loaded(member)) if slots is None else slots
        return share[member] * self.league_envs - held * self.width

    def _desired(self, network: list[int], share: list[float]) -> dict[int, int]:
        """Loaded slots per present network member: one each, then the spares (all slots but
        the draining ones and the reserve) one at a time to the most short (q L - n C > 0)."""
        draining = sum(state == DRAINING for state in self.slot_state)
        budget = self.slot_count - draining - self.reserve - len(network)
        desired = dict.fromkeys(network, 1)
        while budget > 0 and network:
            member = max(
                network, key=lambda member: (self._short(member, share, desired[member]), -member)
            )
            if self._short(member, share, desired[member]) <= 0:
                break
            desired[member] += 1
            budget -= 1
        return desired

    def _close_surplus(self, network: list[int], share: list[float], rows: list[int]) -> None:
        """No slot is free for a new member: the most served member with two or more loaded
        slots frees one without games, else closes its fewest-rows one (freed once empty)."""
        served = [member for member in network if len(self._loaded(member)) >= 2]
        if not served:
            return
        member = min(served, key=lambda member: (self._short(member, share), -member))
        self._close(min(self._loaded(member), key=lambda slot: (rows[slot], -slot)), rows)

    def _close(self, slot: int, rows: list[int]) -> None:
        """A loaded slot stops counting towards its member's capacity: it frees at once
        without games, else closes (freed once empty)."""
        if rows[slot] == 0:
            self._free(slot)
        else:
            self.slot_state[slot] = CLOSING

    def _start_member(self, member: int) -> None:
        self.present[member] = True
        self.games[member] = 0.0
        self.wins[member] = 0.0
        self.draws[member] = 0.0
        if self.lopsided:
            self.handicap[member] = 0.0
            for name in ("split_dealt", "split_games", "split_score"):
                getattr(self, name)[member] = 0.0

    def start_handicaps(self) -> None:
        """The lopsided controller starts: every member's handicap from its win rate
        (handicap_from_win_rate; an unplayed member's 0.5 gives 0), the step per game
        lopsided_step."""
        self.handicap = torch.where(
            self.present,
            handicap_from_win_rate(self.win_rates(), self.lopsided_config, self.handicap_top),
            0.0,
        )
        self.handicap_step = torch.full_like(self.handicap_step, self.lopsided_config.lopsided_step)

    def _drop(self, member: int, rows: list[int]) -> None:
        """A member leaves the pool: its slots without games free, the others drain (their
        games play on, RETIRED)."""
        self.present[member] = False
        for slot in self.listed(member):
            if rows[slot] == 0:
                self._free(slot)
            else:
                self.slot_state[slot] = DRAINING
                self.slot_holder[slot] = None

    def _collect_stored(self) -> None:
        """Forget the host weights of snapshots neither in the pool nor held by a slot."""
        used = set(self.snapshot_step.values()) | {
            source[1]
            for source in self.slot_source
            if source is not None and source[0] == "snapshot"
        }
        for steps in [steps for steps in self.stored if steps not in used]:
            del self.stored[steps]

    def _persona_table(self, scripted_config: ScriptedConfig) -> Tensor:
        """(1 + personas, rows) float32: the yardstick's values, then each persona's (the rows
        it does not name the yardstick's)."""
        table = [[scripted_config.values[name] for name in self.parameter_rows]]
        for _, named in self.personas:
            values = {**scripted_config.values, **dict(named)}
            table.append([values[name] for name in self.parameter_rows])
        return torch.tensor(table, dtype=torch.float32, device=self.device)

    def open(self, policy, averages, scripted_config: ScriptedConfig | None = None, slot=None):
        """RL's start: the personas and the EMA join the pool (the uniform average too once it
        holds an update) and level 1 loads their slots. `scripted_config` the yardstick
        (default ScriptedConfig(): the parameter table's values are rebuilt around it, in
        place). `slot` the carry's (L,) when games are running (default: none)."""
        if self.opened:
            raise RuntimeError("the league is already open")
        self.template = template(policy)
        if scripted_config is not None:
            self.persona_table.copy_(self._persona_table(scripted_config))
        for index in range(len(self.personas)):
            self._start_member(self.first_persona + index)
        self._start_member(EMA)
        if averages.count > 0:
            self._start_member(UNIFORM)
        self.opened = True
        if self.lopsided:
            self.start_handicaps()
        rows = [0] * self.entries if slot is None else self.slot_rows(slot)
        self.free_drained(rows)
        self.allocate(rows, averages, policy)

    def fix(self, policy, weights: dict[str, Tensor]) -> None:
        """Exploitation's start in place of `open`: the pool becomes the one frozen network
        `weights` (stepper_weights of the policy's architecture), member FIRST_SNAPSHOT
        labelled "target"; the yardstick leaves the pool and no other member joins
        (after_update keeps the pool as it is). Level 1 loads the target's slots."""
        if self.opened:
            raise RuntimeError("the league is already open")
        if self.snapshot_members < 1:
            raise ValueError("exploitation holds the target as a snapshot: snapshot_members >= 1")
        self.template = template(policy)
        expected = set(stepper_weights(policy))
        if set(weights) != expected:
            raise ValueError("the target's weights are not of the learner's architecture")
        self.present.zero_()
        self.stored[TARGET_STEPS] = {
            name: value.detach().to("cpu", copy=True) for name, value in weights.items()
        }
        self.ordinal[FIRST_SNAPSHOT] = 0
        self.snapshot_step[FIRST_SNAPSHOT] = TARGET_STEPS
        self.taken = 1
        self._start_member(FIRST_SNAPSHOT)
        self._freeze()
        self.opened = True
        self.allocate([0] * self.entries)

    def _freeze(self) -> None:
        self.frozen = True
        self.labels[FIRST_SNAPSHOT] = TARGET_LABEL

    def after_update(
        self, policy, averages, steps_before: int, steps_after: int, member: Tensor, slot: Tensor
    ) -> Tensor:
        """After an RL update that took the run from `steps_before` to `steps_after`
        environment steps: the emptied slots free; a snapshot of the live weights joins the
        pool when the schedule has one due, with retention (a dropped member's games RETIRED
        in the returned `member`); the uniform average joins once it holds an update; every
        slot holding an average takes its new weights (an average is one moving player); then
        level 1 (a new member's slot loaded at once). `member`, `slot` the carry's (L,). One
        host read of the rows per slot and one of the tallies."""
        if not self.opened:
            raise RuntimeError("League.open comes before the first after_update (RL's start)")
        rows = self.slot_rows(slot)
        self.free_drained(rows)
        if self.frozen:
            self.allocate(rows)
            return member
        if self.schedule.due(steps_before, steps_after):
            ordinals = [*self.ordinal.values(), self.taken]  # the new snapshot's ordinal last
            kept = retained(ordinals, self.recent, self.history_from, self.snapshot_members)
            for dropped in [m for m, ordinal in self.ordinal.items() if ordinal not in kept]:
                self._drop(dropped, rows)
                del self.ordinal[dropped], self.snapshot_step[dropped]
                member = torch.where(member == dropped, torch.full_like(member, RETIRED), member)
            index = next(
                m for m in range(FIRST_SNAPSHOT, self.first_persona) if m not in self.ordinal
            )
            weights = {
                name: value.to("cpu", copy=True) for name, value in stepper_weights(policy).items()
            }
            self.stored[steps_after] = weights
            if self.snapshot_directory is not None and self.writes_snapshots:
                save_snapshot(self.snapshot_directory, steps_after, weights)
            self.ordinal[index] = self.taken
            self.snapshot_step[index] = steps_after
            self.taken += 1
            self._start_member(index)
            self._collect_stored()
        if averages.count > 0 and not bool(self.present[UNIFORM]):
            self._start_member(UNIFORM)
        for which in ("ema", "uniform"):
            slots = [index for index, source in enumerate(self.slot_source) if source == (which,)]
            if slots:
                weights = stepper_weights(policy, getattr(averages, which))
                for held in slots:
                    self._fill(held, weights)
        self.allocate(rows, averages, policy)
        return member

    def part_width(self, league_envs: int) -> int:
        """A batch's row capacity per network slot: C = ceil(capacity_factor * L / S), at most
        L (the same every segment of a run)."""
        return min(league_envs, math.ceil(self.capacity_factor * league_envs / self.slot_count))

    def prepare(self, league_envs: int, slot: Tensor) -> None:
        """Before a segment: set the capacity (C = ceil(capacity_factor * L / S), the same
        every segment of a run), free the emptied slots, run level 1 and build the network
        table (NetworkTable) of the network slots holding weights on W = C rows (None while
        there are none: every league game scripted). One host read (the rows per slot)."""
        rows = self.slot_rows(slot)
        width = self.part_width(league_envs)
        self.part_envs = self.part_widths = None
        self._prepare(league_envs, width, rows, [(rows, width)])

    def prepare_parts(self, league_envs: list[int], slots: list[Tensor]) -> None:
        """prepare for league games held in several batches (packed games, bnb.learn.packing:
        one batch per team size), each with its own row capacity per slot C_k (part_width of
        its L_k) and table width; level 1 reads the batches' rows together, L = sum L_k and C =
        sum C_k (a slot's rows over every batch). PartLeague draws and routes one batch's
        games. One host read per batch."""
        widths = [self.part_width(envs) for envs in league_envs]
        part_rows = [self.slot_rows(slot) for slot in slots]
        rows = [sum(counts) for counts in zip(*part_rows, strict=True)]
        self.part_envs, self.part_widths = list(league_envs), widths
        self.part_capacity = [
            torch.full((), width, dtype=torch.long, device=self.device) for width in widths
        ]
        self.part_positions = [torch.arange(width, device=self.device) for width in widths]
        self._prepare(
            sum(league_envs), sum(widths), rows, list(zip(part_rows, widths, strict=True))
        )

    def _prepare(
        self, league_envs: int, width: int, rows: list[int], parts: list[tuple[list[int], int]]
    ) -> None:
        """prepare's work for L = `league_envs` at C = `width` with `rows` per slot entry;
        `parts` each batch's rows per slot and its own width (no slot may hold more)."""
        self.width, self.league_envs = width, league_envs
        self.capacity.fill_(width)
        self.free_drained(rows)
        orphans = [
            index
            for index in range(self.slot_count)
            if rows[index] and self.slot_state[index] == FREE
        ]
        if orphans:
            raise RuntimeError(f"league slots {orphans} have games but are free")
        self.allocate(rows)
        if self.frozen:
            held = len(self._loaded(FIRST_SNAPSHOT)) * width
            if held < league_envs:
                raise RuntimeError(
                    f"the target's slots hold {held} rows, fewer than the {league_envs} league "
                    "environments (raise league_spare_slots or league_capacity_factor)"
                )
        networks = [index for index in range(self.slot_count) if self.slot_state[index] != FREE]
        if not networks or league_envs == 0:
            self.table = None
            return
        for part_rows, part_width in parts:
            over = [index for index in networks if part_rows[index] > part_width]
            if over:
                raise RuntimeError(
                    f"league slots {over} hold {[part_rows[index] for index in over]} rows, "
                    f"more than the table width {part_width} (level 2 never deals past it)"
                )
        filler = self.slot_weights[networks[0]]
        held = [
            filler if self.slot_weights[index] is None else self.slot_weights[index]
            for index in range(self.slot_count)
        ]
        linear = linear_weights(self.template) if self.bf16 else set()
        stacked = {
            name: torch.stack([weights[name] for weights in held]).to(
                torch.bfloat16 if name in linear else filler[name].dtype
            )
            for name in filler
        }
        self.table = NetworkTable(
            networks,
            *split_weights(self.template, stacked),
            torch.arange(width, device=self.device),
            self.slot_count,
        )

    def summary(self) -> dict:
        """Host numbers for the update's line: loaded network slots by kind, closing and
        draining slots, the present network members without a slot, the scripted (yardstick
        and personas) share of the games dealt so far and the loads so far."""
        by_kind: dict[str, int] = {}
        for member, count in enumerate(self.held()):
            if member in self.network_members:
                by_kind[self.kinds[member]] = by_kind.get(self.kinds[member], 0) + count
        dealt = self.dealt.tolist()
        scripted = sum(
            count
            for member, count in enumerate(dealt)
            if self.kinds[member] in (SCRIPTED_KIND, PERSONA_KIND)
        )
        return {
            "loaded": by_kind,
            "closing": sum(state == CLOSING for state in self.slot_state),
            "draining": sum(state == DRAINING for state in self.slot_state),
            "unhoused": len(self.unhoused()),
            "scripted_dealt": scripted / max(1.0, sum(dealt)),
            "loads": self.loads,
        }

    def metrics(self, previous_dealt: list[float] | None = None) -> dict[str, float]:
        """Per present member, by label (yardstick, ema, uniform, snapshot<k>, the personas;
        a snapshot label's member changes as retention replaces it: `league/snapshot_steps`):
        `league/win_rate/<label>` (the live policy's, draws as half), `league/target_share/
        <label>` (PFSP), `league/games/<label>` (the decayed tally), `league/slots/<label>`
        (a network member's loaded slots; scripted members hold none), `league/dealt_share/
        <label>` (the games dealt since `previous_dealt`, League.dealt's values then, else
        since the start); `league/share_distance` (the total variation between those dealt
        shares and the target shares now, 1/2 sum |dealt - target|) and
        `league/sampling_entropy` (of the target shares, over ln of the members present).
        One host read."""
        present = self.present
        stacked = torch.stack(
            [present.float(), self.win_rates(), self.probabilities(), self.games, self.dealt]
        ).tolist()
        flags, rates, targets, games, dealt = stacked
        if previous_dealt is not None:
            dealt = [now - before for now, before in zip(dealt, previous_dealt, strict=True)]
        total = sum(value for value, flag in zip(dealt, flags, strict=True) if flag)
        held = self.held()
        out: dict[str, float] = {}
        entropy, count, distance = 0.0, 0, 0.0
        for member, flag in enumerate(flags):
            if not flag:
                continue
            label = self.labels[member]
            out[f"league/win_rate/{label}"] = rates[member]
            out[f"league/target_share/{label}"] = targets[member]
            out[f"league/games/{label}"] = games[member]
            if member in self.network_members:
                out[f"league/slots/{label}"] = float(held[member])
            if total > 0:
                out[f"league/dealt_share/{label}"] = dealt[member] / total
                distance += abs(dealt[member] / total - targets[member])
            if member in self.snapshot_step:
                out[f"league/snapshot_steps/{label}"] = float(self.snapshot_step[member])
            if targets[member] > 0:
                entropy -= targets[member] * math.log(targets[member])
            count += 1
        if total > 0:
            out["league/share_distance"] = distance / 2
        if count > 1:
            out["league/sampling_entropy"] = entropy / math.log(count)
        return out

    def rung_names(self) -> list[str]:
        """Each rung as "<live>v<league>"."""
        return [f"{live}v{league}" for live, league in self.rungs]

    def lopsided_metrics(self, previous: dict[str, list] | None = None) -> dict[str, float]:
        """The lopsided league per present member, by label: `lopsided/handicap/<label>` (h,
        doublings), `lopsided/ship_ratio/<label>` (2^h), `lopsided/split_share/<label>/<rung>`
        (the games dealt since `previous`, lopsided_snapshot's, else since the start) and
        `lopsided/win_rate/<label>/<rung>` (the score per game ended at that rung, since the
        start; absent before one ended); over every member `lopsided/split_share/<rung>`,
        `lopsided/win_rate/<rung>` and `lopsided/occupied_slot_share` (the dealt games' ships
        over the slots, by games). One host read."""
        if not self.lopsided:
            return {}
        flags = self.present.tolist()
        handicap = self.handicap.tolist()
        dealt, games, score = (
            getattr(self, name).tolist() for name in ("split_dealt", "split_games", "split_score")
        )
        if previous is not None:
            dealt = [
                [now - before for now, before in zip(row, old, strict=True)]
                for row, old in zip(dealt, previous["split_dealt"], strict=True)
            ]
        names = self.rung_names()
        out: dict[str, float] = {}
        totals = [0.0] * len(names)
        ended, scored = [0.0] * len(names), [0.0] * len(names)
        for member, flag in enumerate(flags):
            if not flag:
                continue
            label = self.labels[member]
            out[f"lopsided/handicap/{label}"] = handicap[member]
            out[f"lopsided/ship_ratio/{label}"] = 2.0 ** handicap[member]
            member_total = sum(dealt[member])
            for rung, name in enumerate(names):
                totals[rung] += dealt[member][rung]
                ended[rung] += games[member][rung]
                scored[rung] += score[member][rung]
                if member_total > 0:
                    out[f"lopsided/split_share/{label}/{name}"] = dealt[member][rung] / member_total
                if games[member][rung] > 0:
                    out[f"lopsided/win_rate/{label}/{name}"] = (
                        score[member][rung] / games[member][rung]
                    )
        whole = sum(totals)
        slots = 2 * self.rungs[0][0]
        if whole > 0:
            occupied = 0.0
            for rung, name in enumerate(names):
                out[f"lopsided/split_share/{name}"] = totals[rung] / whole
                occupied += totals[rung] / whole * sum(self.rungs[rung]) / slots
            out["lopsided/occupied_slot_share"] = occupied
        for rung, name in enumerate(names):
            if ended[rung] > 0:
                out[f"lopsided/win_rate/{name}"] = scored[rung] / ended[rung]
        return out

    def lopsided_snapshot(self) -> dict[str, list] | None:
        """The per-rung dealt counts now (lopsided_metrics' `previous`); None when off."""
        return {"split_dealt": self.split_dealt.tolist()} if self.lopsided else None

    def lopsided_line(self) -> str:
        """The update line's lopsided part: per present member its label, ship ratio 2^h and
        win rate (League.win_rates), "label ratio:rate"."""
        flags = self.present.tolist()
        ratios = (2.0**self.handicap).tolist()
        rates = self.win_rates().tolist()
        return " ".join(
            f"{self.labels[member]} {ratios[member]:.2f}:{rates[member]:.2f}"
            for member, flag in enumerate(flags)
            if flag
        )

    # ---- checkpoints

    TENSORS = (
        "present",
        "games",
        "wins",
        "draws",
        "ended",
        "decided",
        "dealt",
        "member_capacity",
        "member_slots",
        "slot_network",
        "slot_persona",
        "capacity",
    )

    def state(self) -> dict:
        """The league's checkpoint state. Slot weights are not in it (rebuilt on load: the
        averages' from the averages, a snapshot's from its host weights); the snapshots'
        host weights are, unless written to `snapshot_directory` (then None: read back from
        there)."""
        lopsided = {}
        if self.lopsided:
            lopsided = {
                name: getattr(self, name) for name in (*self.LOPSIDED_TALLIES, "handicap_step")
            }
            lopsided["rungs"] = self.rungs
        return {
            **{name: getattr(self, name) for name in self.TENSORS},
            **lopsided,
            "persona_table": self.persona_table,
            "parameter_rows": self.parameter_rows,
            "slot_state": list(self.slot_state),
            "slot_holder": list(self.slot_holder),
            "slot_source": list(self.slot_source),
            "ordinal": dict(self.ordinal),
            "snapshot_step": dict(self.snapshot_step),
            "stored": {
                steps: None if self._on_disk(steps) else weights
                for steps, weights in self.stored.items()
            },
            "taken": self.taken,
            "loads": self.loads,
            "opened": self.opened,
            "frozen": self.frozen,
            "width": self.width,
            "league_envs": self.league_envs,
        }

    def _on_disk(self, steps: int) -> bool:
        """Whether a stored snapshot's weights are in `snapshot_directory` (then a state()
        names them without weights)."""
        return (
            self.snapshot_directory is not None
            and snapshot_path(self.snapshot_directory, steps).exists()
        )

    def load(self, state: dict, policy, averages, directory: Path | None = None) -> None:
        """Restore a state(); the snapshots it names without weights are read from `directory`
        (and written to `snapshot_directory` when that lacks them: a resume into another run
        directory). `averages` (already loaded) give the averages' slots back. A checkpoint
        from before option 3 (2026-11-29: K loaded slots, debts) does not load."""
        if "member_slots" not in state:
            raise ValueError(
                "a league checkpoint from before resident members (option 3) does not load"
            )
        for name in self.TENSORS:
            setattr(self, name, state[name].to(self.device).clone())
        self.persona_table = state["persona_table"].to(self.device).clone()
        self.parameter_rows = tuple(state["parameter_rows"])
        self.slot_state = list(state["slot_state"])
        self.slot_holder = list(state["slot_holder"])
        self.slot_source = [
            None if source is None else tuple(source) for source in state["slot_source"]
        ]
        self.ordinal, self.snapshot_step = dict(state["ordinal"]), dict(state["snapshot_step"])
        self.taken, self.loads = state["taken"], state["loads"]
        self.opened, self.width = state["opened"], state["width"]
        self.league_envs = state["league_envs"]
        if state.get("frozen", False):
            self._freeze()
        if self.lopsided:
            if "handicap" in state:
                # The checkpoint's rungs, or the first of these (a fork that adds rungs on
                # top: its games' rung indices keep their meaning, the new rungs' per-rung
                # tallies start at 0).
                saved = tuple(tuple(rung) for rung in state["rungs"])
                if self.rungs[: len(saved)] != saved:
                    raise ValueError(
                        f"the checkpoint's lopsided rungs {state['rungs']} are neither "
                        f"{self.rungs} nor their first rungs"
                    )
                for name in ("handicap", "handicap_step"):
                    setattr(self, name, state[name].to(self.device).clone())
                for name in self.LOPSIDED_TALLIES[1:]:
                    tally = torch.zeros_like(getattr(self, name))
                    tally[:, : len(saved)] = state[name].to(self.device)
                    setattr(self, name, tally)
            elif self.opened:  # a fork onto a pool that played without the controller
                self.start_handicaps()
        self.template = template(policy)
        self.stored = {}
        for steps, weights in state["stored"].items():
            if weights is None:
                weights = load_snapshot(directory, steps, "cpu")
            if (
                self.snapshot_directory is not None
                and self.writes_snapshots
                and not snapshot_path(self.snapshot_directory, steps).exists()
            ):
                save_snapshot(self.snapshot_directory, steps, weights)
            self.stored[steps] = weights
        self.slot_weights = [None] * self.slot_count
        for slot, source in enumerate(self.slot_source):
            if source is None:
                continue
            if source[0] == "snapshot":
                self._fill(slot, self.stored[source[1]])
            else:
                self._fill(slot, stepper_weights(policy, getattr(averages, source[0])))


SNAPSHOTS = "snapshots"


def snapshot_path(directory: Path, steps: int) -> Path:
    return Path(directory) / f"{steps:012d}.pt"


def save_snapshot(directory: Path, steps: int, weights: dict[str, Tensor]) -> None:
    """A snapshot's weights (in their training dtype), written once, atomically."""
    path = snapshot_path(directory, steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(weights, temporary)
    temporary.replace(path)


def load_snapshot(directory: Path | None, steps: int, device) -> dict[str, Tensor]:
    if directory is None:
        raise FileNotFoundError(
            f"snapshot {steps} is not in the checkpoint and no snapshot directory is given"
        )
    return torch.load(snapshot_path(directory, steps), map_location=device, weights_only=True)


class PartLeague:
    """One batch's view of a League whose league games are held in several batches (packed
    games, bnb.learn.packing; League.prepare_parts): the same members, tallies, slots and
    weights, with the batch's own row capacity per slot C_k. `draw` caps a network member at
    its loaded slots x C_k rows of this batch (a scripted member at L_k) and routes the
    batch's games over its slots by C_k; `table` is the league's with this batch's W_k = C_k
    rows per slot. What the rollout reads of a league (rollout.redeal, league_actions,
    scripted_rows, advance) and nothing else."""

    lopsided = False

    def __init__(self, league: League, part: int):
        self.league, self.part = league, part

    @property
    def template(self):
        return self.league.template

    @property
    def slot_network(self) -> Tensor:
        return self.league.slot_network

    @property
    def slot_persona(self) -> Tensor:
        return self.league.slot_persona

    @property
    def persona_table(self) -> Tensor:
        return self.league.persona_table

    @property
    def parameter_rows(self) -> tuple[str, ...]:
        return self.league.parameter_rows

    @property
    def table(self) -> NetworkTable | None:
        table = self.league.table
        if table is None:
            return None
        return dataclasses.replace(table, positions=self.league.part_positions[self.part])

    def record(self, *arguments) -> None:
        self.league.record(*arguments)

    def capacity(self) -> Tensor:
        """(members,) long: the rows each member may hold in this batch."""
        league = self.league
        width, part_width = max(1, league.width), league.part_widths[self.part]
        loaded = torch.div(league.member_capacity, width, rounding_mode="floor")
        scripted = (league.member_capacity > 0).long() * league.part_envs[self.part]
        return torch.where(league.scripted, scripted, loaded * part_width)

    def draw(self, member: Tensor, slot: Tensor, done: Tensor, generator) -> tuple[Tensor, Tensor]:
        """League.draw over this batch's league games (L_k,) within its capacities."""
        league = self.league
        drawn = member_draws(
            league.probabilities(), self.capacity(), league.scripted, member, done, generator
        )
        league.dealt = league.dealt.index_add(0, drawn, done.to(league.dealt.dtype))
        new_member = torch.where(done, drawn, member)
        return new_member, member_routes(
            new_member, slot, league.member_slots, league.part_capacity[self.part]
        )


def pfsp(win_rate: Tensor, present: Tensor, floor: float) -> Tensor:
    """(members,) (1 - floor) * (1 - p)^2 / sum + floor / present over the members present;
    uniform in place of the first part when its weights sum below 1e-10."""
    present = present.to(win_rate.dtype)
    uniform = present / present.sum()
    weight = (1.0 - win_rate) ** 2 * present
    total = weight.sum()
    prioritised = torch.where(total > 1e-10, weight / total.clamp(min=1e-10), uniform)
    return (1.0 - floor) * prioritised + floor * uniform


def sample_categorical(weight: Tensor, count: int, generator) -> Tensor:
    """`count` independent draws (long) from the categorical with unnormalised `weight`
    (K,) by the inverse CDF (no host read; a zero weight is never drawn)."""
    cumulative = weight.cumsum(0)
    uniform = torch.rand(count, dtype=weight.dtype, **random_keywords(generator, weight.device))
    point = uniform * cumulative[-1]
    return torch.searchsorted(cumulative, point, right=True).clamp(max=weight.shape[0] - 1)


def accept(draw: Tensor, wanted: Tensor, free: Tensor, slots: int) -> tuple[Tensor, Tensor]:
    """Of the draws `draw` (L,) where `wanted` (L,) bool, those within their entry's `free`
    rows (slots,), earlier environments first: (accepted (L,) bool, rows taken (slots,))."""
    one_hot = functional.one_hot(draw, slots) * wanted[:, None].long()
    rank = one_hot.cumsum(0).gather(1, draw[:, None]).squeeze(1)  # 1 for a slot's first draw
    accepted = wanted & (rank <= free.index_select(0, draw))
    taken = (functional.one_hot(draw, slots) * accepted[:, None].long()).sum(0)
    return accepted, taken


def member_draws(
    target: Tensor, capacity: Tensor, scripted: Tensor, member: Tensor, done: Tensor, generator
) -> Tensor:
    """(L,) a member for every league environment (meaningful where `done`), level 2: by the
    `target` shares (members,) over the members with a free row of their `capacity`
    (members,) long (the rows held are the environments not `done` of a member, RETIRED
    ones held by none): accepted within the free rows (earlier environments first), the rest
    drawn once more over those still free, then by the shares of the `scripted` (members,)
    bool members, which never fill."""
    members = target.shape[0]
    holding = ~done & (member >= 0)
    held = (functional.one_hot(member.clamp(min=0), members) * holding[:, None].long()).sum(0)
    free = (capacity - held).clamp(min=0)
    count = member.shape[0]
    chosen = torch.zeros_like(member)
    wanted = done
    for _ in range(2):
        draw = sample_categorical(target * (free > 0), count, generator)
        accepted, taken = accept(draw, wanted, free, members)
        chosen = torch.where(accepted, draw, chosen)
        free = free - taken
        wanted = wanted & ~accepted
    rest = sample_categorical(target * scripted, count, generator)
    return torch.where(wanted, rest, chosen)


def member_routes(member: Tensor, slot: Tensor, member_slots: Tensor, capacity: Tensor) -> Tensor:
    """(L,) the slot entry of every league environment: a present member's k-th row (in
    environment order, from 0) in its slot member_slots[member, k // C] (C = `capacity`, a
    0-d long; the last column past the table); a RETIRED one (member < 0) keeps `slot`."""
    members, columns = member_slots.shape
    valid = member >= 0
    owner = member.clamp(min=0)
    counts = functional.one_hot(owner, members) * valid[:, None].long()
    rank = counts.cumsum(0).gather(1, owner[:, None]).squeeze(1) - 1
    column = (rank.clamp(min=0) // capacity.clamp(min=1)).clamp(max=columns - 1)
    routed = member_slots.flatten().index_select(0, owner * columns + column)
    return torch.where(valid, routed, slot)


# ---- the lopsided league (LearnConfig.lopsided_splits; src/bnb/learn/NOTES.md "Lopsided league")


def lopsided_rungs(config: LearnConfig) -> tuple[tuple[int, int], ...]:
    """The lopsided league's rungs as (live ships, league ships): rung 0 the run's own deal
    (team_size_maximum a side), then LearnConfig.lopsided_splits; empty with the feature off.
    Each split keeps the live side at 1 to team_size_maximum ships (the teacher record's rows
    per seat), the game within the run's 2 x team_size_maximum slots, the league side larger
    and its ratio at most lopsided_ratio_maximum; the ratios rise rung by rung."""
    if not config.lopsided_splits:
        return ()
    if not config.equal_teams:
        raise ValueError("lopsided_splits needs equal_teams: rung 0 is an even deal")
    if config.lopsided_spread < 0.0:
        raise ValueError(f"lopsided_spread {config.lopsided_spread} must be at least 0")
    largest = config.team_size_maximum
    rungs = [(largest, largest)]
    for split in config.lopsided_splits:
        live, league = (int(count) for count in split)
        if not 1 <= live <= largest:
            raise ValueError(f"lopsided split {split}: the live side needs 1 to {largest} ships")
        if live + league > 2 * largest:
            raise ValueError(f"lopsided split {split}: more than the {2 * largest} slots")
        if league <= live:
            raise ValueError(f"lopsided split {split}: the league side must be the larger")
        if league / live > config.lopsided_ratio_maximum + 1e-9:
            raise ValueError(
                f"lopsided split {split}: ratio {league / live:.3g} above "
                f"lopsided_ratio_maximum {config.lopsided_ratio_maximum}"
            )
        previous_live, previous_league = rungs[-1]
        if league / live <= previous_league / previous_live:
            raise ValueError(f"lopsided split {split}: the rungs' ratios must rise")
        rungs.append((live, league))
    return tuple(rungs)


def rung_log_ratios(rungs: tuple[tuple[int, int], ...], device=None) -> Tensor:
    """(K,) float32 each rung's log2 ship ratio (league / live)."""
    return torch.tensor(
        [math.log2(league / live) for live, league in rungs], dtype=torch.float32, device=device
    )


def rung_weights(handicap: Tensor, log_ratios: Tensor) -> Tensor:
    """(..., K) each rung's share for handicaps `handicap` (...,) in doublings: the two rungs
    around h by linear interpolation in log2 ratio (so the expected log2 ratio is h), all on
    the nearest end past the rungs."""
    count = log_ratios.shape[0]
    lower, fraction = lower_rung(handicap, log_ratios)
    weights = functional.one_hot(lower, count).to(handicap.dtype) * (1.0 - fraction)[..., None]
    upper = (lower + 1).clamp(max=count - 1)
    return weights + functional.one_hot(upper, count).to(handicap.dtype) * fraction[..., None]


def lower_rung(handicap: Tensor, log_ratios: Tensor) -> tuple[Tensor, Tensor]:
    """The rung at or below each handicap (...,) long (at most K - 2) and the fraction of the
    way to the next one (...,) in [0, 1]."""
    count = log_ratios.shape[0]
    lower = (handicap[..., None] >= log_ratios[1:]).sum(-1).clamp(max=count - 2)
    low, high = log_ratios[lower], log_ratios[lower + 1]
    fraction = ((handicap - low) / (high - low)).clamp(0.0, 1.0)
    return lower, fraction


def spread_handicap(handicap: Tensor, spread: float, top: float, generator) -> Tensor:
    """Each game's handicap (...,): h + Normal(0, spread) within [0, top]; `handicap` itself
    at spread 0 (no draw from the generator)."""
    if spread == 0.0:
        return handicap
    noise = torch.randn(
        handicap.shape, dtype=handicap.dtype, **random_keywords(generator, handicap.device)
    )
    return (handicap + spread * noise).clamp(0.0, top)


def handicap_from_win_rate(win_rate: Tensor, config: LearnConfig, top: float) -> Tensor:
    """The handicap (doublings) a win rate implies at lopsided_elo_per_doubling Elo per
    doubling of the ship ratio: 400 log10(p / (1 - p)) / that, p within [0.5, 0.995], within
    [0, top]."""
    rate = win_rate.clamp(0.5, 0.995)
    elo = 400.0 * torch.log10(rate / (1.0 - rate))
    return (elo / config.lopsided_elo_per_doubling).clamp(0.0, top)
