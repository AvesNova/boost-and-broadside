"""Packed games (lean/learn/NOTES.md "Packed games"): a size mix (LearnConfig.size_mix) with
several small games in one network row, so the network has no empty ship slot.

Each team size is simulated in its own batch (a part: its own game state, deals, scripted
agent, league games and redeals, lean.learn.rollout's functions at the part's sizes). Before
the live policy's forward pass the seats are gathered into packed rows of
2 x team_size_maximum ship slots, team_size_maximum / size games a row, and after it the
outputs are split again; the records go to the rollout store in the packed rows, per ship
slot (the returns, advantages and losses are per ship, per game: `done` per slot, the fallen
ships' team values per game).

A part's environments come in groups of g = team_size_maximum / size consecutive
environments, one group per learner row (and one more per self-play group, the other team's
seats). The games of a group share the row's F field slots, the arena centre, the position
offset and the learner team (one observation frame), and each game uses its own subset of the
row's fields: whole point-symmetric pairs (and the centre slot for an odd count), its count
drawn as lean.game.core.draw_fields draws counts. A game's physics and sight see only its
subset (the other slots are parked in its state), and its ships attend only its subset's
field slots (the packed observation's field_mask is per game). A finished game is dealt on
the tick it ends (rollout.grouped_deal, NextEpisodes.group_games): the row's field pairs no
live game uses are redrawn, then the game draws a fresh subset of the row's pairs
(lean.game.core.regroup_fields); fields in use by a live game never change, and no game waits
for another. Groups of one game (g = 1, the largest size) are dealt as without packing, a
fresh map per game. League opponents are not packed: each part's league games play their
member's network at the part's own size (rows of 2 x size ship slots, PartLeague's
capacities), so each game draws its own member.

Layouts (LearnConfig.packing): "fixed_row", every row G = team_size_maximum game tokens (one
shape: a row of fewer games leaves the rest unused, never attended); "row_per_size", each
part's rows only its own g game tokens (one shape per part). The store keeps G per row
either way; with "row_per_size" the update's micro-batches are each one part's views
(RolloutStore.batch_index) and the forward reads the part's g.
"""

import dataclasses
from dataclasses import dataclass
from fractions import Fraction

import torch
from torch import Tensor

from lean import game, scripted
from lean.contract import Obs, random_keywords, whole_state
from lean.learn.config import LearnConfig, check_size_mix, size_mix_sizes, size_mix_weights
from lean.learn.pool import PartLeague
from lean.learn.returns import ValueSupport, fallen_team_values, value_support
from lean.learn.rewards import blank_ledger
from lean.learn.rollout import (
    CollectCarry,
    Decision,
    HorizonTargets,
    NextEpisodes,
    Opponent,
    Rollout,
    assemble_hit_labels,
    chunked_step,
    draw_members,
    draw_next_episodes,
    fallen,
    scripted_moves,
    scripted_rows,
    seats,
)
from lean.model import Packing, draw_position_offset
from lean.model.agent import agent_step, seat_view
from lean.model.value import decode_value

# The observation's per-slot fields (packed by reshaping a row's seats' slots side by side).
SLOT_FIELDS = ("ship", "pos", "heading", "key_mask", "own", "visible", "since_seen", "pending")
# Per-slot records of a tick (advance's and the decision's), packed like SLOT_FIELDS.
SLOT_RECORDS = (
    "reward",
    "next_state",
    "next_valid",
    "horizon_valid",
    "event_valid",
    "observed",
    "fallen",
)


@dataclass(frozen=True)
class Part:
    """One team size of a packed size mix: `groups` environment groups (one learner row each)
    of `games` games, `self_play_groups` of them self-play (one more row each, the other
    team's seats)."""

    team_size: int
    groups: int
    games: int
    self_play_groups: int

    @property
    def slots(self) -> int:
        """Ship slots of one of the part's games (both teams)."""
        return 2 * self.team_size

    @property
    def envs(self) -> int:
        return self.groups * self.games

    @property
    def self_play(self) -> int:
        """Self-play environments (the first ones)."""
        return self.self_play_groups * self.games

    @property
    def league_envs(self) -> int:
        return self.envs - self.self_play

    @property
    def seats(self) -> int:
        return self.envs + self.self_play

    @property
    def rows(self) -> int:
        """Packed rows: one per group, one more per self-play group."""
        return self.groups + self.self_play_groups


@dataclass
class PackLayout:
    """The packed rows of a run: its parts in the size mix's order, each part's rows
    consecutive (its learner rows, then its self-play groups' other rows). `slots` N per row
    (2 x team_size_maximum), `games` G game tokens per row in the store, `mode` the layout
    (LearnConfig.packing)."""

    parts: tuple[Part, ...]
    slots: int
    games: int
    mode: str

    @property
    def rows(self) -> int:
        return sum(part.rows for part in self.parts)

    @property
    def envs(self) -> int:
        """Environments over every part."""
        return sum(part.envs for part in self.parts)

    def row_starts(self) -> list[int]:
        """Each part's first row."""
        starts, row = [], 0
        for part in self.parts:
            starts.append(row)
            row += part.rows
        return starts

    def part_of_row(self, row: int) -> int:
        """The part of packed row `row` (0 to rows - 1)."""
        for index, start in reversed(list(enumerate(self.row_starts()))):
            if row >= start:
                return index
        raise ValueError(f"row {row} is before the first part")

    def call_games(self, part: int) -> int:
        """Game tokens of the part's rows in the forward pass: G with "fixed_row", the part's
        own games with "row_per_size"."""
        return self.games if self.mode == "fixed_row" else self.parts[part].games

    def part_slot_game(self, part: int, device=None) -> Tensor:
        """(N,) long: each ship slot's game in a row of the part."""
        slots = self.parts[part].slots
        return torch.arange(self.slots, device=device) // slots

    def slot_game(self, device=None) -> Tensor:
        """(rows, N) long: each ship slot's game in every packed row."""
        return torch.cat(
            [
                self.part_slot_game(index, device).expand(part.rows, self.slots)
                for index, part in enumerate(self.parts)
            ]
        )

    def view_parts(self, views: Tensor, seats: int) -> Tensor:
        """(V,) long: the part of each view of a store of `seats` rows a segment (a view past
        the last row, the store's spare, takes the last part)."""
        bounds = torch.tensor(self.row_starts()[1:] + [seats], dtype=torch.long)
        return torch.bucketize(views.cpu() % max(1, seats), bounds, right=True).clamp(
            max=len(self.parts) - 1
        )


def packed_layout(config: LearnConfig, envs: int) -> PackLayout:
    """The run's packed rows for `envs` environment groups (lean.train's --envs: the network
    rows of a 4v4 run's learner seats): each size's groups by its row weight (a whole number
    of groups each), team_size_maximum / size games a group, the self-play share of each
    size's groups self-play. ValueError for a size mix the rows cannot hold."""
    check_size_mix(config)
    if config.packing == "off":
        raise ValueError("packed_layout needs LearnConfig.packing on")
    largest = config.team_size_maximum
    weights = size_mix_weights(config)
    total = sum(weights)
    parts = []
    for size, weight in zip(size_mix_sizes(config), weights, strict=True):
        groups = envs * weight / total
        if abs(groups - round(groups)) > 1e-9 or round(groups) < 1:
            raise ValueError(
                f"{envs} environment groups by the weights {weights} give {groups:g} groups of "
                f"team size {size}: choose environments that split into whole groups"
            )
        groups = round(groups)
        parts.append(Part(size, groups, largest // size, round(config.self_play_share * groups)))
    games = largest // min(size_mix_sizes(config))
    return PackLayout(tuple(parts), 2 * largest, games, config.packing)


def ships_per_environment(config: LearnConfig) -> Fraction:
    """The ships dealt per environment tick on average (an agent step is one ship's tick):
    2 x team_size_maximum without a size mix (every slot, as dealt at the largest size); with
    a size mix the ships the mix deals: packed, sum w (2 s g) / sum w g over its sizes s, g =
    team_size_maximum / s games per row (every slot occupied); unpacked, sum w 2 s / sum w
    (each environment a row, its size drawn by the weights)."""
    if not config.size_mix:
        return Fraction(2 * config.team_size_maximum)
    sizes = size_mix_sizes(config)
    weights = [Fraction(weight).limit_denominator(10**6) for weight in size_mix_weights(config)]
    if config.packing == "off":
        return sum(2 * weight * size for size, weight in zip(sizes, weights, strict=True)) / sum(
            weights
        )
    largest = config.team_size_maximum
    games = [largest // size for size in sizes]
    return (
        Fraction(2 * largest)
        * sum(weights)
        / sum(weight * count for weight, count in zip(weights, games, strict=True))
    )


def part_config(config: LearnConfig, part: Part) -> LearnConfig:
    """The learner config of one part's batch: its team size on both teams, no size mix."""
    return dataclasses.replace(
        config,
        team_size_minimum=part.team_size,
        team_size_maximum=part.team_size,
        equal_teams=True,
        fixed_size_share=0.0,
        size_mix=(),
        packing="off",
    )


@dataclass
class PackedGames:
    """The game side of a packed run: each part's game state, in the layout's order."""

    states: list

    @property
    def envs(self) -> int:
        return sum(state.exists.shape[0] for state in self.states)


@dataclass
class PackedCarry:
    """What persists between rollouts of a packed run: the live policy's carry over the packed
    rows (blocks, rows, G + N, 4, state_width), each part's CollectCarry (its own league games,
    learner teams, deals; its `policy` an empty placeholder) and the layout."""

    policy: Tensor
    parts: list
    layout: PackLayout

    @property
    def member(self) -> Tensor:
        """(L,) every part's league members, the parts in order."""
        return torch.cat([carry.member for carry in self.parts])

    @property
    def slot(self) -> Tensor:
        return torch.cat([carry.slot for carry in self.parts])

    def with_member(self, member: Tensor) -> PackedCarry:
        """The carry with the parts' league members from `member` (L,), the parts in order."""
        sizes = [carry.member.shape[0] for carry in self.parts]
        pieces = member.split(sizes)
        return dataclasses.replace(
            self,
            parts=[
                dataclasses.replace(carry, member=piece)
                for carry, piece in zip(self.parts, pieces, strict=True)
            ],
        )

    def without_deals(self) -> PackedCarry:
        """The carry without the segment's drawn deals (a checkpoint's: drawn afresh)."""
        return dataclasses.replace(
            self, parts=[dataclasses.replace(carry, next_episodes=None) for carry in self.parts]
        )


def part_opponent(opponent: Opponent, part: int) -> Opponent:
    """The opponent of one part's games: its league seen through the part's capacities."""
    league = None if opponent.league is None else PartLeague(opponent.league, part)
    return Opponent(opponent.scripted_config, league)


def start_part(
    config: LearnConfig, game_config, policy, opponent: Opponent, part: Part, generator, deals
):
    """Deal one part's environments (rollout.start at the part's size; a group's games on
    subsets of one pool of fields, game.core.field_pool and pair_subsets, with one learner
    team and position offset). Returns (state, CollectCarry)."""
    device = generator.device if generator is not None else torch.device("cpu")
    envs, slots = part.envs, part.slots
    sizes = torch.full((envs, 2), part.team_size, dtype=torch.long, device=device)
    fields = None
    if game_config.field_count > 0 and part.games > 1:
        pool = game.core.field_pool(game_config, part.groups, deals, device)
        count = game.core.draw_field_counts(game_config, envs, deals, device)
        subset = game.core.pair_subsets(game_config, count, deals, device)
        fields = game.core.parked_fields(pool.repeat_interleave(part.games, 0), subset)
    state = game.deal(game_config, envs, slots, sizes, deals, device, fields)
    shared = ("bullets", "bullet_state", "tick", "pending")
    state = dataclasses.replace(state, **{name: getattr(state, name).clone() for name in shared})
    unset = torch.zeros(part.league_envs, dtype=torch.long, device=device)
    member, slot = draw_members(
        opponent, unset, unset - 1, torch.ones_like(unset, dtype=torch.bool), generator
    )
    learner_team = torch.randint(0, 2, (part.groups,), **random_keywords(deals, device))
    offset = draw_position_offset(policy.config, part.groups, deals, device)
    carry = CollectCarry(
        policy=torch.zeros(0, device=device),
        opponent=policy.initial_carry(part.league_envs, slots, device),
        member=member,
        slot=slot,
        learner_team=learner_team.repeat_interleave(part.games, 0),
        persona=scripted.personas(
            opponent.scripted_config, envs, slots, deals, device, config.persona_spread
        ),
        reset=torch.ones(envs, dtype=torch.bool, device=device),
        position_offset=offset.repeat_interleave(part.games, 0),
        ledger=blank_ledger(envs, slots, device),
        deal_row=torch.arange(envs, device=device),
    )
    return state, carry


def start(
    config: LearnConfig,
    game_config,
    policy,
    opponent: Opponent,
    envs: int,
    generator,
    *,
    deals=None,
):
    """rollout.start for a packed run: `envs` environment groups (packed_layout). Returns
    (PackedGames, PackedCarry)."""
    deals = generator if deals is None else deals
    layout = packed_layout(config, envs)
    device = generator.device if generator is not None else torch.device("cpu")
    if opponent.league is not None:
        unset = [
            torch.full((part.league_envs,), -1, dtype=torch.long, device=device)
            for part in layout.parts
        ]
        opponent.league.prepare_parts([part.league_envs for part in layout.parts], unset)
    states, carries = [], []
    for index, part in enumerate(layout.parts):
        state, carry = start_part(
            part_config(config, part),
            game_config,
            policy,
            part_opponent(opponent, index),
            part,
            generator,
            deals,
        )
        states.append(state)
        carries.append(carry)
    live = policy.initial_carry(layout.rows, layout.slots, device, layout.games)
    return PackedGames(states), PackedCarry(live, carries, layout)


def grouped_episodes(
    config: LearnConfig,
    game_config,
    opponent: Opponent,
    state,
    carry: CollectCarry,
    part: Part,
    generator,
) -> NextEpisodes:
    """The next segment's deals of a part of groups (part.games > 1): no game deal (each
    finished game is dealt on the tick it ends, rollout.grouped_deal), environment e keeps its
    learner team and position offset (its row's) and takes persona e
    (NextEpisodes.group_games)."""
    envs, slots = state.exists.shape
    device = state.exists.device
    return NextEpisodes(
        state=None,
        persona=scripted.personas(
            opponent.scripted_config, envs, slots, generator, device, config.persona_spread
        ),
        learner_team=carry.learner_team.clone(),
        position_offset=carry.position_offset.clone(),
        taken=torch.zeros((), dtype=torch.long, device=device),
        group_games=part.games,
    )


# ---- gathering seats into packed rows and splitting them again


def slot_rows(values: Tensor, part: Part) -> Tensor:
    """(seats, slots of a game, ...) to (rows, N, ...): a row's games side by side."""
    return values.reshape(part.rows, part.games * values.shape[1], *values.shape[2:])


def game_rows(values: Tensor, part: Part, games: int, fill) -> Tensor:
    """(seats, ...) to (rows, games, ...): a row's games, then `fill` up to `games`."""
    rows = values.reshape(part.rows, part.games, *values.shape[1:])
    if games == part.games:
        return rows
    spare = rows.new_full((part.rows, games - part.games, *values.shape[1:]), fill)
    return torch.cat([rows, spare], 1)


def first_rows(values: Tensor, part: Part) -> Tensor:
    """(seats, ...) to (rows, ...): each row's first seat's (its games share the value)."""
    return values.reshape(part.rows, part.games, *values.shape[1:])[:, 0]


def seat_slots(values: Tensor, part: Part) -> Tensor:
    """slot_rows undone: (rows, N, ...) to (seats, slots of a game, ...)."""
    return values.reshape(part.seats, part.slots, *values.shape[2:])


def packed_observation(observation: Obs, part: Part, games: int) -> Obs:
    """A part's seat views (seats, ...) as its packed rows: the slots side by side, the
    globals and the field masks one row per game (zero and False past the part's games, up to
    `games`), the row's fields once (each slot as a game using it sees it; zero where no game
    does)."""
    fields = {}
    for name in SLOT_FIELDS:
        fields[name] = slot_rows(getattr(observation, name), part)
    fields["globals"] = game_rows(observation.globals, part, games, 0.0)
    fields["field_mask"] = game_rows(observation.field_mask, part, games, False)
    in_use = observation.field_mask.reshape(part.rows, part.games, -1)
    first_user = in_use.long().argmax(1)  # (rows, F): a game using the slot (game 0 if none)
    for name in ("field", "field_pos"):
        values = getattr(observation, name)
        values = values.reshape(part.rows, part.games, *values.shape[1:])
        index = first_user[:, None, :, None].expand(part.rows, 1, *values.shape[2:])
        fields[name] = values.gather(1, index).squeeze(1)
    return Obs(**fields)


def packed_teacher(record: Tensor, own: Tensor, part: Part, rows: int) -> Tensor:
    """A part's teacher record per seat (seats, m, TEACHER_WIDTH) (each seat's living own
    ships first, rollout.own_slots) as per packed row (rows of the part, `rows`, ...): the
    row's living own ships in slot order (its games in order), as the loss reads it
    (rollout.own_slots of the row's `own`); zero past them. `own` (seats, slots) bool."""
    seats_rows, games = part.rows, part.games
    width = record.shape[-1]
    per_game = record.shape[1]
    count = own.sum(-1).clamp(max=per_game).view(seats_rows, games)
    end = count.cumsum(-1)
    start = end - count
    position = torch.arange(rows, device=record.device)
    game_index = (position[None, :, None] >= end[:, None, :]).sum(-1)
    valid = game_index < games
    game_index = game_index.clamp(max=games - 1)
    local = position[None, :] - start.gather(1, game_index)
    flat = game_index * per_game + local.clamp(min=0, max=per_game - 1)
    gathered = record.reshape(seats_rows, games * per_game, width).gather(
        1, flat[..., None].expand(seats_rows, rows, width)
    )
    return gathered * valid[..., None].to(gathered.dtype)


def padded_games(values: Tensor, games: int) -> Tensor:
    """(rows, g, ...) to (rows, games, ...) with zeros past g."""
    if values.shape[1] == games:
        return values
    spare = values.new_zeros((values.shape[0], games - values.shape[1], *values.shape[2:]))
    return torch.cat([values, spare], 1)


def part_carry(live: Tensor, layout: PackLayout, part: int) -> Tensor:
    """The live carry's rows of one part with the part's own game tokens (call_games)."""
    start = layout.row_starts()[part]
    rows = live[:, start : start + layout.parts[part].rows]
    games = layout.call_games(part)
    if games == layout.games:
        return rows
    return torch.cat([rows[:, :, :games], rows[:, :, layout.games :]], 2)


def whole_carry(carry: Tensor, layout: PackLayout, part: int) -> Tensor:
    """part_carry undone for one part's new carry: back to G game tokens (zero past the
    part's own)."""
    games = layout.call_games(part)
    if games == layout.games:
        return carry
    spare = carry.new_zeros(carry.shape[:2] + (layout.games - games,) + carry.shape[3:])
    return torch.cat([carry[:, :, :games], spare, carry[:, :, games:]], 2)


# ---- one tick


@dataclass
class PackedAct:
    """packed_act's result: each part's Decision (per seat, as rollout.act's) and the packed
    rows' records: `observation` (rows, ...), `joint`, `log_probability`, `value`,
    `position_offset` (rows, 2) and the live policy's new carry."""

    decisions: list
    observation: Obs
    joint: Tensor
    log_probability: Tensor
    value: Tensor
    position_offset: Tensor
    policy_carry: Tensor


def packed_act(
    config: LearnConfig,
    game_config,
    policy,
    opponents: list,
    states: list,
    carries: list,
    live: Tensor,
    layout: PackLayout,
    generator,
    support: ValueSupport | None = None,
) -> PackedAct:
    """rollout.act for every part at once: each part's seat views gathered into its packed
    rows, the live policy run on them ("fixed_row": one call over every row; "row_per_size":
    one call per part), the sampled actions, log-probabilities and values split back per
    seat (each part's Decision)."""
    device = live.device
    if support is None:
        support = value_support(config, policy.config.value_bins, device)
    part_views, observations, rows, resets, offsets = [], [], [], [], []
    for index, (part, state, carry) in enumerate(zip(layout.parts, states, carries, strict=True)):
        seat_environment, seat_team = seats(carry.learner_team, part.self_play)
        views = (game.observe(game_config, state, 0), game.observe(game_config, state, 1))
        observation = seat_view(views, seat_environment, seat_team)
        part_views.append(views)
        observations.append(observation)
        games = layout.call_games(index)
        rows.append(packed_observation(observation, part, games))
        resets.append(game_rows(carry.reset.index_select(0, seat_environment), part, games, False))
        offsets.append(first_rows(carry.position_offset.index_select(0, seat_environment), part))

    def forward(view: Obs, carry: Tensor, offset: Tensor, reset: Tensor, slot_game: Tensor):
        chunks = config.policy_step_chunks if config.compile_shapes == "static" else 1
        step = chunked_step(policy, chunks, packing=Packing(slot_game))
        return agent_step(step, config.bf16, view, carry, offset, generator, reset)

    if layout.mode == "fixed_row":
        view = Obs(
            **{
                field.name: torch.cat([getattr(row, field.name) for row in rows])
                for field in dataclasses.fields(Obs)
            }
        )
        step = forward(view, live, torch.cat(offsets), torch.cat(resets), layout.slot_game(device))
        logits, joint, new_live = step.logits, step.joint, step.carry
        value_logits = step.value_logits
    else:
        steps = []
        for index, part in enumerate(layout.parts):
            slot_game = layout.part_slot_game(index, device).expand(part.rows, layout.slots)
            steps.append(
                forward(
                    rows[index],
                    part_carry(live, layout, index),
                    offsets[index],
                    resets[index],
                    slot_game,
                )
            )
        logits = torch.cat([step.logits for step in steps])
        joint = torch.cat([step.joint for step in steps])
        value_logits = torch.cat([step.value_logits for step in steps])
        new_live = torch.cat(
            [whole_carry(step.carry, layout, index) for index, step in enumerate(steps)], 1
        )
    own = torch.cat([row.own for row in rows])
    log_probability = torch.log_softmax(logits, -1).gather(-1, joint[..., None]).squeeze(-1)
    value = decode_value(value_logits.float(), support.centres, support.knees) * own[..., None]
    # The stored rows hold G rows of globals and field masks whatever the call's layout.
    observation = Obs(
        **{
            field.name: torch.cat(
                [padded_games(getattr(row, field.name), layout.games) for row in rows]
                if field.name in ("globals", "field_mask")
                else [getattr(row, field.name) for row in rows]
            )
            for field in dataclasses.fields(Obs)
        }
    )
    decisions = []
    start = 0
    for index, (part, state, carry) in enumerate(zip(layout.parts, states, carries, strict=True)):
        part_rows = slice(start, start + part.rows)
        start += part.rows
        seat_environment, seat_team = seats(carry.learner_team, part.self_play)
        decisions.append(
            Decision(
                views=part_views[index],
                observation=observations[index],
                position_offset=carry.position_offset.index_select(0, seat_environment),
                joint=seat_slots(joint[part_rows], part),
                log_probability=seat_slots(log_probability[part_rows], part),
                value=seat_slots(value[part_rows], part),
                value_centres=support.centres,
                policy_carry=carry.policy,
                scripted_rows=scripted_rows(opponents[index], state, carry),
                teacher_row=seat_environment * 2 + seat_team,
            )
        )
    return PackedAct(
        decisions,
        observation,
        joint,
        log_probability,
        value,
        torch.cat(offsets),
        new_live,
    )


def packed_records(
    layout: PackLayout,
    acted: PackedAct,
    part_records: list[dict],
    deal_rows: list[Tensor],
    teachers: list[Tensor | None],
) -> dict:
    """One tick's records in the packed rows (the store's write_tick's): the decision's, each
    part's advance records gathered (per slot; `done` per slot, its game's; `reset` per game,
    G a row), each row's deal-table row and, while recorded, the teacher's record of the row's
    own ships (packed_teacher)."""
    records = {
        "observation": acted.observation,
        "action": acted.joint,
        "log_probability": acted.log_probability,
        "value": acted.value,
        "position_offset": acted.position_offset,
        "deal_row": torch.cat(deal_rows),
    }
    names = [name for name in SLOT_RECORDS if name in part_records[0]]
    for name in names:
        records[name] = torch.cat(
            [slot_rows(item[name], part) for item, part in zip(part_records, layout.parts)]
        )
    records["done"] = torch.cat(
        [
            slot_rows(item["done"][:, None].expand(part.seats, part.slots), part)
            for item, part in zip(part_records, layout.parts, strict=True)
        ]
    )
    records["reset"] = torch.cat(
        [
            game_rows(item["reset"], part, layout.games, False)
            for item, part in zip(part_records, layout.parts, strict=True)
        ]
    )
    if teachers[0] is not None:
        records["teacher"] = torch.cat(
            [
                packed_teacher(record, decision.observation.own, part, layout.slots // 2)
                for record, decision, part in zip(
                    teachers, acted.decisions, layout.parts, strict=True
                )
            ]
        )
    return records


def packed_table(carries: list) -> tuple[dict, list[int]]:
    """The segment's deal table over every part (the parts in order; each part's
    environments as the segment starts, then its NextEpisodes' rows) and each part's first
    row in it. It holds only the position offset: a packed row's fields change within a
    segment (a game's re-deal redraws the pairs no live game uses), so the store keeps the
    fields per tick (RolloutStore, packed)."""
    offsets, row, pieces = [], 0, []
    for carry in carries:
        offsets.append(row)
        piece = torch.cat([carry.position_offset, carry.next_episodes.position_offset])
        pieces.append(piece)
        row += piece.shape[0]
    return {"position_offset": torch.cat(pieces)}, offsets


@torch.no_grad()
def collect(
    config: LearnConfig,
    game_config,
    policy,
    opponent: Opponent,
    games: PackedGames,
    carry: PackedCarry,
    ticks: int,
    generator,
    *,
    compiled: bool = False,
    store=None,
    segment: int = 0,
    teacher: bool = True,
    deals=None,
) -> Rollout:
    """rollout.collect for a packed run (its arguments, `games` and `carry` from `start`):
    each part steps its own batch (scripted agent, league, advance, redeals), the live
    policy acts on the packed rows (packed_act), and every tick's records go to the store (or
    the returned Rollout) in the packed rows. The Rollout's `packing` is the layout; its
    seat_environment, seat_team and self_play are per row (a row's first seat's)."""
    layout = carry.layout
    states, carries = list(games.states), list(carry.parts)
    device = carry.policy.device
    configs = [part_config(config, part) for part in layout.parts]
    opponents = [part_opponent(opponent, index) for index in range(len(layout.parts))]
    if compiled:
        from lean.learn.compiled import graphs

        compiled_graphs = graphs(config.compile_shapes)
        act_part = compiled_graphs.packed_act
        advance_part = compiled_graphs.packed_advance
        networks = compiled_graphs.packed_league_networks
        scripted_call = compiled_graphs.scripted_actions
        generator = None
        states = [whole_state(state) for state in states]
    else:
        from lean.learn.rollout import advance as advance_part
        from lean.learn.rollout import league_networks as networks
        from lean.learn.rollout import scripted_actions as scripted_call

        act_part = packed_act
    from lean.learn.rollout import kept_records, league_actions, replays_ticks
    from lean.learn.tick_graph import TickGraph, league_holders

    replay_graph = replays_ticks(config, compiled, device, ticks)

    if opponent.league is not None:
        opponent.league.prepare_parts(
            [part.league_envs for part in layout.parts], [item.slot for item in carries]
        )
    draws = generator if deals is None else deals
    for index, part in enumerate(layout.parts):
        state, item = states[index], carries[index]
        if part.games > 1:
            episodes = grouped_episodes(
                configs[index], game_config, opponents[index], state, item, part, draws
            )
        else:
            episodes = draw_next_episodes(
                configs[index],
                game_config,
                policy,
                opponents[index],
                part.envs,
                part.slots,
                draws,
                device,
            )
        carries[index] = dataclasses.replace(
            item, next_episodes=episodes, deal_row=torch.arange(part.envs, device=device)
        )
    table, table_rows = packed_table(carries)
    support = value_support(config, policy.config.value_bins, device)
    initial_carry = carry.policy
    live = carry.policy
    if store is not None:
        store.packing = layout
        store.begin_segment(segment, ticks, initial_carry, table)
    records: dict = {}
    hit_outcomes = [[] for _ in layout.parts]
    game_sums = []
    horizon_targets = [None] * len(layout.parts)
    if policy.config.longer_horizons:
        horizon_targets = [
            HorizonTargets(policy.config, game_config.tick_length, part.seats, device)
            for part in layout.parts
        ]

    def seat_rows(index: int) -> tuple[Tensor, Tensor]:
        part, item = layout.parts[index], carries[index]
        return seats(item.learner_team, part.self_play)

    def step(roots):
        states, carries, live = list(roots[0]), list(roots[1]), roots[2]
        acted = act_part(
            config,
            game_config,
            policy,
            opponents,
            states,
            carries,
            live,
            layout,
            generator,
            support,
        )
        live = acted.policy_carry
        deal_rows, part_records, teachers, outcomes, sums = [], [], [], [], []
        for index, part in enumerate(layout.parts):
            seat_environment, _ = seat_rows(index)
            deal_rows.append(
                table_rows[index]
                + first_rows(carries[index].deal_row.index_select(0, seat_environment), part)
            )
            decision = acted.decisions[index]
            scripted_action, teacher_record = scripted_moves(
                configs[index],
                opponents[index],
                states[index],
                carries[index],
                decision,
                teacher,
                generator,
                scripted_call,
            )
            league_move = league_actions(
                configs[index],
                opponents[index],
                decision.views,
                carries[index],
                scripted_action,
                generator,
                networks,
            )
            states[index], carries[index], tick_records = advance_part(
                configs[index],
                game_config,
                policy,
                opponents[index],
                states[index],
                carries[index],
                decision,
                league_move,
                generator,
            )
            outcomes.append(tick_records.pop("hit_outcome"))
            sums.append(tick_records.pop("game"))
            part_records.append(tick_records)
            teachers.append(teacher_record)
        roots = (states, carries, live)
        if horizons:  # the records are packed after HorizonTargets extends each part's
            return roots, (outcomes, sums, (acted, part_records, deal_rows, teachers))
        return roots, (
            outcomes,
            sums,
            packed_records(layout, acted, part_records, deal_rows, teachers),
        )

    horizons = horizon_targets[0] is not None
    graph = None
    for tick in range(ticks):
        if graph is None:
            (states, carries, live), outputs = step((states, carries, live))
            if tick == 0 and replay_graph:
                graph = TickGraph(step, (states, carries, live), league_holders(opponent.league))
        else:
            outputs = graph.replay(None if store is None else store.copy_stream)
        outcomes, sums, tick_records = outputs
        for index in range(len(layout.parts)):
            outcome, game_sum = outcomes[index], sums[index]
            if graph is not None:
                outcome, game_sum = outcome.clone(), game_sum.clone()
            hit_outcomes[index].append(outcome)
            game_sums.append(game_sum)
        if horizons:
            acted, part_records, deal_rows, teachers = tick_records
            for index, targets in enumerate(horizon_targets):
                if graph is not None:
                    part_records[index] = kept_records(part_records[index], False, True)
                targets.extend(part_records[index])
            tick_records = packed_records(layout, acted, part_records, deal_rows, teachers)
        if not teacher:
            tick_records.pop("teacher", None)
        if store is not None:
            store.write_tick(segment, tick, tick_records)
        else:
            if graph is not None:
                tick_records = kept_records(tick_records, True, False)
            for name, item in tick_records.items():
                records.setdefault(name, []).append(item)
    if graph is not None:
        states, carries, live = graph.release(None if store is None else store.copy_stream)
        states, carries = list(states), list(carries)

    final = act_part(
        config, game_config, policy, opponents, states, carries, live, layout, generator, support
    )
    bootstraps, hit_labels, previous_labels = [], [], []
    row_environment, row_team, row_self_play = [], [], []
    for index, part in enumerate(layout.parts):
        seat_environment, seat_team = seat_rows(index)
        decision = final.decisions[index]
        bootstraps.append(
            slot_rows(
                fallen_team_values(
                    decision.value,
                    decision.observation.own,
                    fallen(states[index], seat_environment, seat_team),
                    own_levels=config.own_levels,
                ),
                part,
            )
        )
        previous, current = (
            assemble_hit_labels(torch.stack(hit_outcomes[index]))
            .index_select(2, seat_environment)
            .unbind()
        )
        previous_labels.append(previous.reshape(ticks, part.rows, layout.slots))
        hit_labels.append(current.reshape(ticks, part.rows, layout.slots))
        row_environment.append(first_rows(seat_environment, part))
        row_team.append(first_rows(seat_team, part))
        row_self_play.append(first_rows(seat_environment < part.self_play, part))
    bootstrap_value = torch.cat(bootstraps)
    seat_hit_label = torch.cat(hit_labels, 1)
    previous_hit_label = torch.cat(previous_labels, 1)
    new_carry = PackedCarry(live, carries, layout)
    if store is not None:
        store.end_segment(
            segment,
            seat_hit_label,
            bootstrap_value,
            final.decisions[0].value_centres,
            previous_hit_label if segment > 0 else None,
        )
        observation, stacked, seat_hit_label = None, dict.fromkeys(Rollout.TICK_FIELDS), None
    else:
        observation = Obs(
            **{
                field.name: torch.stack(
                    [getattr(item, field.name) for item in records["observation"]]
                )
                for field in dataclasses.fields(Obs)
            }
        )
        stacked = {
            name: torch.stack(records[name]) if name in records else None
            for name in Rollout.TICK_FIELDS
        }
    return Rollout(
        observation=observation,
        **stacked,
        hit_label=seat_hit_label,
        deal_table=table,
        bootstrap_value=bootstrap_value,
        value_centres=final.decisions[0].value_centres,
        seat_environment=torch.cat(row_environment),
        seat_team=torch.cat(row_team),
        self_play=torch.cat(row_self_play),
        initial_carry=initial_carry,
        state=PackedGames(states),
        carry=new_carry,
        game_sums=torch.stack(game_sums).sum(0),
        packing=layout,
    )
