"""Rollout collection: the live policy on its seats, the league on the other side."""

import contextlib
import dataclasses
import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor
from torch.func import functional_call, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

from lean import game, scripted
from lean.contract import (
    EPISODE_CONSTANT,
    POWERS,
    SEAT_AXIS,
    STICKS,
    Obs,
    random_keywords,
    split_joint,
    whole_state,
)
from lean.learn.config import LearnConfig, size_mix_sizes, size_mix_weights
from lean.learn.diagnostics import tick_game_sums
from lean.learn.pool import lopsided_rungs, sample_categorical
from lean.learn.returns import ValueSupport, fallen_team_values, value_support
from lean.learn.rewards import Ledger, blank_ledger, clear_ledger, reward_step, tick_events
from lean.learn.tick_graph import TickGraph, league_holders, leaves, with_leaves
from lean.model import Packing, draw_position_offset, next_state_target
from lean.model.agent import (
    agent_step,
    precision,
    sample_joint,
    seat_view,
    select_environments,
)
from lean.model.opponent import SELF_PLAY_WIN_RATE
from lean.model.policy import (
    INCOMING_COLUMNS,
    MOTION_BEFORE,
    horizon_extras,
    motion_after,
    motion_before,
    motion_changes,
    next_state_change,
    seen_targets,
)
from lean.model.privileged import privileged_record
from lean.model.state_critic import state_critic_record
from lean.model.value import decode_value
from lean.scripted import ScriptedConfig

# The teacher's distribution as recorded (Rollout.teacher): its two factors, the flight
# probabilities over stick x 3 + power (21, lean.scripted.Choice.flight) and the probability of
# firing (lean.scripted.Choice.fire); the joint over the 42 actions is their product
# (teacher_joint, lean.contract.join_action's order).
FLIGHT_WIDTH = STICKS * POWERS
TEACHER_WIDTH = FLIGHT_WIDTH + 1


class ScriptedMove(NamedTuple):
    """The scripted agent's decision for every ship of both teams of P environments
    (scripted_actions): `action` (P, N, 3) long and `teacher` (P, 2, M, TEACHER_WIDTH) float16,
    per environment and team the distribution of the team's living ships (own_slots' order, M
    rows; zero past them). The agent keeps no memory."""

    action: Tensor
    teacher: Tensor


class LeagueMove(NamedTuple):
    """The league side of every league environment: `action` (L, N, 3) long and `carry` the
    league opponents' new recurrent carry."""

    action: Tensor
    carry: Tensor


class Decision(NamedTuple):
    """The first half of a tick (act): both teams' `views`, the live policy's `observation` on
    every seat with each seat's `position_offset` (S, 2), its sampled `joint` actions (S, N),
    their `log_probability` and the decoded `value` (S, N, LEVELS) (zero outside `own`) on the
    critic's support `value_centres` (LEVELS, BINS), the policy's new carry `policy_carry`, and
    the scripted agent's move for every ship (`scripted`). `privileged` (S, N, columns): the
    critic's record the value was computed with (ModelConfig.critic_record: the privileged
    critic's PRIVILEGED_COLUMNS or the state critic's STATE_COLUMNS), None with both off.
    `opponent_win_rate` (S,): the opponent-win-rate critic's input the value was computed
    with (seat_win_rates), None with the option off. `aggression` (S, N): each seat's rows'
    aggression dials (CollectCarry.aggression), None with the dial off."""

    views: tuple[Obs, Obs]
    observation: Obs
    position_offset: Tensor
    joint: Tensor
    log_probability: Tensor
    value: Tensor
    value_centres: Tensor
    policy_carry: Tensor
    scripted_rows: dict | None
    teacher_row: Tensor
    privileged: Tensor | None = None
    opponent_win_rate: Tensor | None = None
    aggression: Tensor | None = None


@dataclass
class Opponent:
    """Who plays whom.

    The first round(LearnConfig.self_play_share * E) environments are self-play: the live
    policy flies both teams and both teams' rows train. The rest are league games: the live
    policy against a member of `league` (lean.learn.pool.League), drawn per environment at
    every reset by the target shares (level 2) and played by one of its slots; only the live
    side trains. Member 0 is
    the yardstick scripted agent (personas at LearnConfig.persona_spread); the league's
    scripted personas play through the same scripted call with per-row parameters
    (scripted_rows). Without a league every league game is against the scripted agent and
    nothing is tallied.
    """

    scripted_config: ScriptedConfig
    league: object = None


@dataclass
class NextEpisodes:
    """Deals for the episodes that start during one segment, drawn together at the segment's
    start (agreed fixes 7 and 9): a finished environment takes the next unused one in order,
    so the deal, the team sizes, the personas, the learner team and the position offset are
    drawn once per segment instead of for every environment on every tick. P deals (P = E);
    `taken` counts those used. Past P a deal is used again: only when more than E games end
    within one segment. With the lopsided league (LearnConfig.lopsided_splits) the pool holds
    `blocks` blocks of P deals, block k dealt at rung k (lean.learn.pool.lopsided_rungs; block
    0 the run's own deal, the self-play games' and rung 0's): the k-th game to start takes
    deal k of its game's rung's block. With `group_games` g > 0 (a packed run's part, its
    environments in groups of g games, one packed row each; lean.learn.packing) `state` is
    None: a finished environment is dealt on the tick it ends, on its group's fields
    (grouped_deal), and environment e takes the learner team, persona and position offset e,
    whatever the order.
    """

    state: object  # a game deal of P environments at the state's N (lean.game.deal)
    persona: (
        dict | None
    )  # the scripted agent's per-ship parameters, leading P (None: the yardstick)
    learner_team: Tensor  # (P,) long
    position_offset: Tensor  # (P, 2)
    taken: Tensor  # () long
    blocks: int = 1
    group_games: int = 0
    # (P, N) each deal's ships' aggression dials (draw_aggression; (P, N, K) in "levels"
    # mode); None with the dial off.
    aggression: Tensor | None = None


@dataclass
class CollectCarry:
    """What persists between rollouts besides the game state.

    A seat is one team of one environment played by the live policy: seat s < E is the
    team `learner_team[s]` of environment s; seat E + e is the other team of self-play
    environment e. League environments are e >= E_s (E_s self-play environments).
    """

    policy: Tensor  # the live policy's recurrent carry over seats (S = E + E_s)
    opponent: Tensor  # the league opponents' carry over the league environments (L = E - E_s)
    # (L,) long, the league member each league environment plays this episode (pool.RETIRED:
    # one that has left the league, its game finishing in its draining slot, not tallied).
    member: Tensor
    # (L,) long, the league slot entry playing it (lean.learn.pool: a network slot's weights,
    # rerouted every tick among its member's slots, or a scripted member's entry); -1
    # without a league
    slot: Tensor
    learner_team: Tensor  # (E,) long
    persona: (
        dict | None
    )  # the scripted agent's per-ship parameters, leading E (None: the yardstick)
    reset: Tensor  # (E,) bool, the environment was re-dealt before the next tick
    position_offset: Tensor  # (E, 2) the model's position offset of the current match
    ledger: Ledger  # the rewards' outstanding damage per environment (lean.learn.rewards)
    # (E,) long, each environment's row in the segment's deal table (Rollout.deal_table):
    # r < E the environment r as the segment started, E + k the segment's deal k.
    deal_row: Tensor
    next_episodes: NextEpisodes | None = None  # drawn by collect at each segment's start
    # (members,) the league's win rates (League.win_rates) as the segment started, the
    # opponent-win-rate critic's table (seat_win_rates); set by collect at each segment's start
    # with ModelConfig.opponent_win_rate_critic, else None.
    win_rate_table: Tensor | None = None
    # (L,) long, each league environment's lopsided rung this episode (lean.learn.pool:
    # League.draw_splits); None without the lopsided league.
    split: Tensor | None = None
    # (E, N) float32, each ship's aggression dial this episode (LearnConfig.aggression_dial;
    # draw_aggression; (E, N, K) in "levels" mode), both teams' ships; None with the dial off.
    aggression: Tensor | None = None

    def with_member(self, member: Tensor) -> CollectCarry:
        """The carry with the league environments' members `member` (L,)."""
        return dataclasses.replace(self, member=member)

    def without_deals(self) -> CollectCarry:
        """The carry without the segment's drawn deals (a checkpoint's: drawn afresh)."""
        return dataclasses.replace(self, next_episodes=None)


@dataclass
class Rollout:
    """T ticks over S seats (see CollectCarry). Time first, as Policy.sequence takes it;
    the seat axis plays the part of Policy.sequence's environment axis.

    observation: each seat's view, every field (T, S, ...); `own` marks the valued and
    trained rows (that seat's living ships), `key_mask` the attendable ones.
    deal_row: (T, S) long, the seat's row in `deal_table`, {name: (2E, ...)}: the
    observation fields constant within an episode (lean.contract.EPISODE_CONSTANT) and
    the position offset, once per deal (rows r < E: environment r as the segment started;
    E + k: the segment's deal k). A RolloutStore keeps these instead of the per-tick copies.
    A packed run's table holds only the position offset (its fields are stored per tick,
    lean.learn.packing.packed_table).
    action: (T, S, N) long joint actions sampled on that tick's observation. teacher: (T, S,
    M, TEACHER_WIDTH) float16 the scripted agent's distribution there on the seat's own rows
    only (its living ships in own_slots' order, M = LearnConfig.team_size_maximum; zero past
    them), factored as flight (21) and fire (1), teacher_joint gives the 42-way joint (the BC
    target); None when collected without the teacher (collect's `teacher` False). The game
    delays every action by one tick: the action of tick t is applied on tick t + 1, and the
    action applied on tick t is the observation's pending one (observation.pending, for own
    living ships). PPO trains on the sampled action with log_probability: (T, S, N), its
    log-probability under the policy on tick t's observation. value: (T, S, N, LEVELS), zero
    outside `own`.
    reward: (T, S, N, LEVELS). done: (T, S) the seat's episode ended on this tick.
    reset: (T, S) the seat's environment was re-dealt just before this tick.
    position_offset: (T, S, 2).
    next_state: (T, S, N, record size) lean.model.next_state_target of the game step (the
    next-state columns, the incoming damage by kind and the seen label), then the next-state
    columns of each longer horizon (HorizonTargets: on the tick the horizon ends);
    next_valid: (T, S, N) that row is a target (observed now, alive and visible to the seat
    after the step, and the episode did not end on the tick).
    horizon_valid: (T, S, N, longer horizons) the same for each longer horizon's columns, on
    the tick the horizon ends (HorizonTargets); None when the model has no longer horizon.
    event_valid: (T, S, N, 2 x longer horizons) bool, the rows of each longer horizon's
    events (the fate and horizon incoming-hit heads'; HorizonTargets), then those of them
    that are the seat's own ships, on the tick the horizon ends; None unless the model
    records the events (ModelConfig.horizon_events).
    observed: (T, S, N) bool, the rows the seat sees (its living ships and the visible living
    enemies, observed_rows): the rows the next-state, hit, incoming-hit and damage
    losses train (author 2026-11-28; hidden enemies masked).
    fallen: (T, S, N) bool, the seat's team's dead ships still in the match (their value in
    the returns on the team-wide levels is their living team-mates' mean,
    returns.fallen_team_values).
    hit_label: (T, S, N) long, the outcome of the bullet the ship emitted on that tick
    (0 missed, 1 hit an enemy, 2 hit a team-mate; -1 unlabelled: no bullet, or it had not
    ended by the segment's end). Labels every slot of the seat's environment (a plain game
    label, the enemies' too); the loss takes the `observed` rows. Streamed into a store,
    the bullets fired in the previous segment that end in this one label that segment's rows
    (RolloutStore.end_segment); only the update's last segment keeps an unlabelled tail. The
    store then unlabels the rows whose bullet could not report a miss (store.unresolved_rows:
    before an episode end or the update's end); this record keeps them.
    privileged: (T, S, N, columns) the critic's record on that tick's state
    (ModelConfig.critic_record: lean.model.privileged.privileged_record, or
    lean.model.state_critic.state_critic_record for the state critic); None with both off.
    opponent_win_rate: (T, S) float32, the opponent-win-rate critic's input on that tick
    (seat_win_rates); None with the option off (ModelConfig.opponent_win_rate_critic).
    aggression: (T, S, N) float32, each row's ship's aggression dial on that tick (the
    advantages' scales, rewards.aggression_scales; (T, S, N, K) weights in aggression_mode
    "levels"); None with the dial off
    (LearnConfig.aggression_dial).
    bootstrap_value: (S, N, LEVELS) value after the last tick, zero outside `own` except on
    fallen ships' team-wide levels (returns.fallen_team_values).
    value_centres: (LEVELS, BINS) the critic's support the values were decoded with.
    seat_environment, seat_team: (S,) the environment of each seat and its team at the
    last tick. self_play: (S,) bool, the seat's environment is a self-play one.
    initial_carry: the live policy's carry before the first tick.
    state, carry: where to continue collecting.
    Streamed into a RolloutStore (collect's `store`), the per-tick fields (observation to
    hit_label, deal_row) are None: the store holds them.
    """

    observation: Obs | None
    action: Tensor | None
    teacher: Tensor | None
    log_probability: Tensor | None
    value: Tensor | None
    reward: Tensor | None
    done: Tensor | None
    reset: Tensor | None
    position_offset: Tensor | None
    next_state: Tensor | None
    next_valid: Tensor | None
    horizon_valid: Tensor | None
    observed: Tensor | None
    fallen: Tensor | None
    hit_label: Tensor | None
    deal_row: Tensor | None
    deal_table: dict
    bootstrap_value: Tensor
    value_centres: Tensor
    seat_environment: Tensor
    seat_team: Tensor
    self_play: Tensor
    initial_carry: Tensor
    state: object
    carry: CollectCarry
    # (lean.learn.diagnostics.GAME_WIDTH,) the segment's game statistics (tick_game_sums).
    game_sums: Tensor | None = None
    privileged: Tensor | None = None
    opponent_win_rate: Tensor | None = None
    # A packed run's layout (lean.learn.packing.PackLayout): the seat axis is its packed rows.
    packing: object = None
    event_valid: Tensor | None = None
    aggression: Tensor | None = None

    # The per-tick fields stacked from each tick's records (all but observation and hit_label).
    TICK_FIELDS = (
        "action",
        "teacher",
        "log_probability",
        "value",
        "reward",
        "done",
        "reset",
        "position_offset",
        "next_state",
        "next_valid",
        "horizon_valid",
        "event_valid",
        "observed",
        "fallen",
        "deal_row",
        "privileged",
        "opponent_win_rate",
        "aggression",
    )


class HorizonTargets:
    """The targets of the horizons beyond one tick (ModelConfig.longer_horizons), made while
    a segment is collected. A target of tick t at horizon h is known once tick t + h - 1 has
    stepped; it is recorded on that tick, and next_state_targets (horizon_extra_targets)
    moves it back to t.

    The next-state columns (and the shield's change, ModelConfig.horizon_shield): the change
    from the state at t to the state h ticks later (lean.model.policy.motion_changes). A row
    is valid when the seat observed the ship at t, the ship is alive and visible to the seat
    after tick t + h - 1, no episode of the seat ended on ticks t to t + h - 1 and t is in
    the segment: a horizon passing the segment's end has no target.

    The events (ModelConfig.horizon_events; lean.model.policy.HORIZON_EVENT_COLUMNS): what
    became of the ship by the end of tick t + h - 1 (its fate, FATE_CLASSES) and what hit it
    on ticks t to t + h - 1 (INCOMING_CLASSES over the window, and the window's damage), from
    the true state. A row is valid when the seat observed the ship at t, no episode of the
    seat ended on ticks t to t + h - 2 and t is in the segment: the ship may die or leave
    the seat's view (those are the targets), and the window's last tick may be the episode's
    last (its step is the episode's last step, as the one-tick incoming-hit and seen heads
    train on it; a kill that ends the game is a death). A window never passes an episode's
    end or the segment's.
    """

    def __init__(self, model, tick_length: float, seats: int, device):
        self.model, self.tick_length = model, tick_length
        self.before, self.observed = [], []  # the last ticks' records, the newest last
        # Each seat's ticks since the segment's start or its last episode end.
        self.quiet = torch.zeros(seats, dtype=torch.long, device=device)
        # The events' records: the seat's own rows of the last ticks, the running sums
        # before each of them, and the running sums now, (3, S, N) float64 (exact window
        # differences): each row's steps with a real bullet's damage, its steps with a
        # collision's, and the damage of both.
        self.own, self.sums, self.running = [], [], None

    def extend(self, records: dict) -> None:
        """One tick's records (advance's): takes "motion" and "present_after" out, appends the
        longer horizons' columns to "next_state" and adds "horizon_valid"; with the events
        also takes "alive_after" and "own_rows" out and adds "event_valid"."""
        motion, present = records.pop("motion"), records.pop("present_after")
        model = self.model
        horizons = model.longer_horizons
        split = len(MOTION_BEFORE)
        after = motion[..., split:]
        self.before = (self.before + [motion[..., :split]])[-horizons[-1] :]
        self.observed = (self.observed + [records["observed"]])[-horizons[-1] :]
        settled = self.quiet  # the ticks before this one since the segment's start or an end
        self.quiet = torch.where(records["done"], 0, self.quiet + 1)
        events = model.horizon_events
        if events:
            alive, own = records.pop("alive_after"), records.pop("own_rows")
            step = records["next_state"]
            size = model.next_state_size
            bullet, collision = (step[..., size + index] for index in range(len(INCOMING_COLUMNS)))
            sighted = seen_targets(model, step) > 0
            if self.running is None:
                self.running = torch.zeros(
                    (3,) + bullet.shape, dtype=torch.float64, device=bullet.device
                )
            self.own = (self.own + [own])[-horizons[-1] :]
            self.sums = (self.sums + [self.running])[-horizons[-1] :]
            self.running = self.running + torch.stack(
                [bullet > 0.0, collision > 0.0, bullet + collision]
            ).to(torch.float64)
        width = len(model.horizon_extra_columns)
        changes, valids, extras, event_rows, own_event_rows = [], [], [], [], []
        for horizon in horizons:
            if horizon > len(self.before):
                changes.append(motion.new_zeros(motion.shape[:-1] + (model.next_state_size,)))
                valids.append(torch.zeros_like(present))
                if width:
                    extras.append(motion.new_zeros(present.shape + (width,)))
                event_rows.append(torch.zeros_like(present))
                own_event_rows.append(torch.zeros_like(present))
                continue
            valid = self.observed[-horizon] & present & (self.quiet >= horizon)[:, None]
            seconds = horizon * self.tick_length
            change = next_state_change(model, self.before[-horizon], after, seconds)
            changes.append(torch.where(valid[..., None], change, 0.0))
            valids.append(valid)
            extra = []
            if model.horizon_shield:
                shield = motion_changes(self.before[-horizon], after, seconds)["shield"]
                extra.append(torch.where(valid, shield, 0.0))
            if events:
                rows = self.observed[-horizon] & (settled >= horizon - 1)[:, None]
                was_own = self.own[-horizon]
                # In sight: an own ship in an enemy's, an enemy in the seat's.
                in_sight = torch.where(was_own, sighted, present)
                fate = torch.where(alive, torch.where(in_sight, 0, 1), 2)
                bullets, collisions, damage = (self.running - self.sums[-horizon]).unbind()
                incoming = torch.where(collisions > 0, 2, torch.where(bullets > 0, 1, 0))
                extra += [
                    torch.where(rows, value, 0).to(motion.dtype)
                    for value in (fate, incoming, damage)
                ]
                event_rows.append(rows)
                own_event_rows.append(rows & was_own)
            if width:
                extras.append(torch.stack(extra, -1))
        records["next_state"] = torch.cat([records["next_state"], *changes, *extras], -1)
        records["horizon_valid"] = torch.stack(valids, -1)
        if events:
            records["event_valid"] = torch.stack(event_rows + own_event_rows, -1)


def horizon_extra_targets(model, record: Tensor, event_valid: Tensor | None) -> dict[str, Tensor]:
    """The longer horizons' targets beyond the next-state columns, each (T, ..., N, longer
    horizons), from whole segments of the record (T, ..., N, record size) and event_valid
    (T, ..., N, 2 x longer horizons; None without the events), moved back from the tick each
    horizon ended (HorizonTargets) to its own as next_state_targets moves the columns:
    "shield" (the shield's change, float; its rows are next_state_targets') with
    ModelConfig.horizon_shield; with ModelConfig.horizon_events "fate" and "incoming" (long
    classes), "damage" (float), "rows" (bool: the events' rows) and "own" (bool: those of
    them that are the seat's own ships)."""
    longer = model.longer_horizons
    values = dict(horizon_extras(model, record))
    if event_valid is not None:
        values["rows"] = event_valid[..., : len(longer)]
        values["own"] = event_valid[..., len(longer) :]
    # Rolled rows that wrap around are a segment's first horizon - 1 ticks: never valid.
    targets = {
        name: torch.stack(
            [
                torch.roll(value[..., position], 1 - horizon, 0)
                for position, horizon in enumerate(longer)
            ],
            -1,
        )
        for name, value in values.items()
    }
    for name in ("fate", "incoming"):
        if name in targets:
            targets[name] = targets[name].round().long()
    return targets


def next_state_targets(
    model, record: Tensor, next_valid: Tensor, horizon_valid: Tensor | None
) -> tuple[Tensor, Tensor]:
    """The next-state head's targets (T, ..., N, HORIZONS x NEXT_STATE), in the order of
    ModelConfig.next_state_head_columns, and their rows (T, ..., N, HORIZONS) bool, from whole
    segments of the record (T, ..., N, record size), next_valid (T, ..., N) and horizon_valid
    (T, ..., N, longer horizons; None without one): the one-tick columns as recorded, each
    longer horizon's moved back from the tick its horizon ended (HorizonTargets) to its own."""
    size = model.next_state_size
    start = model.next_state_step_record_size
    targets, valids = [], []
    for horizon in model.next_state_horizons:
        if horizon == 1:
            targets.append(record[..., :size])
            valids.append(next_valid)
            continue
        position = len(valids) - (model.next_state_horizons[0] == 1)
        columns = record[..., start + position * size : start + (position + 1) * size]
        # Rolled rows that wrap around are a segment's first horizon - 1 ticks: never valid.
        targets.append(torch.roll(columns, 1 - horizon, 0))
        valids.append(torch.roll(horizon_valid[..., position], 1 - horizon, 0))
    return torch.cat(targets, -1), torch.stack(valids, -1)


def observed_rows(observation) -> Tensor:
    """(..., N) bool: the rows the team sees (its living ships and the visible living enemies):
    the rows the next-state, hit, incoming-hit and damage losses train."""
    return observation.key_mask & observation.visible


def generator_device(generator):
    """The device a generator draws on; the CPU when there is none."""
    return generator.device if generator is not None else torch.device("cpu")


def draw_team_sizes(config: LearnConfig, envs: int, generator, device=None) -> Tensor:
    """Ships per team, (E, 2) long, uniform over the configured range; the two teams of
    an environment are equal when `equal_teams`, else drawn independently; each environment
    is instead at team_size_maximum on both teams with probability `fixed_size_share`.
    With a size mix (LearnConfig.size_mix) both teams take one of its sizes, drawn by its
    weights. `device` defaults to the generator's."""
    if not 0.0 <= config.fixed_size_share <= 1.0:
        raise ValueError(f"fixed_size_share is {config.fixed_size_share}, not in [0, 1]")
    span = config.team_size_maximum - config.team_size_minimum + 1
    device = generator_device(generator) if device is None else device
    if config.size_mix:
        weights = torch.tensor(size_mix_weights(config), device=device)
        chosen = sample_categorical(weights, envs, generator)
        sizes = torch.tensor(size_mix_sizes(config), device=device).index_select(0, chosen)
        return sizes[:, None].expand(envs, 2).clone()
    sizes = config.team_size_minimum + torch.randint(
        0, span, (envs, 2), **random_keywords(generator, device)
    )
    if config.equal_teams:
        sizes[:, 1] = sizes[:, 0]
    if config.fixed_size_share > 0.0:
        fixed = torch.rand(envs, **random_keywords(generator, device)) < config.fixed_size_share
        sizes = torch.where(fixed[:, None], config.team_size_maximum, sizes)
    return sizes


def aggression_shape(config: LearnConfig, shape: tuple) -> tuple:
    """The shape of the dials of ships of `shape`: `shape` itself for the dial, with a last
    axis of one weight per varied level in LearnConfig.aggression_mode "levels"."""
    if config.aggression_mode == "levels":
        return (*shape, len(config.aggression_varied_levels))
    return tuple(shape)


def draw_aggression(config: LearnConfig, team: Tensor, generator, draws: bool = True) -> Tensor:
    """(P, N) float32, the aggression dial of every ship slot of P deals (LearnConfig
    aggression_dial; `team` (P, N) long, the deals' teams): with probability
    aggression_both_neutral_share a deal's ships all play at 1; otherwise each team's ships share
    one draw (aggression_sampling "team") or each ship draws its own ("ship"), log-uniform in
    [aggression_minimum, aggression_maximum]. In aggression_mode "levels" (P, N, K): K such
    draws per team or ship, one per varied level, their logs less their mean (geometric mean
    1). Without `draws` (the BC stage unless aggression_in_bc) every dial is 1 and nothing is
    drawn."""
    shape = aggression_shape(config, tuple(team.shape))
    if not draws:
        return torch.ones(shape, device=team.device)
    deals, slots = team.shape
    columns = shape[2:]
    keywords = random_keywords(generator, team.device)
    neutral = torch.rand(deals, **keywords) < config.aggression_both_neutral_share
    low, high = math.log(config.aggression_minimum), math.log(config.aggression_maximum)
    if config.aggression_sampling == "team":
        drawn = low + (high - low) * torch.rand(deals, 2, *columns, **keywords)
        drawn = drawn.gather(1, team.view(deals, slots, *(1 for _ in columns)).expand(shape))
    else:
        drawn = low + (high - low) * torch.rand(shape, **keywords)
    if columns:
        drawn = drawn - drawn.mean(-1, keepdim=True)
    neutral = neutral.view(deals, 1, *(1 for _ in columns))
    return torch.where(neutral, 1.0, drawn.exp())


def with_aggression(views: tuple[Obs, Obs], team: Tensor, aggression: Tensor) -> tuple[Obs, Obs]:
    """Both teams' views with the aggression column (ModelConfig.aggression_input) appended to
    Obs.ship: ln a of each of the view's own team's ships (`aggression` (E, N), `team` (E, N)
    long, by slot), 0 on the other team's rows; with weights per level (`aggression` (E, N,
    K), ModelConfig.aggression_level_inputs) K columns of ln w."""
    log_aggression = aggression.log()
    if log_aggression.dim() == team.dim():
        log_aggression = log_aggression[..., None]
    return tuple(
        dataclasses.replace(
            view,
            ship=torch.cat(
                [
                    view.ship,
                    torch.where((team == side)[..., None], log_aggression, 0.0).to(view.ship.dtype),
                ],
                -1,
            ),
        )
        for side, view in enumerate(views)
    )


def own_slots(own: Tensor, rows: int) -> Tensor:
    """(..., rows) long: the slots of the `own` (..., N) bool rows in slot order, then the
    others in slot order (the compact teacher record's rows, Rollout.teacher)."""
    slots = own.shape[-1]
    order = torch.arange(slots, device=own.device)
    return torch.argsort(torch.where(own, order, order + slots), -1)[..., :rows]


def scripted_actions(
    scripted_config: ScriptedConfig, state, persona, generator, rows: int
) -> ScriptedMove:
    """The scripted agent's move for every ship of both teams of the P environments of
    `state` in one call (ScriptedMove), with each team's teacher record on its `rows` first
    living ships (own_slots of the team's own rows as lean.game.observe has them)."""
    envs, slots = state.exists.shape
    uniforms = scripted.draw_uniforms(envs, slots, generator, state.exists.device)
    action, choice = scripted.decide(scripted_config, state, None, persona, uniforms)
    factors = torch.cat([choice.flight, choice.fire[..., None]], -1)  # (P, N, TEACHER_WIDTH)
    teams = torch.arange(2, device=state.exists.device)
    own = (state.team[:, None, :] == teams[None, :, None]) & state.alive[:, None, :]  # (P, 2, N)
    index = own_slots(own, rows)
    record = (
        factors[:, None]
        .expand(envs, 2, slots, TEACHER_WIDTH)
        .gather(2, index[..., None].expand(envs, 2, rows, TEACHER_WIDTH))
        * own.gather(2, index)[..., None]
    )
    return ScriptedMove(action, record.to(torch.float16))


def teacher_joint(record: Tensor) -> Tensor:
    """The 42-way joint (..., JOINT) of a teacher record (..., TEACHER_WIDTH): flight x fire in
    lean.contract.join_action's order (lean.scripted.Choice.joint), in float32."""
    record = record.float()
    flight, fire = record[..., :FLIGHT_WIDTH], record[..., FLIGHT_WIDTH:]
    return (flight[..., :, None] * torch.cat([1.0 - fire, fire], -1)[..., None, :]).flatten(-2)


def state_rows(state, first: int, count: int):
    """The environments first .. first + count - 1 of a game state, as views (the card's
    table shared, the slots' types sliced)."""
    part = slice(first, first + count)
    values = {}
    for field in dataclasses.fields(state):
        value = getattr(state, field.name)
        if field.name == "constants":
            ship_type = value.ship_type
            values[field.name] = dataclasses.replace(
                value, ship_type=None if ship_type is None else ship_type[part]
            )
        else:
            values[field.name] = None if value is None else value[part]
    return dataclasses.replace(state, **values)


def scripted_moves(
    config: LearnConfig,
    opponent: Opponent,
    state,
    carry: CollectCarry,
    decision: Decision,
    teacher: bool,
    generator,
    call=None,
) -> tuple[Tensor, Tensor | None]:
    """The scripted agent where it is used (audit findings 5 and 6): always on the league
    environments (their scripted slots' moves; rows playing networks are computed and
    unused), and on the self-play environments too while `teacher` (the BC target, with the
    league environments' learner side). Each part is one call (`call`: scripted_actions or
    its compiled form; the two parts have the same sizes at self_play_share 0.5, so one
    graph). Returns the league environments' actions (L, N, 3) and, with `teacher`, each
    seat's teacher record (S, M, TEACHER_WIDTH) (Rollout.teacher), else None."""
    call = scripted_actions if call is None else call
    envs, slots = state.exists.shape
    league_envs = carry.member.shape[0]
    self_play = envs - league_envs
    rows = min(config.team_size_maximum, slots)
    persona = decision.scripted_rows

    def part(first: int, count: int) -> ScriptedMove:
        persona_part = (
            None if persona is None else {k: v[first : first + count] for k, v in persona.items()}
        )
        return call(
            opponent.scripted_config, state_rows(state, first, count), persona_part, generator, rows
        )

    moves = []
    if teacher and self_play > 0:
        moves.append(part(0, self_play))
    if league_envs > 0:
        moves.append(part(self_play, league_envs))
        action = moves[-1].action
    else:
        action = torch.zeros((0, slots, 3), dtype=torch.long, device=state.exists.device)
    if not teacher:
        return action, None
    records = torch.cat([move.teacher for move in moves]) if len(moves) > 1 else moves[0].teacher
    return action, records.flatten(0, 1).index_select(0, decision.teacher_row)


def self_play_count(config: LearnConfig, envs: int) -> int:
    """E_s, the number of self-play environments (the first E_s indices)."""
    return round(config.self_play_share * envs)


def fallen(state, seat_environment: Tensor, seat_team: Tensor) -> Tensor:
    """(S, N) bool: each seat's team's dead ships still in the match (Rollout.fallen)."""
    team = state.team.index_select(0, seat_environment) == seat_team[:, None]
    living = state.alive.index_select(0, seat_environment)
    return team & state.exists.index_select(0, seat_environment) & ~living


def seats(learner_team: Tensor, self_play: int) -> tuple[Tensor, Tensor]:
    """(seat_environment, seat_team), each (S,) long: every environment's learner team,
    then the other team of the first `self_play` environments."""
    envs = learner_team.shape[0]
    environment = torch.cat(
        [
            torch.arange(envs, device=learner_team.device),
            torch.arange(self_play, device=learner_team.device),
        ]
    )
    team = torch.cat([learner_team, 1 - learner_team[:self_play]])
    return environment, team


def draw_members(
    opponent: Opponent, member: Tensor, slot: Tensor, done: Tensor, generator
) -> tuple[Tensor, Tensor]:
    """(member, slot) of the league environments, new draws where `done` (L,) bool, the
    others keeping `member` and `slot` (League.draw, level 2); without a league every one
    plays the scripted agent (member 0, slot -1)."""
    if opponent.league is None or member.shape[0] == 0:
        return torch.zeros_like(member), torch.full_like(member, -1)
    return opponent.league.draw(member, slot, done, generator)


def scripted_rows(opponent: Opponent, state, carry: CollectCarry) -> dict | None:
    """The scripted agent's per-ship parameters for the one scripted call over every ship
    (E, N): the ships of the league side of a league environment whose slot holds a scripted
    member take that member's row of the league's `persona_table` (row 0 the yardstick, then
    the personas); every other ship (the live policy's, whose teacher is the yardstick, and a
    network's) the yardstick's row, or its persona of carry.persona when one is drawn
    (LearnConfig.persona_spread). The same in both stages (in BC every slot is the
    yardstick's), so both run one scripted graph; without a league, carry.persona itself. No
    host read: the slots' rows are device tensors, so a load or a new persona is new data for
    the compiled tick, never a new graph."""
    league = opponent.league
    if league is None:
        return carry.persona
    envs = state.exists.shape[0]
    league_envs = carry.member.shape[0]
    row = league.slot_persona.index_select(0, carry.slot.clamp(min=0))
    row = torch.cat([torch.zeros(envs - league_envs, dtype=row.dtype, device=row.device), row])
    other_side = state.team != carry.learner_team[:, None]
    agent = torch.where(other_side, row[:, None], 0)
    values = league.persona_table.index_select(0, agent.flatten()).view(*agent.shape, -1)
    rows = dict(zip(league.parameter_rows, values.unbind(-1), strict=True))
    if carry.persona is not None:
        yardstick = agent == 0
        for name, drawn in carry.persona.items():
            rows[name] = torch.where(yardstick, drawn, rows[name]) if name in rows else drawn
    return rows


def league_networks(
    template,
    bf16: bool,
    parameters: dict[str, Tensor],
    buffers: dict[str, Tensor],
    positions: Tensor,
    network: Tensor,
    views: tuple[Obs, Obs],
    carry: CollectCarry,
    scripted_action: Tensor,
    generator,
) -> LeagueMove:
    """The league side's move with the segment's network table (League.prepare: the S network
    slots' weights stacked, `parameters` and `buffers` {name: (S, ...)}, W = positions.shape[0]
    rows each, both fixed for the run): capacity routing, mixture-of-experts style. Each league
    environment whose slot plays a network (`network` (entries,) bool, League.slot_network)
    takes row k of its slot's W rows, k its rank among the slot's environments (no slot holds
    more than W); every slot's network runs on its own rows, all S in one batched call
    (torch.func.vmap over the stacked weights, through the weightless `template`, in the
    networks' precision `bf16`; a free slot runs a filler's weights on padding rows); each such
    environment reads its sampled action and carry back, the others (scripted slots: the
    yardstick and the personas) keep the scripted agent's action `scripted_action` (L, N, 3)
    and their carry. Padding rows run on league environment 0's input and are never read. No
    host read; one compiled graph for the run (queue item 29: one call in place of one per
    slot, whose host time bound the league tick)."""
    league_envs = carry.member.shape[0]
    envs = carry.learner_team.shape[0]
    first = envs - league_envs
    slots, width = next(iter(parameters.values())).shape[0], positions.shape[0]
    rows = slots * width
    played = network.index_select(0, carry.slot.clamp(min=0)) & (carry.slot >= 0)
    owner = carry.slot.clamp(min=0, max=slots - 1)
    counts = torch.nn.functional.one_hot(owner, slots) * played[:, None].long()
    rank = counts.cumsum(0).gather(1, owner[:, None]).squeeze(1) - 1
    row = torch.where(played, owner * width + rank.clamp(min=0, max=width - 1), rows)
    source = torch.zeros(rows + 1, dtype=torch.long, device=row.device)
    source = source.scatter(0, row, torch.arange(league_envs, device=row.device))[:-1]
    environment = first + source
    view = seat_view(views, environment, 1 - carry.learner_team.index_select(0, environment))
    view = {
        field.name: getattr(view, field.name).unflatten(0, (slots, width))
        for field in dataclasses.fields(view)
    }
    rows_carry = carry.opponent.index_select(SEAT_AXIS, source).unflatten(SEAT_AXIS, (slots, width))
    offset = carry.position_offset[first:].index_select(0, source).unflatten(0, (slots, width))
    reset = carry.reset[first:].index_select(0, source).unflatten(0, (slots, width))

    def one_slot(slot_parameters, slot_buffers, slot_view, slot_carry, slot_offset, slot_reset):
        return functional_call(
            template,
            (slot_parameters, slot_buffers),
            (Obs(**slot_view), slot_carry, slot_offset, slot_reset),
        )

    # Eagerly, vmap hands the fused attention kernels a mask layout they reject on the GPU;
    # the math kernel takes any. Compiled, the attention is decomposed.
    attention = (
        contextlib.nullcontext() if torch.compiler.is_compiling() else sdpa_kernel(SDPBackend.MATH)
    )
    with precision(carry.opponent.device, bf16), attention:
        logits, _, new_carry = vmap(
            one_slot, in_dims=(0, 0, 0, SEAT_AXIS, 0, 0), out_dims=(0, 0, SEAT_AXIS)
        )(parameters, buffers, view, rows_carry, offset, reset)
    read = row.clamp(max=rows - 1)
    logits = logits.flatten(0, 1).index_select(0, read).float()
    sampled = split_joint(sample_joint(logits, generator))
    action = torch.where(played[:, None, None], sampled, scripted_action)
    new_carry = new_carry.flatten(SEAT_AXIS, SEAT_AXIS + 1).index_select(SEAT_AXIS, read)
    chosen = played.view(*[1] * SEAT_AXIS, -1, *[1] * (carry.opponent.dim() - SEAT_AXIS - 1))
    new_carry = torch.where(chosen, new_carry.to(carry.opponent.dtype), carry.opponent)
    return LeagueMove(action, new_carry.contiguous())


def network_actions(
    config: LearnConfig,
    league,
    views: tuple[Obs, Obs],
    carry: CollectCarry,
    scripted_action: Tensor,
    generator,
    networks=league_networks,
) -> LeagueMove:
    """The league side's move: every slot of the league's network table (League.prepare: the
    S slots' stacked weights) on its own environments in one call (`networks`:
    league_networks or its compiled form), the same call every tick of the run."""
    table = league.table
    return networks(
        league.template,
        config.bf16,
        table.parameters,
        table.buffers,
        table.positions,
        league.slot_network,
        views,
        carry,
        scripted_action,
        generator,
    )


def league_actions(
    config: LearnConfig,
    opponent: Opponent,
    views: tuple[Obs, Obs],
    carry: CollectCarry,
    scripted_action: Tensor,
    generator,
    networks=league_networks,
) -> LeagueMove:
    """The league side's move in every league environment: the scripted agent's actions of
    the league environments `scripted_action` (L, N, 3, scripted_moves) and the unchanged
    opponent carry while the league has no network table (no network slot holds weights: the
    BC stage), then network_actions (`networks` league_networks or its compiled form)."""
    league = opponent.league
    league_envs = carry.member.shape[0]
    if league is None or league.table is None or league_envs == 0:
        return LeagueMove(scripted_action, carry.opponent)
    return network_actions(config, league, views, carry, scripted_action, generator, networks)


def start(
    config: LearnConfig,
    game_config,
    policy,
    opponent: Opponent,
    envs: int,
    generator,
    *,
    deals=None,
    aggression_draws: bool = True,
):
    """Deal E environments and build the carry. Returns (state, CollectCarry). `deals` (a
    generator; default `generator`) draws the deals (team sizes, the game's reset, learner
    team, personas, position offset, and with LearnConfig.aggression_dial the ships' dials,
    each 1 without `aggression_draws`: draw_aggression), `generator` the league members. A
    packed run (LearnConfig.packing) starts through lean.learn.packing.start: (PackedGames,
    PackedCarry), `envs` its environment groups."""
    if config.packing != "off":
        from lean.learn import packing

        return packing.start(config, game_config, policy, opponent, envs, generator, deals=deals)
    device = generator_device(generator)
    deals = generator if deals is None else deals
    sizes = draw_team_sizes(config, envs, deals, device)
    # The game sizes its slot axis from the largest total dealt at reset.
    sizes[0] = config.team_size_maximum
    state = game.reset(game_config, envs, sizes, deals, device)
    slots = state.exists.shape[1]
    self_play = self_play_count(config, envs)
    league_envs = envs - self_play
    unset = torch.zeros(league_envs, dtype=torch.long, device=device)
    if opponent.league is not None:
        opponent.league.prepare(league_envs, unset - 1)
    member, slot = draw_members(
        opponent, unset, unset - 1, torch.ones_like(unset, dtype=torch.bool), generator
    )
    # The lopsided league's first games are rung 0 (the deal above); later ones draw theirs.
    lopsided = opponent.league is not None and opponent.league.lopsided
    carry = CollectCarry(
        policy=policy.initial_carry(envs + self_play, slots, device),
        opponent=policy.initial_carry(league_envs, slots, device),
        member=member,
        slot=slot,
        learner_team=torch.randint(0, 2, (envs,), **random_keywords(deals, device)),
        persona=scripted.personas(
            opponent.scripted_config, envs, slots, deals, device, config.persona_spread
        ),
        reset=torch.ones(envs, dtype=torch.bool, device=device),
        position_offset=draw_position_offset(policy.config, envs, deals, device),
        ledger=blank_ledger(envs, slots, device),
        deal_row=torch.arange(envs, device=device),
        split=torch.zeros_like(member) if lopsided else None,
        aggression=draw_aggression(config, state.team, deals, aggression_draws)
        if config.aggression_dial
        else None,
    )
    return state, carry


def draw_next_episodes(
    config: LearnConfig,
    game_config,
    policy,
    opponent: Opponent,
    envs: int,
    slots: int,
    generator,
    device,
    aggression_draws: bool = True,
) -> NextEpisodes:
    """E deals for the episodes that start during the next segment (NextEpisodes); with the
    lopsided league E more per rung past 0, each at the rung's sizes with the live side as its
    learner team. With LearnConfig.aggression_dial each deal's ships' dials (draw_aggression,
    all 1 without `aggression_draws`), drawn last."""
    sizes = draw_team_sizes(config, envs, generator, device)
    rungs = lopsided_rungs(config)
    blocks = max(1, len(rungs))
    split_team = None
    if blocks > 1:
        split_team = torch.randint(
            0, 2, (envs * (blocks - 1),), **random_keywords(generator, device)
        )
        counts = torch.tensor(rungs[1:], dtype=torch.long, device=device).repeat_interleave(
            envs, 0
        )  # (E (K - 1), 2): live, league
        on_team_zero = (split_team == 0)[:, None]
        sizes = torch.cat([sizes, torch.where(on_team_zero, counts, counts.flip(-1))])
    deals = envs * blocks
    state = game.deal(game_config, deals, slots, sizes, generator, device)
    persona = scripted.personas(
        opponent.scripted_config, deals, slots, generator, device, config.persona_spread
    )
    learner_team = torch.randint(0, 2, (envs,), **random_keywords(generator, device))
    if split_team is not None:
        learner_team = torch.cat([learner_team, split_team])
    position_offset = draw_position_offset(policy.config, deals, generator, device)
    aggression = None
    if config.aggression_dial:
        aggression = draw_aggression(config, state.team, generator, aggression_draws)
    return NextEpisodes(
        state=state,
        persona=persona,
        learner_team=learner_team,
        position_offset=position_offset,
        taken=torch.zeros((), dtype=torch.long, device=device),
        blocks=blocks,
        aggression=aggression,
    )


def redeal(opponent: Opponent, state, carry: CollectCarry, done: Tensor, generator, dealt=None):
    """Deal the environments in `done` (E,) bool afresh from carry.next_episodes, in order
    (new team sizes, learner team, personas and position offset), and draw their league
    members (from the league's tallies as they stand, within the members' row capacities,
    League.draw). `dealt`: the game deal of every environment for a pool of groups
    (NextEpisodes.group_games; grouped_deal), environment e taking its row e. The carries
    are left as they are: `reset` marks the environments, and the next step (Policy.step's
    reset, as the update's sequence reads it) treats their carry as zero. Nothing is read
    back."""
    envs = done.shape[0]
    self_play = envs - carry.member.shape[0]
    pool = carry.next_episodes
    per_block = pool.learner_team.shape[0] // pool.blocks
    # The k-th environment to finish in this segment takes deal k (modulo P) of its block.
    index = (pool.taken + torch.cumsum(done.long(), 0) - 1) % per_block
    if pool.group_games:
        index = torch.arange(envs, device=done.device)
    league_done = done[self_play:]
    member, slot = draw_members(opponent, carry.member, carry.slot, league_done, generator)
    split = carry.split
    if split is not None and opponent.league is not None and opponent.league.lopsided:
        split = opponent.league.draw_splits(member, split, league_done, generator)
        index = index + per_block * torch.cat([torch.zeros_like(index[:self_play]), split])
    state = game.take_deal(state, done, pool.state if dealt is None else dealt, index)

    def take(fresh: Tensor, old: Tensor) -> Tensor:
        return select_environments(done, fresh.index_select(0, index), old)

    carry = CollectCarry(
        policy=carry.policy,
        opponent=carry.opponent,
        member=member,
        slot=slot,
        learner_team=take(pool.learner_team, carry.learner_team),
        persona=None
        if carry.persona is None
        else {name: take(pool.persona[name], carry.persona[name]) for name in carry.persona},
        reset=done,
        position_offset=take(pool.position_offset, carry.position_offset),
        ledger=clear_ledger(carry.ledger, done),
        deal_row=torch.where(done, envs + index, carry.deal_row),
        next_episodes=dataclasses.replace(pool, taken=pool.taken + done.sum()),
        win_rate_table=carry.win_rate_table,
        split=split,
        aggression=None if carry.aggression is None else take(pool.aggression, carry.aggression),
    )
    return state, carry


def hit_outcomes_by_age(step_out, state) -> Tensor:
    """(E, N, K) int8: this tick's outcome (step_out.shot_outcome: -1 none, 0 missed, 1 hit an
    enemy, 2 a team-mate) of each ship's bullet of age a (left the gun a ticks before this
    tick, on episode tick state.tick - a), indexed by a: the ring slot of age a is
    (state.tick - a) mod K (lean.game.core.bullet_ages). One tick's record for
    assemble_hit_labels; nothing is written in place in the tick."""
    slots = step_out.shot_outcome.shape[-1]
    by_age = (state.tick[:, None] - torch.arange(slots, device=state.tick.device)) % slots
    index = by_age[:, None, :].expand_as(step_out.shot_outcome)
    return step_out.shot_outcome.gather(-1, index).to(torch.int8)


def assemble_hit_labels(outcomes: Tensor) -> Tensor:
    """The segment's hit labels (2, T, E, N) long from its ticks' hit_outcomes_by_age
    (T, E, N, K): the outcome of the bullet each ship emitted on each row's tick, rows 0 to
    T - 1 the previous segment's ticks (its bullets that end in this segment), rows T to
    2T - 1 this segment's; -1 where it has not ended in this segment. A bullet of age a that
    ends on tick t left the gun on row T + t - a (episode ticks and rows advance together
    within an episode: a bullet of the current episode never reaches a row before the
    episode's first); one fired before the previous segment is dropped. Each bullet ends
    once, so a row's entries are -1 but one: the maximum over the ages assembles them."""
    ticks, envs, slots, ages = outcomes.shape
    labels = torch.full((2 * ticks, envs, slots), -1, dtype=torch.int8, device=outcomes.device)
    for age in range(ages):
        first = ticks - age  # the row of tick 0's bullet of this age
        skip = max(0, -first)  # ticks whose bullet of this age predates the previous segment
        if skip >= ticks:  # a segment shorter than half a bullet's life
            continue
        rows = labels[first + skip : first + ticks]
        torch.maximum(rows, outcomes[skip:, ..., age], out=rows)
    return labels.long().view(2, ticks, envs, slots)


@torch.compiler.nested_compile_region
def _policy_chunk(
    policy,
    fields: tuple,
    carry: Tensor,
    offset: Tensor,
    reset: Tensor | None,
    privileged: Tensor | None = None,
    opponent_win_rate: Tensor | None = None,
    slot_game: Tensor | None = None,
):
    """One chunk of chunked_step: Policy.step on a chunk's rows (a nested compile region,
    decorated here, outside any traced code)."""
    return policy.step(
        Obs(*fields),
        carry,
        offset,
        reset,
        privileged,
        opponent_win_rate=opponent_win_rate,
        packing=None if slot_game is None else Packing(slot_game),
    )


def chunked_step(
    policy,
    chunks: int,
    privileged: Tensor | None = None,
    opponent_win_rate: Tensor | None = None,
    packing: Packing | None = None,
):
    """`policy`'s step (Policy.step: (view, carry, offset, reset) -> (logits, value_logits,
    carry), rows on dimension 0 of the view and 1 of the carry) run over `chunks` equal row
    chunks (the last shorter when they do not divide) and the outputs joined: rows are
    independent, so this equals one call to rounding. On the laptop's GPU smaller chunks run
    faster (LearnConfig.policy_step_chunks). Under torch.compile each chunk is one nested
    compile region (torch.compiler.nested_compile_region): the step is traced and compiled
    once and called per chunk, so the compile does not grow with the chunks. Under a dynamic
    compile the caller makes one call (act: compile_shapes "dynamic"): Dynamo (PyTorch 2.15)
    cannot trace the region with unspecialised sizes and numbers ("Freevar has no source").
    `privileged` (rows, N, PRIVILEGED_COLUMNS), `opponent_win_rate` (rows,) and `packing`
    (lean.model.Packing, slot_game (rows, N)), each or None: Policy.step's, chunked with the
    rows."""
    slot_game = None if packing is None else packing.slot_game
    if chunks <= 1:
        if privileged is None and opponent_win_rate is None and packing is None:
            return policy.step
        return lambda view, carry, offset, reset=None: policy.step(
            view,
            carry,
            offset,
            reset,
            privileged,
            opponent_win_rate=opponent_win_rate,
            packing=packing,
        )

    def forward(view, carry: Tensor, offset: Tensor, reset: Tensor | None = None):
        fields = tuple(getattr(view, field.name) for field in dataclasses.fields(view))
        rows = carry.shape[1]
        size = -(-rows // chunks)
        parts = []
        for begin in range(0, rows, size):
            part = slice(begin, begin + size)
            parts.append(
                _policy_chunk(
                    policy,
                    tuple(tensor[part] for tensor in fields),
                    carry[:, part],
                    offset[part],
                    None if reset is None else reset[part],
                    None if privileged is None else privileged[part],
                    None if opponent_win_rate is None else opponent_win_rate[part],
                    None if slot_game is None else slot_game[part],
                )
            )
        logits, value_logits, carries = zip(*parts, strict=True)
        return torch.cat(logits), torch.cat(value_logits), torch.cat(carries, 1)

    return forward


def win_rate_table(opponent: Opponent, device) -> Tensor:
    """(members,) float32: the league's win rates as they stand (League.win_rates, a copy:
    the tallies move during the segment), or a single SELF_PLAY_WIN_RATE without a league (its
    games are not tallied). The opponent-win-rate critic's table for one segment."""
    if opponent.league is None:
        return torch.full((1,), SELF_PLAY_WIN_RATE, device=device)
    return opponent.league.win_rates().float().clone()


def seat_win_rates(carry: CollectCarry, self_play: int) -> Tensor:
    """(S,) float32, each seat's opponent-win-rate input (lean.model.opponent): the seats of
    the self-play environments (both teams, `seats`' order) SELF_PLAY_WIN_RATE; a league
    environment's seat its member's rate in carry.win_rate_table (as the segment started), a
    RETIRED member's SELF_PLAY_WIN_RATE. Device only, no host read."""
    table = carry.win_rate_table
    member = carry.member
    league_rate = table.index_select(0, member.clamp(min=0, max=table.shape[0] - 1))
    league_rate = torch.where(member >= 0, league_rate, SELF_PLAY_WIN_RATE)
    even = table.new_full((self_play,), SELF_PLAY_WIN_RATE)
    return torch.cat([even, league_rate, even])


def act(
    config: LearnConfig,
    game_config,
    policy,
    opponent: Opponent,
    state,
    carry: CollectCarry,
    generator,
    support: ValueSupport | None = None,
) -> Decision:
    """The first half of a tick (Decision): both teams' views, the live policy on every seat
    (lean.model.agent.agent_step, the agent tick the league and evaluation share; its sampled
    joint action, log-probability and value) and the scripted agent's per-ship parameters
    (its moves are scripted_moves', after this). `support` (returns.value_support) the
    critic's support on the device, else built here. With policy.config.privileged_critic the
    seats' privileged record is built from `state` and the value includes its term; with
    policy.config.state_critic the seats' state_critic_record is built (as `privileged`) and
    the value is the state critic's; otherwise nothing of either runs. With
    policy.config.opponent_win_rate_critic each seat's win rate (seat_win_rates) is read from
    carry.win_rate_table and the value includes its term. With carry.aggression (the
    aggression dial) every view carries each own ship's ln a (with_aggression), the league
    networks' views too."""
    envs = state.exists.shape[0]
    self_play = envs - carry.member.shape[0]
    seat_environment, seat_team = seats(carry.learner_team, self_play)
    views = (game.observe(game_config, state, 0), game.observe(game_config, state, 1))
    aggression = None
    if carry.aggression is not None:
        views = with_aggression(views, state.team, carry.aggression)
        aggression = carry.aggression.index_select(0, seat_environment)
    observation = seat_view(views, seat_environment, seat_team)
    seat_offset = carry.position_offset.index_select(0, seat_environment)
    privileged = None
    if policy.config.critic_record == "privileged":
        privileged = privileged_record(state, seat_environment, seat_team)
    elif policy.config.critic_record == "state":
        privileged = state_critic_record(state, seat_environment, seat_team)
    opponent_win_rate = None
    if policy.config.opponent_win_rate_critic:
        opponent_win_rate = seat_win_rates(carry, self_play)
    step = agent_step(
        chunked_step(
            policy,
            config.policy_step_chunks if config.compile_shapes == "static" else 1,
            privileged,
            opponent_win_rate,
        ),
        config.bf16,
        observation,
        carry.policy,
        seat_offset,
        generator,
        carry.reset.index_select(0, seat_environment),
    )
    log_probability = torch.log_softmax(step.logits, -1).gather(-1, step.joint[..., None])
    value_logits = step.value_logits.float()
    if support is None:
        support = value_support(config, value_logits.shape[-1], value_logits.device)
    value = decode_value(value_logits, support.centres, support.knees) * observation.own[..., None]
    return Decision(
        views=views,
        observation=observation,
        position_offset=seat_offset,
        joint=step.joint,
        log_probability=log_probability.squeeze(-1),
        value=value,
        value_centres=support.centres,
        policy_carry=step.carry,
        scripted_rows=scripted_rows(opponent, state, carry),
        teacher_row=seat_environment * 2 + seat_team,
        privileged=privileged,
        opponent_win_rate=opponent_win_rate,
        aggression=aggression,
    )


def advance(
    config: LearnConfig,
    game_config,
    policy,
    opponent: Opponent,
    state,
    carry: CollectCarry,
    decision: Decision,
    league_move: LeagueMove,
    generator,
):
    """The second half of a tick, after `decision` (act) and `league_move` (league_actions):
    every ship's action, the game step, rewards, the tick's bullet outcomes for the hit labels
    (hit_outcomes_by_age), the league tallies, then the re-deal of finished environments.
    Returns (state, carry, this tick's records by Rollout field name, "hit_outcome" and
    "game": lean.learn.diagnostics.tick_game_sums; with a longer next-state horizon also
    HorizonTargets' inputs: "motion", each ship's motion before and after the step, and
    "present_after", alive and visible to the seat after it; with the horizons' events,
    ModelConfig.horizon_events, also "alive_after" and "own_rows", the seat's own rows on
    this tick)."""
    envs, slots = state.exists.shape
    self_play = envs - carry.member.shape[0]
    seat_environment, seat_team = seats(carry.learner_team, self_play)
    observation = decision.observation
    live_action = split_joint(decision.joint)
    other_side = torch.cat([live_action[envs:], league_move.action])
    learner_ship = state.team == carry.learner_team[:, None]
    action = torch.where(learner_ship[..., None], live_action[:envs], other_side)

    next_state, step_out = game.tick(game_config, state, action, generator)
    done = step_out.done
    seat_done = done.index_select(0, seat_environment)
    reward, ledger = reward_step(
        config, carry.ledger, tick_events(step_out, state), state.team, carry.aggression
    )
    observed = observed_rows(observation)
    # The seen head's label: in a living enemy's sight after the step, as the step's perceive
    # tests it (the tracking circle for a ship its enemies held on the tick before, read from
    # `state`'s sightings; with fog off the sight egg alone).
    tracked = game.tracked_by_enemy(state) if game_config.fog and game_config.fog_tracking else None
    sighted = game.sighted_by_enemy(next_state, tracked)
    # Visible to the seat after the step (its next view's Obs.visible), for the next-state
    # targets of enemies: what the team sees on both ticks.
    visible_after = torch.where(
        (seat_team == 0)[:, None],
        game.visible_rows(game_config, next_state, 0).index_select(0, seat_environment),
        game.visible_rows(game_config, next_state, 1).index_select(0, seat_environment),
    )
    records = {
        "hit_outcome": hit_outcomes_by_age(step_out, state),
        "reward": reward.index_select(0, seat_environment),
        "done": seat_done,
        "reset": carry.reset.index_select(0, seat_environment),
        "next_state": next_state_target(
            policy.config, state, next_state, step_out, game_config.tick_length, sighted
        ).index_select(0, seat_environment),
        "next_valid": observed
        & next_state.alive.index_select(0, seat_environment)
        & visible_after
        & ~seat_done[:, None],
        "observed": observed,
        "fallen": fallen(state, seat_environment, seat_team),
        # The training games' statistics (logging-22), summed over the tick on the device.
        "game": tick_game_sums(
            state,
            next_state,
            step_out,
            learner_ship | (torch.arange(envs, device=learner_ship.device) < self_play)[:, None],
            torch.arange(envs, device=learner_ship.device) < self_play,
        ),
    }
    if policy.config.longer_horizons:
        records["motion"] = torch.cat(
            [motion_before(state), motion_after(next_state)], -1
        ).index_select(0, seat_environment)
        records["present_after"] = (
            next_state.alive.index_select(0, seat_environment) & visible_after
        )
        if policy.config.horizon_events:
            records["alive_after"] = next_state.alive.index_select(0, seat_environment)
            records["own_rows"] = observation.own
    if opponent.league is not None:
        result = step_out.result[self_play:]
        opponent.league.record(
            carry.member,
            done[self_play:],
            result == carry.learner_team[self_play:],
            result == 2,
            carry.split,
        )

    carry = dataclasses.replace(
        carry,
        policy=decision.policy_carry,
        opponent=league_move.carry,
        ledger=ledger,
    )
    games = carry.next_episodes.group_games
    dealt = None
    if games:
        dealt = grouped_deal(config, game_config, next_state, done, games, generator)
    state, carry = redeal(opponent, next_state, carry, done, generator, dealt)
    return state, carry, records


def grouped_deal(config: LearnConfig, game_config, state, done: Tensor, games: int, generator):
    """A fresh deal (lean.game.deal) of every environment of a packed part (groups of `games`
    consecutive environments, NextEpisodes.group_games) at the part's team size, on the
    fields game.core.regroup_fields gives after the re-deal of `done` (E,) bool: in each group
    the field pairs no live game uses redrawn, each environment in `done` a fresh subset of
    the group's pairs. Drawn on every tick (static shapes); only the environments in `done`
    take it (redeal)."""
    envs, slots = state.exists.shape
    device = state.exists.device
    fields = game.core.regroup_fields(game_config, state.fields, done, games, generator)
    sizes = torch.full((envs, 2), config.team_size_maximum, dtype=torch.long, device=device)
    return game.deal(game_config, envs, slots, sizes, generator, device, fields)


def deal_table(game_config, state, carry: CollectCarry) -> dict[str, Tensor]:
    """The segment's deal table (Rollout.deal_table): the episode-constant observation fields
    and the position offset, for the environments as the segment starts and then for
    carry.next_episodes' deals. Two observe calls per segment, eagerly."""
    pool = carry.next_episodes
    now, dealt = game.observe(game_config, state, 0), game.observe(game_config, pool.state, 0)
    table = {
        name: torch.cat([getattr(now, name), getattr(dealt, name)]) for name in EPISODE_CONSTANT
    }
    table["position_offset"] = torch.cat([carry.position_offset, pool.position_offset])
    return table


def replays_ticks(config: LearnConfig, compiled: bool, device, ticks: int) -> bool:
    """Whether a compiled collect replays its ticks as a CUDA graph (lean.learn.tick_graph):
    LearnConfig.collect_cuda_graphs, static shapes, on a GPU, two ticks or more."""
    return (
        compiled
        and config.collect_cuda_graphs
        and config.compile_shapes == "static"
        and torch.device(device).type == "cuda"
        and ticks > 1
    )


def kept_records(records: dict, stacked: bool, horizons: bool) -> dict:
    """A replayed tick's records made safe to keep past the next replay: every tensor cloned
    when the segment's records are `stacked` on the device (no store), else only those
    HorizonTargets holds over later ticks (`horizons`): "motion", "observed" and "own_rows".
    The store's copies read the replay's own tensors (the next replay waits for them)."""
    if stacked:
        return with_leaves(records, [tensor.clone() for tensor in leaves(records)])
    if horizons:
        return {
            name: value.clone() if name in ("motion", "observed", "own_rows") else value
            for name, value in records.items()
        }
    return records


@torch.no_grad()
def collect(
    config: LearnConfig,
    game_config,
    policy,
    opponent: Opponent,
    state,
    carry: CollectCarry,
    ticks: int,
    generator,
    *,
    compiled: bool = False,
    store=None,
    segment: int = 0,
    teacher: bool = True,
    deals=None,
    aggression_draws: bool = True,
) -> Rollout:
    """Step E environments for `ticks` ticks and record every seat the live policy plays.

    Self-play environments (the first E_s) have two live seats, league environments one;
    the league side plays the member `carry.member` (the scripted agent, an average or a
    snapshot) through its slot `carry.slot` (network_actions; League.prepare builds the
    segment's network table first, with one host read before the loop). The scripted agent
    runs where it is used (scripted_moves): on the league environments every tick (the
    scripted members' moves), and with `teacher` on the self-play environments too, for the
    teacher's record on every seat (the BC target; without `teacher` Rollout.teacher is None:
    RL once the teacher term is off, lean.train). With policy.config.critic_record each
    tick's record is kept too (Rollout.privileged); otherwise none is built or
    stored. With policy.config.opponent_win_rate_critic the league's win rates are copied at
    the segment's start (CollectCarry.win_rate_table) and each tick's per-seat rate is kept
    (Rollout.opponent_win_rate). Finished environments are re-dealt at
    once from deals drawn together at the segment's start (NextEpisodes: team sizes, the
    game's deal, personas, learner team, position offset) with a league member drawn as they
    finish, their carries treated as zero by the next step (`reset`); league games that end
    are added to the league's tallies.

    `store` (a lean.learn.store.RolloutStore): each tick's records are streamed into its
    segment `segment` as they are made (asynchronous copies to pinned memory on a GPU) and
    the returned Rollout holds no per-tick fields. Without it they are stacked on the device.

    All random draws come from `generator`; with `compiled` (a tick's two halves, the
    league networks' moves run as lean.learn.compiled's graphs) they come from
    torch's default generator of the device instead, since a compiled graph cannot take a
    generator object. `deals` (a generator), when given, draws the segment's deals
    (NextEpisodes) instead, compiled or not: a stream of deals that the policy's own draws
    do not move. Nothing is read back to the host in the loop. Compiled on a GPU with
    LearnConfig.collect_cuda_graphs, the segment's first tick runs as above and the rest replay
    it as one CUDA graph (lean.learn.tick_graph.TickGraph).

    With LearnConfig.aggression_dial each ship plays its episode's dial (CollectCarry
    .aggression; the views carry it, with_aggression) and each tick's rows' dials are kept
    (Rollout.aggression); the segment's deals draw theirs (draw_aggression; all 1 without
    `aggression_draws`, the BC stage). A carry without dials (a checkpoint from a run without
    the dial) plays its current games at 1.

    A packed run (LearnConfig.packing; `state` and `carry` from its start) collects through
    lean.learn.packing.collect.
    """
    if config.packing != "off":
        from lean.learn import packing

        return packing.collect(
            config,
            game_config,
            policy,
            opponent,
            state,
            carry,
            ticks,
            generator,
            compiled=compiled,
            store=store,
            segment=segment,
            teacher=teacher,
            deals=deals,
        )
    envs, slots = state.exists.shape
    device = state.exists.device
    self_play = envs - carry.member.shape[0]
    if compiled:
        from lean.learn.compiled import graphs

        compiled_graphs = graphs(config.compile_shapes)
        act_part, advance_part = compiled_graphs.act, compiled_graphs.advance
        networks = compiled_graphs.league_networks
        scripted_call = compiled_graphs.scripted_actions
        generator = None
        # A fresh state can hold broadcast (stride 0) tensors where a re-dealt one holds
        # whole ones (even empty ones: fields with F = 0).
        state = whole_state(state)
    else:
        act_part, advance_part, networks = act, advance, league_networks
        scripted_call = scripted_actions
    replay_graph = replays_ticks(config, compiled, device, ticks)
    if opponent.league is not None:
        opponent.league.prepare(carry.member.shape[0], carry.slot)
    carry = dataclasses.replace(
        carry,
        next_episodes=draw_next_episodes(
            config,
            game_config,
            policy,
            opponent,
            envs,
            slots,
            generator if deals is None else deals,
            device,
            aggression_draws,
        ),
        deal_row=torch.arange(envs, device=device),
        win_rate_table=(
            win_rate_table(opponent, device) if policy.config.opponent_win_rate_critic else None
        ),
    )
    if not config.aggression_dial:
        carry = dataclasses.replace(carry, aggression=None)
    elif carry.aggression is None:
        carry = dataclasses.replace(
            carry,
            aggression=torch.ones(aggression_shape(config, state.exists.shape), device=device),
        )
    if carry.split is None and opponent.league is not None and opponent.league.lopsided:
        # Games from a checkpoint without the lopsided league were dealt at rung 0.
        carry = dataclasses.replace(carry, split=torch.zeros_like(carry.member))
    table = deal_table(game_config, state, carry)
    support = value_support(config, policy.config.value_bins, device)
    initial_carry = carry.policy
    if store is not None:
        store.begin_segment(segment, ticks, initial_carry, table)
    records = {}
    hit_outcomes = []  # each tick's hit_outcomes_by_age, assembled at the segment's end
    game_sums = []  # each tick's tick_game_sums, summed at the segment's end
    seat_environment, _ = seats(carry.learner_team, self_play)
    horizon_targets = None
    if policy.config.longer_horizons:
        horizon_targets = HorizonTargets(
            policy.config, game_config.tick_length, seat_environment.shape[0], device
        )

    def tick(roots):
        state, carry = roots
        decision = act_part(config, game_config, policy, opponent, state, carry, generator, support)
        deal_row = carry.deal_row.index_select(0, seat_environment)
        scripted_action, teacher_record = scripted_moves(
            config, opponent, state, carry, decision, teacher, generator, scripted_call
        )
        league_move = league_actions(
            config,
            opponent,
            decision.views,
            carry,
            scripted_action,
            generator,
            networks,
        )
        state, carry, tick_records = advance_part(
            config,
            game_config,
            policy,
            opponent,
            state,
            carry,
            decision,
            league_move,
            generator,
        )
        hit_outcome, game_sum = tick_records.pop("hit_outcome"), tick_records.pop("game")
        tick_records = {
            "observation": decision.observation,
            "action": decision.joint,
            "log_probability": decision.log_probability,
            "value": decision.value,
            "position_offset": decision.position_offset,
            "deal_row": deal_row,
            **tick_records,
        }
        if teacher:
            tick_records["teacher"] = teacher_record
        if decision.privileged is not None:
            tick_records["privileged"] = decision.privileged
        if decision.opponent_win_rate is not None:
            tick_records["opponent_win_rate"] = decision.opponent_win_rate
        if decision.aggression is not None:
            tick_records["aggression"] = decision.aggression
        return (state, carry), (tick_records, hit_outcome, game_sum)

    graph = None
    for index in range(ticks):
        if graph is None:
            (state, carry), (tick_records, hit_outcome, game_sum) = tick((state, carry))
            if index == 0 and replay_graph:
                graph = TickGraph(tick, (state, carry), league_holders(opponent.league))
        else:
            tick_records, hit_outcome, game_sum = graph.replay(
                None if store is None else store.copy_stream
            )
            tick_records = kept_records(tick_records, store is None, horizon_targets is not None)
            hit_outcome, game_sum = hit_outcome.clone(), game_sum.clone()
        hit_outcomes.append(hit_outcome)
        game_sums.append(game_sum)
        if horizon_targets is not None:
            horizon_targets.extend(tick_records)
        if store is not None:
            store.write_tick(segment, index, tick_records)
        else:
            for name, item in tick_records.items():
                records.setdefault(name, []).append(item)
    if graph is not None:
        state, carry = graph.release(None if store is None else store.copy_stream)

    seat_environment, seat_team = seats(carry.learner_team, self_play)
    # The value after the last tick from the tick's first half (one graph fewer to compile;
    # its samples are discarded).
    final = act_part(config, game_config, policy, opponent, state, carry, generator, support)
    bootstrap_value = fallen_team_values(
        final.value,
        final.observation.own,
        fallen(state, seat_environment, seat_team),
        own_levels=config.own_levels,
    )
    centres = final.value_centres
    # After a reset the final observation belongs to a new episode; GAE never reads the
    # bootstrap there because `done` on the last tick cuts it.
    # A seat is the same environment's same slots in every segment (`seats`), so the
    # previous segment's rows go to the same seats there.
    previous_hit_label, seat_hit_label = (
        assemble_hit_labels(torch.stack(hit_outcomes)).index_select(2, seat_environment).unbind()
    )

    if store is not None:
        # The first segment's earlier rows belong to the previous update (already trained on).
        store.end_segment(
            segment,
            seat_hit_label,
            bootstrap_value,
            centres,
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
        value_centres=centres,
        seat_environment=seat_environment,
        seat_team=seat_team,
        self_play=seat_environment < self_play,
        initial_carry=initial_carry,
        state=state,
        carry=carry,
        game_sums=torch.stack(game_sums).sum(0),
    )
