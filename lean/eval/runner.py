"""The evaluation runner: a queue of games played on E environments at once.

Every environment is a slot. A game is (agent A, agent B, the team A plays, A's ships,
B's ships). The first E games of the queue are dealt at the start; when a slot's game ends
it takes the next game of the queue at once (rolling). At the cutoff (the queue's end, or
`seconds` of play) no game starts and every started game plays to its end (the drain), so
the results are those of a prefix of the queue, each game played whole.

Seats: each game's seat A and seat B is a scripted agent (an index into `scripted`, a
table of full parameter vectors, lean.scripted.parameters.vector), a network (an index
into the call's networks, of any architectures) or the random agent (RANDOM: a uniform
joint action per ship and tick). One queue may hold games of many
pairings: scripted against scripted, networks against scripted agents and against each
other. The scripted agent runs once per tick for every ship with every parameter row as a
per-ship tensor (rows_of), so new vectors never compile a new graph. The 2E seats (seat A of
every environment, then seat B) are routed to their networks as the training league routes
its environments to its members (lean.model.agent.routed_step, mixture-of-experts style):
each network runs once per tick on its own seats only, padded to a width W the host sets per
segment (the network's seats in play plus those of the games the segment may start), from
the seat's team view through the agent tick training uses (lean.model.agent.network_step: the
weights are inputs, so another network of the same architecture is new data, and the precision is
the network's own). Compiled, every network runs by default in one batched call per tick
(batched_moves: the networks' weights stacked, torch.func.vmap over them, W rows each, as the
training league's batched call); otherwise one call per network (seat_moves). Each seat draws its
own position offset per game (as in training), drawn for a unit span and scaled by its
network's offset_span. Networks of different architectures share a call: the carry has the
call's most blocks and widest state, each network reading and writing its own part, and only
networks of one config (and precision) are stacked. The game half of the tick is
lean.game.tick, also training's and the sandbox's.

Refill: with `refill`, the queue grows while the call runs. After every segment the
callback gets the games finished since its last call (Records) and returns games to append
to the queue (a Queue, possibly empty) or None (no more: the call drains and ends), so a
scheduler can choose the next games from the results so far without a drain between
rounds.

Deals are drawn once per segment (`segment` ticks) for the next games of the queue (at most
`deal_rows` start in a segment), and the host reads 2 + K numbers per segment (games taken,
slots busy, each network's seats in play); nothing is read in a tick. A game's margin is
seat A's surviving-ship fraction minus seat B's at its end.

Each slot sums its game's style counters (lean.eval.style) per seat inside the tick; a finished
game's sums go to its record and the slot's sums start at zero with the next deal.
"""

import contextlib
import dataclasses
import functools
import math
import time
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.func import functional_call, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

from lean import game, scripted
from lean.contract import JOINT, SEAT_AXIS, Obs, compile_dynamic, split_joint, whole_state
from lean.eval import style as style_counters
from lean.model import draw_position_offset
from lean.model.agent import (
    Network,
    Stepper,
    network,
    network_step,
    precision,
    reset_carry,
    route_rows,
    sample_joint,
    seat_view,
)
from lean.scripted import ScriptedConfig
from lean.scripted.parameters import rows_of

# A game's result from seat A's side.
A_WON, B_WON, DRAW, NOT_PLAYED = 0, 1, 2, -1
# A seat the scripted agent plays (Queue.net_a, net_b).
SCRIPTED = -1
# A seat the random agent plays: a uniform joint action per ship and tick.
RANDOM = -2
# The scripted agent's config beside full per-ship rows: never read for a value.
FIXED_CONFIG = ScriptedConfig()
# The smallest batch width a network runs on: a compiled graph specialises sizes 0 and 1.
MINIMUM_WIDTH = 2
# The fewest rows of the scripted table a call holds (a one-row table is padded with a copy
# of its row, never read): one row would compile the tick's graphs apart from more rows.
MINIMUM_SCRIPTED_ROWS = 2
# The fewest networks a compiled call runs batched by default (laptop 4070, 4v4, E 2,048: 8
# networks 15.2 games/s batched against 20.7 one call each; 30 networks 16.0 against 8.3).
BATCHED_FROM = 12


class _UnitSpan:
    """A stand-in config for draw_position_offset: offsets over a unit span."""

    offset_span = 1.0


UNIT_SPAN = _UnitSpan()


def carry_shape(config) -> tuple[int, int]:
    """(carry blocks, state_width): the parts of a network's recurrent carry that vary between
    architectures (lean.model.Policy.initial_carry; no blocks without temporal sublayers)."""
    return config.carry_blocks, config.state_width


def play_key(config) -> str:
    """What networks must share to be stacked in one batched call: their whole config (the
    stack's template is the first network's module)."""
    return repr(config)


@dataclass
class Queue:
    """Q games in order, (Q,) long each: `a`, `b` the scripted index of seats A and B (into
    the call's table; ignored for a seat a network plays), `side` the team seat A plays (0 or
    1), `size_a`, `size_b` the seats' ships, `net_a`, `net_b` the network index of seats A
    and B (into the call's networks; SCRIPTED, the default, for a scripted seat; RANDOM for
    the random agent)."""

    a: Tensor
    b: Tensor
    side: Tensor
    size_a: Tensor
    size_b: Tensor
    net_a: Tensor | None = None
    net_b: Tensor | None = None

    def __post_init__(self):
        if self.net_a is None:
            self.net_a = torch.full_like(self.a, SCRIPTED)
        if self.net_b is None:
            self.net_b = torch.full_like(self.b, SCRIPTED)

    def __len__(self) -> int:
        return self.a.shape[0]

    def team_sizes(self) -> Tensor:
        """(Q, 2) ships of team 0 and team 1."""
        first = torch.where(self.side == 0, self.size_a, self.size_b)
        return torch.stack([first, self.size_a + self.size_b - first], -1)

    def to(self, device) -> Queue:
        return Queue(*(getattr(self, field.name).to(device) for field in dataclasses.fields(self)))

    def columns(self) -> list[Tensor]:
        return [getattr(self, field.name) for field in dataclasses.fields(self)]


@dataclass
class Outcome:
    """Per game of the queue, (Q,) long: `result` (A_WON, B_WON, DRAW, NOT_PLAYED: past the
    cutoff) and `length` in ticks (0 when not played); `style` (Q, 2, len(style.SUMS))
    float32 the style counters' sums of seat A and seat B (zero when not played); `margin`
    (Q,) float32 seat A's surviving-ship fraction minus seat B's at the game's end (zero when
    not played)."""

    result: Tensor
    length: Tensor
    style: Tensor
    margin: Tensor


@dataclass
class Records:
    """Games finished since the refill callback's last call, on the host: `index` (G,) long
    their queue indices, and their `result`, `length`, `style` and `margin` (Outcome's)."""

    index: Tensor
    result: Tensor
    length: Tensor
    style: Tensor
    margin: Tensor


@dataclass
class Deals:
    """The next P games of the queue dealt at once (one segment's starts): the game state and
    both seats' position offsets, leading P; `first` the queue index of
    row 0 (a 0-d tensor: a new value is data for a compiled graph)."""

    state: object
    offset_a: Tensor
    offset_b: Tensor
    first: Tensor  # () long


@dataclass
class Slots:
    """The E environments: `game` (E,) long, the queue index each plays (-1 idle), and
    `style` (E, 2, len(style.SUMS)) the game's style sums so far. With
    networks, per seat (seat A of every environment, then seat B, then one spare row that
    padding rows write to): `carry` (blocks, 2E + 1, ...) the networks' recurrent carry and
    `seat_action` (2E + 1, N, 3) their last moves, both written in place by seat_moves only
    at the network's own seats (None without networks); and `offset` (2E, 2) the seats'
    position offsets."""

    game: Tensor
    carry: Tensor | None
    seat_action: Tensor | None
    offset: Tensor
    style: Tensor


class Decision(NamedTuple):
    """One tick's scripted half and the seats' routing (decide): `action` (E, N, 3) the
    scripted agent's moves (zero without a scripted seat), `side` (E,) the
    team seat A plays, `seat_a` (E, N) the ship plays for seat A, `playing` (E,); with
    networks, the two fixed-team `views` and per seat (2E,) its network (`seat_net`,
    SCRIPTED for a scripted or idle seat), environment, team and whether its game starts at
    this tick (`seat_fresh`: the carry is zeroed)."""

    action: Tensor
    side: Tensor
    seat_a: Tensor
    playing: Tensor
    views: tuple[Obs, Obs] | None
    seat_net: Tensor | None
    seat_environment: Tensor | None
    seat_team: Tensor | None
    seat_fresh: Tensor | None


def draw_deals(game_config, queue: Queue, first: int, count: int, slots: int, networks, device):
    """Deals for the queue's games first .. first + count - 1 (rows past the queue's end
    repeat its last game; they are never started). `networks`: whether the call has networks
    (without: zero offsets). The offsets are drawn for a unit span (UNIT_SPAN: uniform over
    [-0.5, 0.5) per axis); each network scales its seats' offsets by its own config's
    offset_span (seat_moves, batched_moves)."""
    index = (first + torch.arange(count, device=device)).clamp(max=len(queue) - 1)
    sizes = queue.team_sizes().index_select(0, index)
    state = game.deal(game_config, count, slots, sizes, None, device)
    offsets = [
        draw_position_offset(UNIT_SPAN, count, None, device)
        if networks
        else torch.zeros(count, 2, device=device)
        for _ in range(2)
    ]
    first_tensor = torch.tensor(first, dtype=torch.long, device=device)
    return Deals(state, *offsets, first_tensor)


def decide(game_config, state, slots: Slots, queue: Queue, table: Tensor, scripted_seats: bool):
    """The scripted agent's moves for every ship (when the queue has a scripted or random
    seat; a random seat's ships take a uniform joint action) and,
    with networks (slots.carry), the views and each seat's network. Returns a Decision."""
    envs, ships = state.exists.shape
    device = state.exists.device
    playing = slots.game >= 0
    current = slots.game.clamp(min=0)
    side = queue.side.index_select(0, current)
    seat_a = state.team == side[:, None]  # (E, N) the ship plays for seat A
    action = torch.zeros((envs, ships, 3), dtype=torch.long, device=device)
    if scripted_seats:
        a, b = queue.a.index_select(0, current), queue.b.index_select(0, current)
        agent = torch.where(seat_a, a[:, None], b[:, None])
        uniforms = scripted.draw_uniforms(envs, ships, None, device)
        action, _ = scripted.decide(FIXED_CONFIG, state, None, rows_of(table, agent), uniforms)
        random_a = queue.net_a.index_select(0, current) == RANDOM
        random_b = queue.net_b.index_select(0, current) == RANDOM
        random_seat = torch.where(seat_a, random_a[:, None], random_b[:, None])
        joint = torch.randint(JOINT, (envs, ships), device=device)
        action = torch.where(random_seat[..., None], split_joint(joint), action)
    if slots.carry is None:
        return Decision(action, side, seat_a, playing, *[None] * 5)
    views = (game.observe(game_config, state, 0), game.observe(game_config, state, 1))
    nets = torch.cat([queue.net_a.index_select(0, current), queue.net_b.index_select(0, current)])
    seat_net = torch.where(torch.cat([playing, playing]), nets, SCRIPTED)
    environments = torch.arange(envs, device=device)
    fresh = state.tick == 0
    return Decision(
        action,
        side,
        seat_a,
        playing,
        views,
        seat_net,
        torch.cat([environments, environments]),
        torch.cat([side, 1 - side]),
        torch.cat([fresh, fresh]),
    )


def seat_moves(
    network_: Network,
    net: Tensor,
    positions: Tensor,
    decision: Decision,
    carry: Tensor,
    offset: Tensor,
    seat_action: Tensor,
    span: float = 1.0,
) -> None:
    """One network's moves on the seats it plays (decision.seat_net == `net`, a 0-d long),
    routed as the league routes its environments (lean.model.agent.route_rows, W =
    positions.shape[0]): the network runs once on its W rows (padding past its seats) from
    each seat's team view, its carry zeroed where the seat's game starts, and writes its
    seats' moves and carry into `seat_action` and `carry` in place (padding rows to the spare
    row 2E). Only the network's own rows are read and written. `offset` holds unit offsets
    (draw_deals), scaled by `span` (the network's offset_span); `carry` is the network's view
    of the call's carry (its own blocks and width, _Run.carry_of)."""
    mine = decision.seat_net == net
    source, _ = route_rows(mine, positions.shape[0])
    view = seat_view(
        decision.views,
        decision.seat_environment.index_select(0, source),
        decision.seat_team.index_select(0, source),
    )
    rows_carry = reset_carry(
        carry.index_select(SEAT_AXIS, source), decision.seat_fresh.index_select(0, source)
    )
    step = network_step(network_, view, rows_carry, offset.index_select(0, source) * span, None)
    spare = mine.shape[0]
    target = torch.where(positions < mine.sum(), source, spare)
    seat_action.index_copy_(0, target, split_joint(step.joint))
    carry.index_copy_(SEAT_AXIS, target, step.carry)


class NetworkStack(NamedTuple):
    """Networks of one architecture and precision stacked for one batched call: the
    weightless `template`, `parameters` and `buffers` {name: (S, ...)}, `local` (K,) long each
    call network's row in the stack (-1 for a network not in it) and the precision `bf16`."""

    template: Stepper
    parameters: dict[str, Tensor]
    buffers: dict[str, Tensor]
    local: Tensor
    bf16: bool


def linear_weights(template_: nn.Module) -> set[str]:
    """The names of the template's nn.Linear weights and biases (autocast casts them to its
    dtype at every call)."""
    return {
        f"{module_name}.{name}"
        for module_name, module in template_.named_modules()
        if isinstance(module, nn.Linear)
        for name, _ in module.named_parameters(recurse=False)
    }


def stack_networks(networks_: list[Network], members: list[int], count: int) -> NetworkStack:
    """The call's networks `members` (indices into `networks_`, one precision) stacked; under
    bf16 on a GPU the linear weights are stacked in bf16, the values autocast would cast them
    to. A single network is stacked twice (its second copy plays no seat): a stack has two
    rows at least."""
    first = networks_[members[0]]
    rows = members if len(members) > 1 else members * 2
    device = next(iter(first.parameters.values())).device
    cast = linear_weights(first.template) if first.bf16 and device.type == "cuda" else set()

    def stacked(name: str, tensors: list[Tensor]) -> Tensor:
        value = torch.stack(tensors)
        return value.to(torch.bfloat16) if name in cast else value

    parameters = {
        name: stacked(name, [networks_[index].parameters[name] for index in rows])
        for name in first.parameters
    }
    buffers = {
        name: stacked(name, [networks_[index].buffers[name] for index in rows])
        for name in first.buffers
    }
    local = torch.full((count,), -1, dtype=torch.long, device=device)
    local[torch.tensor(members, device=device)] = torch.arange(len(members), device=device)
    return NetworkStack(first.template, parameters, buffers, local, first.bf16)


def batched_moves(
    stack: NetworkStack,
    positions: Tensor,
    decision: Decision,
    carry: Tensor,
    offset: Tensor,
    seat_action: Tensor,
    span: float = 1.0,
) -> None:
    """Every stacked network's moves on the seats it plays in one call: each network takes W
    = positions.shape[0] rows (its seats in order, then padding on seat 0's input), all S
    networks run at once (torch.func.vmap over the stacked weights through the weightless
    template), and each seat's moves and carry are written in place at its own row of
    `seat_action` and `carry` (padding rows to the spare row 2E). Seats of networks outside the
    stack, and scripted, random and idle seats, are neither read nor written. `span` and
    `carry` as in seat_moves (the stack's networks share one config)."""
    width = positions.shape[0]
    members = next(iter(stack.parameters.values())).shape[0]
    rows = members * width
    net = decision.seat_net
    seats = net.shape[0]
    owner = torch.where(net >= 0, stack.local.index_select(0, net.clamp(min=0)), -1)
    # Each seat's rank among its network's seats, in seat order (a stable sort by network).
    key = torch.where(owner >= 0, owner, members)
    order = torch.argsort(key, stable=True)
    sorted_key = key.index_select(0, order)
    sorted_rank = torch.arange(seats, device=net.device) - torch.searchsorted(
        sorted_key, sorted_key
    )
    rank = torch.empty_like(sorted_rank).scatter(0, order, sorted_rank)
    row = torch.where((owner >= 0) & (rank < width), owner * width + rank, rows)
    source = torch.zeros(rows + 1, dtype=torch.long, device=net.device)
    source = source.scatter(0, row, torch.arange(seats, device=net.device))[:-1]
    real = torch.zeros(rows + 1, dtype=torch.bool, device=net.device)
    real = real.scatter(0, row, torch.ones(seats, dtype=torch.bool, device=net.device))[:-1]
    view = seat_view(
        decision.views,
        decision.seat_environment.index_select(0, source),
        decision.seat_team.index_select(0, source),
    )
    view = {
        field.name: getattr(view, field.name).unflatten(0, (members, width))
        for field in dataclasses.fields(view)
    }
    rows_carry = reset_carry(
        carry.index_select(SEAT_AXIS, source), decision.seat_fresh.index_select(0, source)
    ).unflatten(SEAT_AXIS, (members, width))
    rows_offset = (offset.index_select(0, source) * span).unflatten(0, (members, width))

    def one(parameters, buffers, member_view, member_carry, member_offset):
        return functional_call(
            stack.template,
            (parameters, buffers),
            (Obs(**member_view), member_carry, member_offset, None),
        )

    # Eagerly, vmap hands the fused attention kernels a mask layout they reject on the GPU;
    # the math kernel takes any. Compiled, the attention is decomposed.
    attention = (
        contextlib.nullcontext() if torch.compiler.is_compiling() else sdpa_kernel(SDPBackend.MATH)
    )
    with precision(offset.device, stack.bf16), attention:
        logits, _, new_carry = vmap(
            one, in_dims=(0, 0, 0, SEAT_AXIS, 0), out_dims=(0, 0, SEAT_AXIS)
        )(stack.parameters, stack.buffers, view, rows_carry, rows_offset)
    joint = sample_joint(logits.flatten(0, 1).float(), None)
    target = torch.where(real, source, seats)
    seat_action.index_copy_(0, target, split_joint(joint))
    carry.index_copy_(
        SEAT_AXIS, target, new_carry.flatten(SEAT_AXIS, SEAT_AXIS + 1).to(carry.dtype)
    )


def advance(
    game_config,
    state,
    slots: Slots,
    decision: Decision,
    deals: Deals,
    taken: Tensor,
    limit: Tensor,
    result: Tensor,
    length: Tensor,
    style: Tensor,
    margin: Tensor,
):
    """The tick's game half and the starts, from the scripted moves and the networks' seat
    moves (slots.seat_action). `taken` (0-d long) counts the rows of `deals` used, `limit`
    (0-d long) is the first queue index that may not start; `result`, `length` and `margin`
    (Q + 1,) and `style` (Q + 1, 2, len(style.SUMS)) take each finished game's record in
    place (entry Q is spare). Returns (state, slots, taken)."""
    envs = state.exists.shape[0]
    seat_a, playing = decision.seat_a, decision.playing
    action = decision.action
    if slots.seat_action is not None:
        network_a = (decision.seat_net[:envs] >= 0)[:, None] & seat_a
        network_b = (decision.seat_net[envs:] >= 0)[:, None] & ~seat_a
        action = torch.where(network_a[..., None], slots.seat_action[:envs], action)
        action = torch.where(network_b[..., None], slots.seat_action[envs : 2 * envs], action)

    start_state = state
    state, out = game.tick(game_config, state, action, None)
    sums = slots.style + style_counters.tick_sums(
        start_state,
        seat_a,
        playing,
        start_state.pending[..., 1],
        state.fired,
        out.hit_damage,
        out.bullet_damage,
        out.collision_damage,
    )
    side = decision.side
    finished = out.done & playing
    record = torch.where(finished, slots.game, result.shape[0] - 1)
    seat_result = torch.where(out.result == 2, DRAW, torch.where(out.result == side, A_WON, B_WON))
    result.scatter_(0, record, seat_result)
    length.scatter_(0, record, state.tick)
    style.index_copy_(0, record, sums)
    alive = state.alive & state.exists
    fraction = [
        (alive & mine).sum(-1) / (state.exists & mine).sum(-1).clamp(min=1)
        for mine in (seat_a, ~seat_a)
    ]
    margin.scatter_(0, record, fraction[0] - fraction[1])

    # Starts: every slot whose game ended or that is idle takes the next deal, in slot order,
    # while the segment's deals and the queue up to the limit last.
    want = out.done | ~playing
    row = taken + torch.cumsum(want.long(), 0) - 1
    rows = deals.offset_a.shape[0]
    next_game = deals.first + row
    start = want & (row < rows) & (next_game < limit)
    pick = row.clamp(0, rows - 1)
    state = game.take_deal(state, start, deals.state, pick)

    seats_start = torch.cat([start, start])
    fresh_offset = torch.cat(
        [deals.offset_a.index_select(0, pick), deals.offset_b.index_select(0, pick)]
    )
    slots = Slots(
        game=torch.where(start, next_game, torch.where(want, -1, slots.game)),
        carry=slots.carry,
        seat_action=slots.seat_action,
        offset=torch.where(seats_start[:, None], fresh_offset, slots.offset),
        style=torch.where(want[:, None, None], 0.0, sums),
    )
    return state, slots, taken + start.sum()


def tick(game_config, state, slots: Slots, queue: Queue, table: Tensor, *rest):
    """One tick without networks (every seat scripted): decide and advance in one graph.
    `rest`: advance's deals, taken, limit, result, length, style, margin."""
    decision = decide(game_config, state, slots, queue, table, True)
    return advance(game_config, state, slots, decision, *rest)


def advance_decide(game_config, state, slots: Slots, decision: Decision, *rest):
    """With networks: advance, then the next tick's decide, in one graph. `rest`: advance's
    deals, taken, limit, result, length, style, margin, then decide's queue, table,
    scripted_seats. Returns (state, slots, taken, the next Decision)."""
    state, slots, taken = advance(game_config, state, slots, decision, *rest[:7])
    return state, slots, taken, decide(game_config, state, slots, *rest[7:])


@functools.cache
def compiled():
    """The runner's functions under torch.compile (lean.contract.compile_dynamic, as
    lean.learn.compiled): tick (no networks), and with them decide (the first tick only),
    seat_moves (once per network and tick) or batched_moves (once per stack and tick; static
    shapes) and advance_decide."""
    functions = {
        name: compile_dynamic(function)
        for name, function in (
            ("tick", tick),
            ("decide", decide),
            ("seat_moves", seat_moves),
            ("advance_decide", advance_decide),
        )
    }
    # Static shapes: under dynamic shapes the vmapped call recompiled at every new width and
    # stack size. One graph per (stack size, power-of-two width) pair used.
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    functions["batched_moves"] = torch.compile(batched_moves, dynamic=False)
    return functions


def eager() -> dict:
    return {
        "tick": tick,
        "decide": decide,
        "seat_moves": seat_moves,
        "batched_moves": batched_moves,
        "advance_decide": advance_decide,
    }


def seat_counts(queue: Queue, networks: int) -> Tensor:
    """(Q + 1, K) the cumulative seats of each network over the queue's games (row i: games
    0 .. i - 1), on the host."""
    seats = torch.zeros(len(queue), networks + 1, dtype=torch.long)
    for nets in (queue.net_a.cpu(), queue.net_b.cpu()):
        seats.scatter_add_(
            1, (nets.clamp(min=SCRIPTED) + 1)[:, None], torch.ones(len(queue), 1, dtype=torch.long)
        )
    return torch.cat([torch.zeros(1, networks, dtype=torch.long), seats[:, 1:].cumsum(0)])


def seats_in_play(slots: Slots, queue: Queue, networks: int) -> Tensor:
    """(K,) each network's seats in play (busy slots only)."""
    current = slots.game.clamp(min=0)
    busy = slots.game >= 0
    nets = torch.cat(
        [
            torch.where(busy, queue.net_a.index_select(0, current), SCRIPTED),
            torch.where(busy, queue.net_b.index_select(0, current), SCRIPTED),
        ]
    )
    return torch.bincount(nets.clamp(min=SCRIPTED) + 1, minlength=networks + 1)[1:]


@torch.no_grad()
def play(
    game_config,
    queue: Queue,
    scripted_table: Tensor,
    policies=(),
    *,
    bf16=None,
    envs: int = 4096,
    segment: int = 32,
    deal_share: float = 0.125,
    seconds: float | None = None,
    compiled: bool = False,
    seed: int = 0,
    progress=None,
    slot_games: int = 16,
    minimum_envs: int = 256,
    batched: bool | None = None,
    refill=None,
    scripted_seats: bool | None = None,
    ship_capacity: int | None = None,
    tick_cutoff: int | None = None,
    on_records=None,
) -> Outcome:
    """Play the queue's games (see the module's docstring) on at most `envs` environments on
    the table's device (fewer for a short queue: Q / `slot_games`, at least `minimum_envs`;
    with `refill`, `envs` and `minimum_envs` alone). `scripted_table` (S, len(PARAMETERS))
    float32 holds the scripted agents' vectors (one row at least, even when every seat is a
    network); `policies` the lean.model.Policy objects the queue's network indices name (any
    architectures), `bf16` each one's precision, the setting it was trained with
    (lean.learn.LearnConfig.bf16; default True for each). `batched`: the networks of one
    config and precision run in one call per tick (batched_moves), else one call per network
    (seat_moves);
    default when `compiled` with BATCHED_FROM networks or more (eagerly vmap is slower; with few
    networks the padded batched call costs more GPU time than the separate calls save on the
    host). At most ceil(`deal_share` x E) games start in a segment (the networks' batch width
    follows it). `seconds`: the cutoff in seconds of play, after which no game starts (None: the
    queue's end). `refill(records) -> Queue | None` (see the module's docstring) is called after
    every segment; appended games must fit the allocated ship capacity (default: the first
    queue's largest game). `tick_cutoff` is a nonnegative multiple of the segment length.
    No games start after it, except the opening deal when the cutoff is zero. `on_records`
    receives nonempty completion records during both play and drain.
    `scripted_seats`: whether any seat is scripted or random (default: read from the queue; give
    it with `refill` when only later games have one). Every draw comes from torch's default
    generators (a compiled graph cannot take a generator object), seeded by `seed` inside a fork
    of their states: the caller's are restored on return. `progress(games_started, busy_slots,
    seconds)` is called after each segment. The Outcome covers every game of the queue, the
    appended ones included.
    """
    if tick_cutoff is not None and (tick_cutoff < 0 or tick_cutoff % segment):
        raise ValueError("tick_cutoff must be a nonnegative multiple of segment")
    policies = list(policies)
    bf16 = [True] * len(policies) if bf16 is None else list(bf16)
    devices = list(range(torch.cuda.device_count())) if scripted_table.device.type == "cuda" else []
    batched = compiled and len(policies) >= BATCHED_FROM if batched is None else batched
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        return _Run(
            game_config,
            queue,
            scripted_table,
            policies,
            bf16,
            envs=envs,
            segment=segment,
            deal_share=deal_share,
            seconds=seconds,
            compiled_=compiled,
            progress=progress,
            slot_games=slot_games,
            minimum_envs=minimum_envs,
            batched=batched,
            refill=refill,
            scripted_seats=scripted_seats,
            ship_capacity=ship_capacity,
            tick_cutoff=tick_cutoff,
            on_records=on_records,
        ).run()


class _Run:
    """One runner call's state (play)."""

    def __init__(
        self,
        game_config,
        queue: Queue,
        scripted_table: Tensor,
        policies: list,
        bf16: list,
        *,
        envs,
        segment,
        deal_share,
        seconds,
        compiled_,
        progress,
        slot_games,
        minimum_envs,
        batched,
        refill,
        scripted_seats,
        ship_capacity,
        tick_cutoff,
        on_records,
    ):
        device = scripted_table.device
        if scripted_table.shape[0] < MINIMUM_SCRIPTED_ROWS:
            padding = scripted_table[:1].expand(MINIMUM_SCRIPTED_ROWS - len(scripted_table), -1)
            scripted_table = torch.cat([scripted_table, padding])
        self.game_config, self.table, self.device = game_config, scripted_table, device
        self.segment, self.seconds, self.progress, self.refill = segment, seconds, progress, refill
        self.tick_cutoff, self.on_records = tick_cutoff, on_records
        self.queue = queue.to(device)
        self.host = queue.to("cpu")
        total = len(queue)
        # The drain lasts up to a whole game while slots fall idle, so a short queue takes
        # fewer slots: at least `slot_games` games per slot, never fewer than `minimum_envs`.
        if refill is None:
            envs = min(envs, total, max(minimum_envs, -(-total // slot_games)))
        self.envs = envs
        self.deal_rows = max(1, math.ceil(deal_share * envs))
        largest = int((self.host.size_a + self.host.size_b).max())
        self.ships = largest if ship_capacity is None else ship_capacity
        if self.ships < largest:
            raise ValueError("a queued game exceeds the allocated ship capacity")
        self.count = len(policies)
        self.networks = [
            network(policy, precision_) for policy, precision_ in zip(policies, bf16, strict=True)
        ]
        self.net_index = [torch.tensor(index, device=device) for index in range(self.count)]
        self.policies = policies
        # The networks of each architecture and precision, one stack each (batched_moves).
        groups = {}
        for index, policy in enumerate(policies):
            groups.setdefault((play_key(policy.config), bf16[index]), []).append(index)
        self.stack_members = list(groups.values()) if batched else []
        self.stacks = [
            stack_networks(self.networks, members, self.count) for members in self.stack_members
        ]
        if scripted_seats is None:
            scripted_seats = bool(((queue.net_a < 0) | (queue.net_b < 0)).any())
        self.scripted_seats = scripted_seats
        self.cumulative = seat_counts(self.host, self.count)
        self.functions = compiled() if compiled_ else eager()
        self.spans = [float(policy.config.offset_span) for policy in policies]
        self.carry_shapes = [carry_shape(policy.config) for policy in policies]
        self.widest = (
            tuple(max(shape[axis] for shape in self.carry_shapes) for axis in range(2))
            if policies
            else None
        )
        self.capacity = total
        self.result = torch.full((total + 1,), NOT_PLAYED, dtype=torch.long, device=device)
        self.length = torch.zeros(total + 1, dtype=torch.long, device=device)
        self.style = torch.zeros(total + 1, 2, len(style_counters.SUMS), device=device)
        self.margin = torch.zeros(total + 1, device=device)
        self.reported = torch.zeros(total, dtype=torch.bool, device=device)

    def segment_stacks(self, widths: list[int], active: list[int]) -> list[tuple]:
        """The segment's batched calls: per precision with an active network, the whole stack
        on W rows each, W the largest active width (at least E / 8) rounded up to a power of
        two (batched_moves compiles with static shapes, so the widths are few graphs: one per
        power of two used). Returns (NetworkStack, positions, member indices) per call."""
        calls = []
        for members, stack in zip(self.stack_members, self.stacks, strict=True):
            playing = [widths[index] for index in active if index in members]
            if playing:
                # At least E / 8 rows: a drain or a ramp passes fewer widths (fewer graphs).
                width = 1 << (max(max(playing), self.envs // 8, 2) - 1).bit_length()
                calls.append((stack, torch.arange(width, device=self.device), members))
        return calls

    def ceilings(self) -> list[int]:
        """The most seats each network can hold: E for each seat (A, B) it plays (2E with
        `refill`: later games may seat it anywhere)."""
        if self.refill is not None:
            return [2 * self.envs] * self.count
        queue = self.host
        return [
            self.envs * (int((queue.net_a == index).any()) + int((queue.net_b == index).any()))
            for index in range(self.count)
        ]

    def initial_carry(self, envs: int, ships: int) -> Tensor:
        """The call's zero carry (lean.model.Policy.initial_carry's layout) with the most blocks
        and the widest state of its networks: each network reads and writes its own part
        (carry_of)."""
        blocks, width = self.widest
        return torch.zeros(blocks, envs, 1 + ships, 4, width, device=self.device)

    def carry_of(self, carry: Tensor, index: int) -> Tensor:
        """Network `index`'s part of the call's carry: its blocks and state width (the whole
        carry when it is the widest)."""
        blocks, width = self.carry_shapes[index]
        if (blocks, width) == self.widest:
            return carry
        return carry[:blocks, ..., :width]

    def deals_from(self, first: int, rows: int) -> Deals:
        return draw_deals(
            self.game_config, self.queue, first, rows, self.ships, self.count > 0, self.device
        )

    def append(self, games: Queue) -> None:
        """Append games to the queue, growing the queue and the records when full."""
        if len(games) == 0:
            return
        if int(games.team_sizes().sum(-1).max()) > self.ships:
            raise ValueError("an appended game exceeds the allocated ship capacity")
        self.host = Queue(
            *(
                torch.cat([old, new.cpu()])
                for old, new in zip(self.host.columns(), games.columns(), strict=True)
            )
        )
        self.queue = self.host.to(self.device)
        total = len(self.host)
        if total > self.capacity:
            grow = max(total, 2 * self.capacity) - self.capacity
            self.result = torch.cat(
                [self.result[:-1], self.result.new_full((grow + 1,), NOT_PLAYED)]
            )
            self.length = torch.cat([self.length[:-1], self.length.new_zeros(grow + 1)])
            self.style = torch.cat(
                [self.style[:-1], self.style.new_zeros((grow + 1, *self.style.shape[1:]))]
            )
            self.margin = torch.cat([self.margin[:-1], self.margin.new_zeros(grow + 1)])
            self.reported = torch.cat([self.reported, self.reported.new_zeros(grow)])
            self.capacity += grow
        self.cumulative = seat_counts(self.host, self.count)

    def records(self, limit: int) -> Records:
        """The games finished since the last call, on the host."""
        new = (self.result[:limit] >= 0) & ~self.reported[:limit]
        index = new.nonzero().squeeze(-1)
        self.reported[index] = True
        return Records(
            index.cpu(),
            self.result.index_select(0, index).cpu(),
            self.length.index_select(0, index).cpu(),
            self.style.index_select(0, index).cpu(),
            self.margin.index_select(0, index).cpu(),
        )

    def run(self) -> Outcome:
        envs, device, functions = self.envs, self.device, self.functions
        game_config, table, count = self.game_config, self.table, self.count
        opening = self.deals_from(0, envs)
        # The state is the runner's: its own copies of the deal's shared fixed rows, every
        # tensor whole (a compiled graph is specialised on strides).
        shared = ("bullets", "bullet_state", "tick", "pending")
        state = dataclasses.replace(
            opening.state, **{name: getattr(opening.state, name).clone() for name in shared}
        )
        state = whole_state(state)
        ships = self.ships
        policies_present = count > 0
        slots = Slots(
            # Slots past the queue's games start idle.
            torch.where(
                torch.arange(envs, device=device) < min(envs, len(self.host)),
                torch.arange(envs, device=device),
                -1,
            ),
            # The seats' carry and moves, one spare row past the 2E seats (seat_moves).
            self.initial_carry(2 * envs + 1, ships) if policies_present else None,
            torch.zeros((2 * envs + 1, ships, 3), dtype=torch.long, device=device)
            if policies_present
            else None,
            torch.cat([opening.offset_a, opening.offset_b]),
            torch.zeros(envs, 2, len(style_counters.SUMS), device=device),
        )
        first, limit = min(envs, len(self.host)), len(self.host)
        open_queue = self.refill is not None
        if self.tick_cutoff == 0:
            limit, open_queue = first, False
        ticks = reported = 0
        deals = self.deals_from(first, self.deal_rows)
        taken = torch.zeros((), dtype=torch.long, device=device)
        limit_tensor = torch.tensor(limit, device=device)
        in_play = seats_in_play(slots, self.queue, count).tolist() if count else []
        ceilings = self.ceilings()
        if policies_present:
            decision = functions["decide"](
                game_config, state, slots, self.queue, table, self.scripted_seats
            )
        started = time.perf_counter()
        while True:
            # Each network's batch width this segment: its seats in play and those of the
            # games the segment may start, at most its ceiling (a bound: no row past it is
            # routed).
            end = min(first + self.deal_rows, limit)
            upcoming = (self.cumulative[max(end, first)] - self.cumulative[first]).tolist()
            widths = [
                max(MINIMUM_WIDTH, min(held + new, most))
                for held, new, most in zip(in_play, upcoming, ceilings, strict=True)
            ]
            active = [index for index in range(count) if in_play[index] + upcoming[index] > 0]
            positions = [torch.arange(width, device=device) for width in widths]
            calls = self.segment_stacks(widths, active)
            queue = self.queue
            for _ in range(self.segment):
                if not policies_present:
                    state, slots, taken = functions["tick"](
                        game_config, state, slots, queue, table,
                        deals, taken, limit_tensor, self.result, self.length, self.style,
                        self.margin,
                    )  # fmt: skip
                    continue
                if self.stacks:
                    for stack, stack_position, members in calls:
                        member = members[0]
                        functions["batched_moves"](
                            stack, stack_position, decision, self.carry_of(slots.carry, member),
                            slots.offset, slots.seat_action, self.spans[member],
                        )  # fmt: skip
                else:
                    for index in active:
                        functions["seat_moves"](
                            self.networks[index], self.net_index[index], positions[index],
                            decision, self.carry_of(slots.carry, index), slots.offset,
                            slots.seat_action, self.spans[index],
                        )  # fmt: skip
                state, slots, taken, decision = functions["advance_decide"](
                    game_config, state, slots, decision,
                    deals, taken, limit_tensor, self.result, self.length, self.style,
                    self.margin, queue, table, self.scripted_seats,
                )  # fmt: skip
            read = [taken, (slots.game >= 0).sum()]
            if count:
                read.append(seats_in_play(slots, queue, count))
            values = torch.cat([value.reshape(-1) for value in read]).tolist()
            used, busy, in_play = values[0], values[1], values[2:]
            first += used
            ticks += self.segment
            elapsed = time.perf_counter() - started
            if self.progress is not None:
                self.progress(first, busy, elapsed)
            tick_limit = self.tick_cutoff is not None and ticks >= self.tick_cutoff
            time_limit = self.seconds is not None and elapsed > self.seconds and limit > first
            if tick_limit or time_limit:
                limit = first  # the cutoff: no game starts from here
                open_queue = False
            records = None
            if self.on_records is not None and first - busy > reported:
                records = self.records(first)
                self.on_records(records)
                reported = first - busy
            if open_queue:
                more = self.refill(records if records is not None else self.records(limit))
                if more is None:
                    open_queue = False
                elif len(more):
                    self.append(more)
                    limit = len(self.host)
            limit_tensor = torch.tensor(limit, device=device)
            if first >= limit and busy == 0:
                break
            # The drain needs no deals: a row's queue index past the limit never starts.
            if first < limit:
                deals = self.deals_from(first, self.deal_rows)
            else:
                deals = dataclasses.replace(deals, first=torch.tensor(first, device=device))
            taken = torch.zeros((), dtype=torch.long, device=device)
        total = len(self.host)
        return Outcome(
            self.result[:total].cpu(),
            self.length[:total].cpu(),
            self.style[:total].cpu(),
            self.margin[:total].cpu(),
        )
