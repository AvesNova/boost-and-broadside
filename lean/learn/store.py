"""Where an update's rollout lives: the segments' per-tick records, compact, in pinned host
memory, streamed out while collecting and back in micro-batches while learning.

Layout. U segments of T ticks over S seats give V = U x S views (a view is one seat's
segment); view v = u x S + s. Every per-tick record is (T, V + 1, ...): the last view is a
spare that stays empty (nothing owned, nothing labelled, nothing reset) and pads a short
micro-batch, so every micro-batch has one shape. The initial carries are (V + 1, ...), the
view axis first.

Where. The large records (the observation's per-tick fields, actions, old
log-probabilities, stored values, rewards, next-state targets, the privileged critic's
record and the opponent-win-rate critic's input when the rollout has them) and the
initial carries are in pinned host memory on a GPU. The masks and labels the update counts
and indexes on the device (`RESIDENT`: own, observed, done, reset, next_valid, horizon_valid,
event_valid, fallen, hit_label, deal_row), the per-view bootstrap values (only the last
segment's are read), and the update's advantages and value targets stay on the device. The
observation fields constant within an episode (`EPISODE_CONSTANT`: the fields, their
positions) and the position offset are stored once per deal in a table on the
device (rows per segment: the environments as the segment starts, then the segment's
deals); each tick records only the seat's row (`deal_row`).

Compact types (author 2026-11-23). `stored` narrows a record as it is written: positions,
headings and the PPO numbers (`FLOAT32`) stay float32; every other float is float16; joint
actions (the observation's pending actions too) and hit labels are int8 (signed: the -1
sentinel stays); the deal row int32; masks stay bool. `widened` casts back on the device after the
copy (floats to float32, integers
to long), before anything reaches the model, so the position code and the rotary angles are
computed from float32 positions. The deal table keeps the game's float32 (it is small).

Writing. `collect` hands each tick's records to `write_tick`. The copy stream waits for the
compute stream (a stream wait, no host wait), copies the large records into the pinned
arrays asynchronously, and `record_stream` keeps each source alive until its copy has run;
the next tick is computed while this one is copied. The resident records are written on
the compute stream.

Chained returns. The U segments of one seat are consecutive in time (a seat is the same
environment's same team in every segment, and the carry runs on across segments), so the
target pass chains them: `chain_index` puts a seat's U views in one micro-batch and GAE runs
over its U x T ticks, bootstrapped only from the last segment's stored bootstrap value
(episode ends still cut). The hit labels of a segment's last ticks come from the next
segment (`end_segment`'s `previous_hit_label`). Training sequences stay one view each.

Unresolved hit labels (author 2026-11-28 ~13:30). A bullet reports once: at its first
contact (a hit) or on its last tick (a miss, BULLET_SLOTS - 1 ticks after it left the gun).
A bullet still in flight when its episode ends (a fresh deal's slots never report) or when
the update's collected window ends never reports, so on those rows hits are labelled and
misses are not. `end_segment` unlabels (-1) every row whose bullet's last tick falls after
its episode's end or after the update's last tick (`unresolved_rows`): the
BULLET_SLOTS - 1 rows before each such end, labelled or not.

Reading. `ready` makes the host wait once per update for the copies written so far (the
host reads the pinned arrays itself). `batches` gathers each micro-batch's views on the
host (index_select into a pinned staging buffer) and copies it to the device on the copy
stream while the compute stream works on the previous micro-batch: two staging slots; a
copy waits (event) for the compute stream to have released its slot; the compute stream
waits (event) for the copy. The host waits only for a staging buffer's previous copy before
it overwrites it, which finished a micro-batch earlier.

On the CPU, or with `stream=False`, the same arrays live on the device and `batches`
indexes them directly (the same types, no copies).

Packed games (lean.learn.packing). A packed run's seats are its packed rows (`packing`, its
PackLayout): `done` is per ship slot (T, V + 1, N), its game's; `reset`, the globals and the
field mask per game token (T, V + 1, G, ...); the carry holds G game tokens. The fields are
stored per tick (`observation_names`: a packed row's fields change within a segment, when a
game's re-deal redraws the pairs no live game uses), the deal table holds only the position
offset. `batches` adds "packing" (lean.model.Packing, each view's slots' games). With the
"row_per_size" layout every micro-batch holds one part's views (`batch_index`,
`chain_index`) and is cut to the part's own game tokens (globals, field mask, reset, carry).
"""

import dataclasses
import time

import torch
from torch import Tensor

from lean.contract import BULLET_SLOTS, EPISODE_CONSTANT, SEAT_AXIS, Obs
from lean.model import Packing

# Per-tick records kept on the device: one byte per token, counted and indexed there.
RESIDENT = (
    "own",
    "observed",
    "done",
    "reset",
    "next_valid",
    "horizon_valid",
    "event_valid",
    "fallen",
    "hit_label",
    "deal_row",
)
# Floats kept in float32: positions and headings (the position code and the rotary angles
# read them), the privileged critic's record (it holds positions), the opponent-win-rate
# critic's input (the value must see the rate the rollout saw), each row's aggression dial (the
# advantages' scales) and the PPO numbers.
FLOAT32 = frozenset(
    (
        "pos",
        "heading",
        "field_pos",
        "privileged",
        "opponent_win_rate",
        "aggression",
        "position_offset",
        "log_probability",
        "value",
        "reward",
    )
)
# Small integers stored as int8: joint actions (< 42; the observation's pending action, up to
# 42 for none) and hit labels (-1 to 2). The teacher's record (flight and fire factors on the
# seat's own rows, lean.learn.rollout.TEACHER_WIDTH) is float16.
INT8 = frozenset(("action", "pending", "hit_label"))


def stored(name: str, value: Tensor) -> Tensor:
    """`value` in its storage type (module docstring, "Compact types")."""
    if value.is_floating_point():
        return value.to(torch.float32 if name in FLOAT32 else torch.float16)
    if name in INT8:
        return value.to(torch.int8)
    if name == "deal_row":
        return value.to(torch.int32)
    return value


def unresolved_rows(done: Tensor, closed: bool, life: int = BULLET_SLOTS) -> Tensor:
    """(W, ...) bool: the rows whose bullet could not report a miss. done (W, ...) bool, a
    seat's episode ends over W consecutive ticks (row r's bullet left the gun on tick r).
    A bullet that left on row r misses on row r + life - 1, so the row is unresolved when an
    episode ends on one of rows r to r + life - 2 (the end's own tick still reports), or,
    `closed` (nothing is collected after the window), when r + life - 1 lies beyond it.
    Static shapes, no host read."""
    window, reach = done.shape[0], life - 1
    padded = torch.cat([done, done.new_zeros((reach,) + done.shape[1:])])
    unresolved = torch.zeros_like(done)
    for offset in range(reach):
        unresolved |= padded[offset : offset + window]
    if closed:
        unresolved[max(0, window - reach) :] = True
    return unresolved


def per_slot(mask: Tensor, labels: Tensor) -> Tensor:
    """`mask` (T, S) or (T, S, N), a seat's or a packed row's slots', broadcast against
    `labels` (T, S, N)."""
    return mask if mask.dim() == labels.dim() else mask[..., None]


def widened(value: Tensor) -> Tensor:
    """A stored record back in the type the learner computes with: float32 or long (bool kept)."""
    if value.is_floating_point():
        return value.float()
    if value.dtype in (torch.int8, torch.int32):
        return value.long()
    return value


class RolloutStore:
    """U segments of a rollout (module docstring). `stream`: keep the large records in pinned
    host memory (used only on a GPU). Sized at the first segment; kept across updates."""

    def __init__(self, segments: int, stream: bool = True):
        self.segments = segments
        self.stream = stream
        self.data: dict[str, Tensor] = {}  # large per-tick records (T, V + 1, ...), host or device
        self.resident: dict[str, Tensor] = {}  # RESIDENT per-tick records (T, V + 1, ...), device
        self.constants: dict[str, Tensor] = {}  # per-deal rows (U x rows, ...), device
        self.carry: Tensor | None = None  # initial carries (V + 1, ...), host or device
        self.ticks = 0
        self._staging: dict = {}
        self.centres: Tensor | None = (
            None  # the critic's support the stored values were decoded with
        )
        # Measurement only (`timing` True): the host's seconds waiting for copies and gathering
        # micro-batches, and per micro-batch a pair of CUDA events around the compute stream's
        # wait for its copy (read by `stalls`).
        self.timing = False
        self.host_wait = self.host_gather = 0.0
        self._stall_events: list = []
        # A packed run's layout (lean.learn.packing.PackLayout, set by its collect), else None.
        self.packing = None

    @property
    def observation_names(self) -> tuple[str, ...]:
        """The observation's fields stored per tick: all but EPISODE_CONSTANT (in the deal
        table), or every field for a packed run."""
        return tuple(
            field.name
            for field in dataclasses.fields(Obs)
            if self.packing is not None or field.name not in EPISODE_CONSTANT
        )

    # ------------------------------------------------------------------ sizes

    def _size(self, initial_carry: Tensor, table: dict, ticks: int) -> None:
        self.device = initial_carry.device
        self.pinned = self.stream and self.device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(self.device) if self.pinned else None
        self.ticks = ticks
        self.seats = initial_carry.shape[SEAT_AXIS]
        self.views = self.segments * self.seats
        self.rows = next(iter(table.values())).shape[0]
        carry = initial_carry.movedim(SEAT_AXIS, 0)
        self.carry = self._zeros((self.views + 1,) + carry.shape[1:], carry.dtype, self.pinned)
        self.constants = {
            name: torch.zeros(
                (self.segments * self.rows,) + rows.shape[1:], dtype=rows.dtype, device=self.device
            )
            for name, rows in table.items()
        }
        self.data, self.resident, self._staging = {}, {}, {}
        self.bootstrap: Tensor | None = None
        self.advantage: Tensor | None = None
        self.target: Tensor | None = None

    def _zeros(self, shape, dtype, host: bool) -> Tensor:
        """Zeros (the spare view stays zero): pinned host memory when `host`, else the device."""
        if host:
            return torch.zeros(shape, dtype=dtype, pin_memory=True)
        return torch.zeros(shape, dtype=dtype, device=self.device)

    def _columns(self, segment: int) -> slice:
        return slice(segment * self.seats, (segment + 1) * self.seats)

    def nbytes(self) -> dict[str, int]:
        """Bytes held per record (per-tick records, the deal table, the carries)."""
        sizes = {name: tensor.nbytes for name, tensor in {**self.data, **self.resident}.items()}
        sizes["deal_table"] = sum(tensor.nbytes for tensor in self.constants.values())
        sizes["carry"] = self.carry.nbytes
        return sizes

    def drop(self, name: str) -> None:
        """Free a large record no later update reads (the teacher's once the teacher term is
        off for good, lean.train), with the staging buffers that copy it."""
        self.data.pop(name, None)
        self._staging = {key: slots for key, slots in self._staging.items() if name not in key[0]}

    # ---------------------------------------------------------------- writing

    def _copy(self, pairs: list[tuple[Tensor, Tensor]]) -> None:
        """Copy (destination, source) pairs: asynchronously on the copy stream when pinned
        (after the work queued so far on the compute stream), else in place."""
        if self.copy_stream is None:
            for destination, source in pairs:
                destination.copy_(source)
            return
        self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.copy_stream):
            for destination, source in pairs:
                destination.copy_(source, non_blocking=True)
                source.record_stream(self.copy_stream)

    def begin_segment(
        self, segment: int, ticks: int, initial_carry: Tensor, table: dict[str, Tensor]
    ) -> None:
        """Start segment `segment` (from 0): the live policy's carry before its first tick
        (seats on carry_axis) and the segment's deal table {name: (rows, ...)}
        (EPISODE_CONSTANT fields and "position_offset"; row r < E is environment r as the
        segment starts, then the segment's deals)."""
        if (
            self.carry is None
            or initial_carry.shape[SEAT_AXIS] != self.seats
            or ticks != self.ticks
        ):
            self._size(initial_carry, table, ticks)
        rows = slice(segment * self.rows, (segment + 1) * self.rows)
        for name, values in table.items():
            self.constants[name][rows] = values
        self._copy(
            [(self.carry[self._columns(segment)], initial_carry.movedim(SEAT_AXIS, 0).contiguous())]
        )

    def write_tick(self, segment: int, tick: int, records: dict) -> None:
        """One tick's records, each (S, ...): "observation" (an Obs), "deal_row" (S,) the
        seat's row in this segment's deal table, and the Rollout's other per-tick fields
        (its "position_offset" is not kept: the deal table holds it)."""
        columns = self._columns(segment)
        observation = records["observation"]
        items = {name: getattr(observation, name) for name in self.observation_names}
        items.update(
            (name, value)
            for name, value in records.items()
            if name not in ("observation", "position_offset")
        )
        items["deal_row"] = records["deal_row"] + segment * self.rows
        pairs = []
        for name, value in items.items():
            value = stored(name, value).contiguous()
            if name in RESIDENT:
                if name not in self.resident:
                    self.resident[name] = self._resident(name, value.shape[1:], value.dtype)
                self.resident[name][tick, columns] = value
                continue
            if name not in self.data:
                self.data[name] = self._zeros(
                    (self.ticks, self.views + 1) + value.shape[1:], value.dtype, self.pinned
                )
            pairs.append((self.data[name][tick, columns], value))
        self._copy(pairs)

    def _resident(self, name: str, shape: tuple, dtype) -> Tensor:
        """A RESIDENT record, filled so that the spare view owns, ends, resets and labels "
        "nothing."""
        empty = torch.zeros(
            (self.ticks, self.views + 1) + tuple(shape), dtype=dtype, device=self.device
        )
        return empty.fill_(-1) if name == "hit_label" else empty

    def end_segment(
        self,
        segment: int,
        hit_label: Tensor,
        bootstrap: Tensor,
        centres: Tensor,
        previous_hit_label: Tensor | None = None,
    ) -> None:
        """Close segment `segment`: its hit labels (T, S, N) (known only once the bullets have
        ended), the bootstrap values (S, N, LEVELS) and the critic's support (LEVELS, BINS).
        `previous_hit_label` (T, S, N): the labels of segment - 1's rows from bullets that
        ended in this segment, merged into that segment's (a row's bullet ends once, so at
        most one of the two labels a row; the other is -1). Then the unresolved rows
        (`unresolved_rows`, module docstring) of both segments are unlabelled: an episode end
        in this segment reaches back into segment - 1's last rows, and the last segment's
        last rows have no later segment. A row still open (its bullet may end in the next
        segment) is decided there, as segment - 1."""
        columns = self._columns(segment)
        if self.bootstrap is None or self.bootstrap.shape[1:] != bootstrap.shape[1:]:
            self.bootstrap = torch.zeros(
                (self.views + 1,) + bootstrap.shape[1:], device=self.device
            )
        self.bootstrap[columns] = bootstrap
        self.centres = centres
        if "hit_label" not in self.resident:
            self.resident["hit_label"] = self._resident(
                "hit_label", hit_label.shape[2:], torch.int8
            )
        labels = self.resident["hit_label"]
        done = self.resident["done"]
        last = segment == self.segments - 1
        if segment == 0:
            unresolved = unresolved_rows(done[:, columns], last)
        else:
            # A row of segment - 1 is decided now (its bullet ends by this segment's end when
            # a segment is at least a bullet's life; otherwise assemble_hit_labels dropped
            # it); this segment's rows stay open unless it is the last.
            earlier_columns = self._columns(segment - 1)
            window = torch.cat([done[:, earlier_columns], done[:, columns]])
            closed = unresolved_rows(window, True)
            earlier = labels[:, earlier_columns]
            if previous_hit_label is not None:
                earlier.copy_(torch.maximum(earlier, stored("hit_label", previous_hit_label)))
            earlier.masked_fill_(per_slot(closed[: self.ticks], earlier), -1)
            unresolved = (closed if last else unresolved_rows(window, False))[self.ticks :]
        labels[:, columns] = stored("hit_label", hit_label).masked_fill(
            per_slot(unresolved, hit_label), -1
        )

    @classmethod
    def of(cls, rollout, stream: bool = False) -> RolloutStore:
        """A one-segment store holding a collected (unstreamed) Rollout."""
        store = cls(1, stream)
        store.packing = rollout.packing
        ticks = rollout.done.shape[0]
        store.begin_segment(0, ticks, rollout.initial_carry, rollout.deal_table)
        for tick in range(ticks):
            records = {
                name: getattr(rollout, name)[tick]
                for name in rollout.TICK_FIELDS
                if getattr(rollout, name) is not None
            }
            records["observation"] = _tick(rollout.observation, tick)
            store.write_tick(0, tick, records)
        store.end_segment(0, rollout.hit_label, rollout.bootstrap_value, rollout.value_centres)
        return store

    # ---------------------------------------------------------------- reading

    def ready(self) -> None:
        """The host waits for every copy written so far (once per update, before reading)."""
        if self.copy_stream is not None:
            began = time.perf_counter()
            self.copy_stream.synchronize()
            self.host_wait += time.perf_counter() - began

    def stalls(self) -> float:
        """Seconds the compute stream waited for micro-batch copies since the last call
        (measurement only: needs `timing`; synchronises)."""
        torch.cuda.synchronize(self.device)
        seconds = sum(before.elapsed_time(after) for before, after in self._stall_events) / 1000
        self._stall_events = []
        return seconds

    def counts(self) -> Tensor:
        """(V + 1, 4 + longer horizons) float per view: own tokens, next_valid tokens, labelled
        observed tokens and observed tokens (lean.learn.rollout.observed_rows), then each
        longer next-state horizon's horizon_valid tokens (none without such a record), then
        each longer horizon's event_valid tokens and its own-ship event_valid tokens (2 x
        longer horizons more; none without such a record, ModelConfig.horizon_events)."""
        own, observed = self.resident["own"], self.resident["observed"]
        labelled = observed & (self.resident["hit_label"] >= 0)
        counts = torch.stack(
            [
                own.sum((0, 2)).float(),
                self.resident["next_valid"].sum((0, 2)).float(),
                labelled.sum((0, 2)).float(),
                observed.sum((0, 2)).float(),
            ],
            1,
        )
        if "horizon_valid" in self.resident:
            counts = torch.cat([counts, self.resident["horizon_valid"].sum((0, 2)).float()], 1)
        if "event_valid" in self.resident:
            counts = torch.cat([counts, self.resident["event_valid"].sum((0, 2)).float()], 1)
        return counts

    def batch_index(
        self, order: Tensor, size: int, minibatches: int = 1
    ) -> tuple[Tensor, list[int]]:
        """Micro-batches of views: `order` (V,) split into `minibatches` near-equal parts, each
        into micro-batches of `size` views with the last padded by the spare view. Returns
        the index (M, size) long on the host and each micro-batch's minibatch. With the packed
        "row_per_size" layout a minibatch's views are split by part first, so that a
        micro-batch holds one part's views."""
        rows, owners = [], []
        for minibatch, views in enumerate(
            torch.tensor_split(order, min(minibatches, order.numel()))
        ):
            for group in self._by_part(views):
                for start in range(0, group.numel(), size):
                    chunk = group[start : start + size]
                    rows.append(
                        torch.cat([chunk, chunk.new_full((size - chunk.numel(),), self.views)])
                    )
                    owners.append(minibatch)
        return torch.stack(rows), owners

    def _by_part(self, views: Tensor) -> list[Tensor]:
        """`views` (host, long) in one group, or by part (in order, empty ones left out) with
        the packed "row_per_size" layout."""
        if self.packing is None or self.packing.mode != "row_per_size":
            return [views]
        parts = self.packing.view_parts(views, self.seats)
        groups = [views[parts == part] for part in range(len(self.packing.parts))]
        return [group for group in groups if group.numel() > 0]

    def _seat_ranges(self) -> list[tuple[int, int]]:
        """The seat ranges a target-pass row stays within: every seat, or each part's rows
        with the packed "row_per_size" layout."""
        if self.packing is None or self.packing.mode != "row_per_size":
            return [(0, self.seats)]
        starts = self.packing.row_starts()
        return list(zip(starts, starts[1:] + [self.seats], strict=True))

    def chain_index(self, size: int) -> Tensor:
        """Micro-batches of whole seats for the target pass: (M, U x k) long on the host, k =
        max(1, size // U) seats per row, segment-major (column u x k + j is segment u of the
        row's j-th seat, view u x S + seat), the last row padded with spare views. With this
        order a row's (T, U x k) records read as each seat's U x T consecutive ticks
        (returns.join_segments)."""
        per_row = max(1, size // self.segments)
        rows = []
        for first, end in self._seat_ranges():
            for start in range(first, end, per_row):
                chosen = torch.arange(start, min(start + per_row, end))
                columns = torch.arange(self.segments)[:, None] * self.seats + chosen[None, :]
                padding = torch.full(
                    (self.segments, per_row - chosen.numel()), self.views, dtype=torch.long
                )
                rows.append(torch.cat([columns, padding], 1).flatten())
        return torch.stack(rows)

    def batches(self, names: tuple[str, ...], index: Tensor):
        """Yield one dict per row of `index` (M, B) (host, long): each name of `names` as
        (T, B, ...) on the device, widened, plus "carry" (the seat axis where the policy
        has it) and "views" (B,). A yielded dict is valid until the next one is asked for.
        From pinned memory the next micro-batch is gathered and copied while the caller
        computes on this one."""
        index_device = (
            index.pin_memory().to(self.device, non_blocking=True)
            if self.device.type == "cuda"
            else index
        )
        large = tuple(name for name in names if name in self.data)
        small = tuple(name for name in names if name in self.resident)

        def finish(batch: dict, views: Tensor, row: int) -> dict:
            for name in small:
                batch[name] = self.resident[name].index_select(1, views)
            batch = {name: widened(value) for name, value in batch.items()}
            batch["carry"] = batch["carry"].movedim(0, SEAT_AXIS).contiguous()
            batch["views"] = views
            if self.packing is not None:
                self._packed(batch, views, index[row, :1])
            return batch

        if not self.pinned:
            for row in range(index.shape[0]):
                views = index_device[row]
                batch = {name: self.data[name].index_select(1, views) for name in large}
                batch["carry"] = self.carry.index_select(0, views)
                yield finish(batch, views, row)
            return

        compute = torch.cuda.current_stream(self.device)
        slots = self._slots(large, index.shape[1])

        def issue(row: int) -> None:
            slot = slots[row % 2]
            began = time.perf_counter()
            slot["copied"].synchronize()  # the staging buffer's previous copy has finished
            waited = time.perf_counter()
            views = index[row]
            for name in large:
                torch.index_select(self.data[name], 1, views, out=slot["staging"][name])
            torch.index_select(self.carry, 0, views, out=slot["staging"]["carry"])
            self.host_wait += waited - began
            self.host_gather += time.perf_counter() - waited
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(slot["released"])
                for name, staged in slot["staging"].items():
                    slot["device"][name].copy_(staged, non_blocking=True)
                slot["copied"].record(self.copy_stream)

        issue(0)
        for row in range(index.shape[0]):
            slot = slots[row % 2]
            if self.timing:
                before, after = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                before.record(compute)
            compute.wait_event(slot["copied"])
            if self.timing:
                after.record(compute)
                self._stall_events.append((before, after))
            if row + 1 < index.shape[0]:
                issue(row + 1)  # gathered on the host while the device works on this one
            yield finish(dict(slot["device"]), index_device[row], row)
            slot["released"].record(compute)

    def _packed(self, batch: dict, views: Tensor, first: Tensor) -> None:
        """A packed run's micro-batch: "packing" (each view's slots' games) and, with the
        "row_per_size" layout, the globals, field mask, reset and carry cut to the part's own
        game tokens (the part of `first`, the micro-batch's first view on the host)."""
        layout = self.packing
        if layout.mode != "row_per_size":
            slot_game = layout.slot_game(self.device).index_select(0, views % self.seats)
            batch["packing"] = Packing(slot_game)
            return
        # Every view, the padding spare view too, as the part's rows.
        part = int(layout.view_parts(first, self.seats)[0])
        slot_game = layout.part_slot_game(part, self.device)
        batch["packing"] = Packing(slot_game.expand(views.shape[0], layout.slots))
        games = layout.call_games(part)
        if games == layout.games:
            return
        for name in ("globals", "field_mask"):
            if name in batch:
                batch[name] = batch[name][:, :, :games]
        if "reset" in batch:
            batch["reset"] = batch["reset"][:, :, :games]
        carry = batch["carry"]
        batch["carry"] = torch.cat([carry[:, :, :games], carry[:, :, layout.games :]], 2)

    def _slots(self, names: tuple[str, ...], size: int) -> list[dict]:
        """Two staging slots for micro-batches of `size` views of `names`: pinned host and
        device buffers, and the events of their last copy and last release. Kept."""
        key = (names, size)
        if key not in self._staging:
            sources = {name: (self.data[name], 1) for name in names} | {"carry": (self.carry, 0)}

            def shape(stored: Tensor, axis: int) -> tuple:
                return stored.shape[:axis] + (size,) + stored.shape[axis + 1 :]

            slots = []
            for _ in range(2):
                slot = {
                    "staging": {
                        name: torch.empty(shape(t, axis), dtype=t.dtype, pin_memory=True)
                        for name, (t, axis) in sources.items()
                    },
                    "device": {
                        name: torch.empty(shape(t, axis), dtype=t.dtype, device=self.device)
                        for name, (t, axis) in sources.items()
                    },
                    "copied": torch.cuda.Event(),
                    "released": torch.cuda.Event(),
                }
                slot["copied"].record(self.copy_stream)
                slot["released"].record(torch.cuda.current_stream(self.device))
                slots.append(slot)
            self._staging[key] = slots
        return self._staging[key]

    def observation(self, batch: dict) -> tuple[Obs, Tensor]:
        """The batch's observation (the game's Obs, every field (T, B, ...)) and position
        offset (T, B, 2), the episode-constant fields looked up by deal row (stored per tick in
        a packed run)."""
        rows = batch["deal_row"]
        fields = {name: batch[name] for name in self.observation_names}

        def look_up(table: Tensor) -> Tensor:
            return table.index_select(0, rows.flatten()).view(rows.shape + table.shape[1:])

        for name in EPISODE_CONSTANT:
            if name not in fields:
                fields[name] = look_up(self.constants[name])
        return Obs(**fields), look_up(self.constants["position_offset"])

    def targets(self, levels: int) -> tuple[Tensor, Tensor]:
        """The update's advantages (T, V + 1, N) and value targets (T, V + 1, N, LEVELS) on the
        device, allocated once."""
        own = self.resident["own"]
        if (
            self.advantage is None
            or self.advantage.shape != own.shape
            or self.target.shape[-1] != levels
        ):
            self.advantage = torch.zeros(own.shape, device=self.device)
            self.target = torch.zeros(own.shape + (levels,), device=self.device)
        return self.advantage, self.target


def _tick(observation: Obs, tick: int) -> Obs:
    """One tick of a stacked observation."""
    return Obs(
        **{field.name: getattr(observation, field.name)[tick] for field in dataclasses.fields(Obs)}
    )
