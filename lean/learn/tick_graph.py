"""A collection tick replayed as CUDA graphs (LearnConfig.collect_cuda_graphs).

The compiled tick (lean.learn.compiled's act, scripted, league and advance calls, and a packed
run's per-part calls) is a few thousand small kernels, each launched from the host: on a slow
CPU the host's launches, not the GPU, set the tick's time. TickGraph captures the whole tick
(the same compiled calls, nothing compiled anew) into torch.cuda.CUDAGraph and replays it,
one host call a tick.

A replay reads and writes fixed addresses. The tick is captured `copies` times in a chain:
capture k reads the carried values (the game state, the collect carry: `roots`, any tree of
dataclasses, named tuples, tuples, lists and dicts of tensors) that capture k - 1 produced, and
the last copies its new values into the buffers the first reads, so the replays run in turn
with one copy of the carried values every `copies` ticks (the live policy's recurrent carry is
the bulk of it). Tensors the tick reassigns on the league (its tallies:
lean.learn.pool.League.record, draw) are copied back into the tensors they held before the
capture by every replay, and the league's attributes keep pointing at those. Everything else the
tick reads (the policy's weights, the league's network table, the segment's deals) is read at
its address on every replay, so the graphs are valid for one segment: collect captures them
after the segment's first tick (which runs as before and compiles on the first segment) and
frees them at the segment's end; every capture of the process allocates from one memory pool
on one stream, so a segment reuses the previous one's memory. Random draws come from the
device's default generator, which a replay advances as the same kernels launched one by one
would.

A replay's outputs (the tick's records) stay valid until the same capture replays again,
`copies` ticks later: the store's copies of one tick run while the next tick computes (the
capture's next replay waits for them); collect's own lists take clones. The captures share the
pool, so a later capture may place its outputs in blocks an earlier capture used for its
temporaries, which that capture's replay writes again: every capture after the first copies its
outputs into buffers allocated outside the pool before it is captured (the first capture's
outputs are allocated before any other capture's temporaries exist).
"""

import dataclasses

import torch
from torch import Tensor


def _children(node) -> list | None:
    """The values a container holds (dataclass fields set by the constructor, tuple and list
    entries, dict values), None for anything else."""
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return [getattr(node, field.name) for field in dataclasses.fields(node) if field.init]
    if isinstance(node, (tuple, list)):
        return list(node)
    if isinstance(node, dict):
        return list(node.values())
    return None


def _visit(node, found: list) -> None:
    """Append the tensors of `node` to `found` (positions' walk)."""
    if isinstance(node, Tensor):
        found.append(node)
        return
    for item in _children(node) or ():
        _visit(item, found)


def positions(tree) -> list:
    """The tensors of `tree` at every place it holds one, in a fixed order (a tensor held in
    two places is listed twice)."""
    found = []
    _visit(tree, found)
    return found


def leaves(tree) -> list:
    """The distinct tensors of `tree` (positions without repeats, first place first)."""
    seen, found = set(), []
    for tensor in positions(tree):
        if id(tensor) not in seen:
            seen.add(id(tensor))
            found.append(tensor)
    return found


def _build(node, replaced: dict, built: dict, new_containers: bool):
    """`node` rebuilt for with_leaves: `replaced` maps a tensor's id to its new tensor, `built`
    a container's id to its rebuilt one (each container is rebuilt once)."""
    if isinstance(node, Tensor):
        return replaced[id(node)]
    if id(node) in built:
        return built[id(node)]
    children = _children(node)
    if not children:
        return node
    new_children = [_build(item, replaced, built, new_containers) for item in children]
    unchanged = all(new is item for new, item in zip(new_children, children, strict=True))
    if unchanged and not new_containers:
        result = node
    elif dataclasses.is_dataclass(node):
        names = [field.name for field in dataclasses.fields(node) if field.init]
        result = dataclasses.replace(node, **dict(zip(names, new_children, strict=True)))
    elif isinstance(node, tuple) and hasattr(node, "_fields"):
        result = type(node)(*new_children)
    elif isinstance(node, (tuple, list)):
        result = type(node)(new_children)
    else:
        result = dict(zip(node.keys(), new_children, strict=True))
    built[id(node)] = result
    return result


def with_leaves(tree, tensors: list, new_containers: bool = False):
    """`tree` with its distinct tensors (leaves' order) replaced by `tensors`: the containers
    holding a changed tensor rebuilt (every container with `new_containers`), once each (a
    container or tensor held in two places stays one object), everything else kept as it is
    (the compiled graphs guard on such identities). The walk recurses through module
    functions, not a closure calling itself: such a closure is a reference cycle that holds
    the tensors (a replay's outputs, the graphs' memory) until Python's full garbage
    collection, which a training run seldom reaches."""
    old = leaves(tree)
    if len(old) != len(tensors):
        raise ValueError(f"{len(tensors)} tensors for the tree's {len(old)}")
    replaced = {id(tensor): new for tensor, new in zip(old, tensors, strict=True)}
    return _build(tree, replaced, {}, new_containers)


def _buffer(tensor: Tensor) -> Tensor:
    """A fresh tensor with `tensor`'s sizes, strides and values (strides kept: the compiled
    graphs are specialised to them)."""
    buffer = torch.empty_strided(
        tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device
    )
    return buffer.copy_(tensor)


def _tensor_attributes(holders) -> list[tuple[object, str, Tensor]]:
    return [
        (holder, name, value)
        for holder in holders
        for name, value in vars(holder).items()
        if isinstance(value, Tensor)
    ]


def league_holders(league) -> list:
    """The objects whose tensor attributes a tick may reassign: the league and, for a packed
    run's part view (lean.learn.pool.PartLeague), the league behind it; none without one."""
    if league is None:
        return []
    holders = [league]
    inner = getattr(league, "league", None)
    if inner is not None and inner is not league:
        holders.append(inner)
    return holders


_POOLS: dict = {}


def capture_setting(device) -> tuple:
    """(memory pool, capture stream) of the tick graphs on `device`, one each for the process,
    made on first use: the pool is held by a small graph kept for the process (a pool whose
    graphs are all freed cannot take another capture), and every capture runs on the one
    stream (the pool's free memory is reused only on the stream it was taken on)."""
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    if index not in _POOLS:
        pool = torch.cuda.graph_pool_handle()
        anchor = torch.cuda.CUDAGraph()
        compute = torch.cuda.current_stream(index)
        capture = torch.cuda.Stream(index)
        capture.wait_stream(compute)
        with torch.cuda.stream(capture):
            anchor.capture_begin(pool, capture_error_mode="thread_local")
            torch.ones(1, device=torch.device("cuda", index)).add_(1)
            anchor.capture_end()
        compute.wait_stream(capture)
        _POOLS[index] = (pool, capture, anchor)
    return _POOLS[index][:2]


class TickGraph:
    """`tick(roots) -> (new_roots, outputs)` captured `copies` times as CUDA graphs (module
    docstring). `holders`: objects whose tensor attributes the tick may reassign
    (league_holders), restored to their tensors before each capture and updated in place by
    each replay. `roots` is the carried values after the replays so far; `replay()` runs one
    tick and returns its outputs."""

    def __init__(self, tick, roots, holders=(), copies: int = 2):
        first = with_leaves(roots, [_buffer(tensor) for tensor in leaves(roots)])
        attributes = _tensor_attributes(holders)
        pool, self.stream = capture_setting(leaves(first)[0].device)
        self.graphs, self.outputs, self.inputs = [], [], []
        current = first
        for index in range(copies):
            graph = torch.cuda.CUDAGraph()
            last = index == copies - 1
            held = None
            if index > 0:
                # Buffers outside the pool for this capture's outputs (module docstring).
                held = [torch.empty_like(tensor) for tensor in leaves(self.outputs[0])]
            current, outputs = self._capture(
                graph, pool, tick, current, first if last else None, attributes, held
            )
            self.graphs.append(graph)
            self.outputs.append(outputs)
            self.inputs.append(current)
        self.inputs = [first, *self.inputs[:-1]]
        self._outputs = [leaves(outputs) for outputs in self.outputs]
        self.done_reading = [None] * copies
        self.count = 0

    @property
    def roots(self):
        """The carried values the next replay reads (the segment's state after the replays)."""
        return self.inputs[self.count % len(self.graphs)]

    def _capture(self, graph, pool, tick, roots, into, attributes, held=None):
        """Capture `tick` on `roots`; with `into` (a tree of buffers like `roots`) its new
        values are copied there, else they are left as the graph's outputs. With `held` (one
        buffer per distinct output tensor, leaves' order) the other outputs are copied there and
        returned in them. Returns (the new carried values: `into` or the graph's, the other
        outputs)."""
        compute = torch.cuda.current_stream()
        capture = self.stream
        capture.wait_stream(compute)
        with torch.cuda.stream(capture):
            graph.capture_begin(pool, capture_error_mode="thread_local")
            try:
                new_roots, outputs = tick(roots)
                before, after = positions(roots), positions(new_roots)
                if len(before) != len(after):
                    raise RuntimeError(
                        f"the tick returned {len(after)} carried tensors for {len(before)}"
                    )
                for buffer, value in zip(before, after, strict=True):
                    if value.shape != buffer.shape or value.dtype != buffer.dtype:
                        raise RuntimeError(
                            f"a carried tensor changed from {tuple(buffer.shape)} "
                            f"{buffer.dtype} to {tuple(value.shape)} {value.dtype}"
                        )
                pairs = []
                if into is not None:
                    written = {}
                    for buffer, value in zip(positions(into), after, strict=True):
                        if written.setdefault(id(buffer), (buffer, value))[1] is not value:
                            raise RuntimeError("one carried tensor took two new values")
                    pairs = [(b, v) for b, v in written.values() if v is not b]
                for holder, name, original in attributes:
                    value = getattr(holder, name)
                    if value is not original:
                        pairs.append((original, value))
                        setattr(holder, name, original)
                # A new value or an output that shares memory with a buffer about to be
                # written is read out before the writes.
                storages = {buffer.untyped_storage().data_ptr() for buffer, _ in pairs}

                def safe(value: Tensor) -> Tensor:
                    shared = value.untyped_storage().data_ptr() in storages
                    return value.clone() if shared else value

                pairs = [(buffer, safe(value)) for buffer, value in pairs]
                outputs = with_leaves(outputs, [safe(value) for value in leaves(outputs)])
                if held is not None:
                    values = leaves(outputs)
                    if len(values) != len(held):
                        raise RuntimeError(
                            f"the tick returned {len(values)} outputs for {len(held)}"
                        )
                    for buffer, value in zip(held, values, strict=True):
                        if value.shape != buffer.shape or value.dtype != buffer.dtype:
                            raise RuntimeError(
                                f"an output changed from {tuple(buffer.shape)} {buffer.dtype} "
                                f"to {tuple(value.shape)} {value.dtype}"
                            )
                        buffer.copy_(value)
                    outputs = with_leaves(outputs, held)
                for buffer, value in pairs:
                    buffer.copy_(value)
            finally:
                graph.capture_end()
        compute.wait_stream(capture)
        return (new_roots if into is None else into), outputs

    def replay(self, after=None):
        """One tick; returns its outputs in new containers (the tensors are the graph's, valid
        until the same capture replays again, `copies` ticks later). `after`: a stream (the
        store's copy stream) whose work reads earlier replays' outputs; a replay waits for the
        reads queued there before its capture's previous replay was followed by another."""
        compute = torch.cuda.current_stream()
        index = self.count % len(self.graphs)
        if after is not None:
            if self.count > 0:
                previous = (self.count - 1) % len(self.graphs)
                self.done_reading[previous] = after.record_event()
            if self.done_reading[index] is not None:
                compute.wait_event(self.done_reading[index])
        self.graphs[index].replay()
        self.count += 1
        return with_leaves(self.outputs[index], self._outputs[index], new_containers=True)

    def release(self, after=None):
        """Free the graphs once the work queued so far, and `after`'s (a stream still reading
        the replays' outputs), is done with their memory. Returns the carried values (roots)
        in tensors of their own."""
        roots = self.roots
        roots = with_leaves(roots, [_buffer(tensor) for tensor in leaves(roots)])
        if after is not None:
            torch.cuda.current_stream().wait_stream(after)
        del self.graphs, self.outputs, self._outputs, self.inputs
        return roots
