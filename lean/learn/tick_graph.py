"""A collection tick replayed as one CUDA graph (LearnConfig.collect_cuda_graphs).

The compiled tick (lean.learn.compiled's act, scripted, league and advance calls, and a packed
run's per-part calls) is a few thousand small kernels, each launched from the host: on a slow
CPU the host's launches, not the GPU, set the tick's time. TickGraph captures one whole tick
(the same compiled calls, nothing compiled anew) into a torch.cuda.CUDAGraph and replays it,
one host call a tick.

A replay reads and writes fixed addresses. The tick's carried values (the game state, the
collect carry: `roots`, any tree of dataclasses, named tuples, tuples, lists and dicts of
tensors) live in buffers the graph owns: each replay reads them and, at its end, copies the
tick's new values back into them. Tensors the tick reassigns on the league (its tallies:
lean.learn.pool.League.record, draw) are copied back into the tensors they held before the
capture the same way, and the league's attributes keep pointing at those. Everything else the
tick reads (the policy's weights, the league's network table, the segment's deals) is read at
its address on every replay, so a graph is valid for one segment: collect captures it after
the segment's first tick (which runs as before and compiles on the first segment) and frees it
at the segment's end. Random draws come from the device's default generator, which a replay
advances as the same kernels launched one by one would.

A replay's outputs (the tick's records) are overwritten by a later replay: the tick is captured
twice, each graph with its own outputs, and the replays alternate, so the store's copies of one
tick run while the next tick computes (the replay after waits for them); collect's own lists
take clones.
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


def positions(tree) -> list:
    """The tensors of `tree` at every place it holds one, in a fixed order (a tensor held in
    two places is listed twice)."""
    found = []

    def visit(node):
        if isinstance(node, Tensor):
            found.append(node)
            return
        for item in _children(node) or ():
            visit(item)

    visit(tree)
    return found


def leaves(tree) -> list:
    """The distinct tensors of `tree` (positions without repeats, first place first)."""
    seen, found = set(), []
    for tensor in positions(tree):
        if id(tensor) not in seen:
            seen.add(id(tensor))
            found.append(tensor)
    return found


def with_leaves(tree, tensors: list, new_containers: bool = False):
    """`tree` with its distinct tensors (leaves' order) replaced by `tensors`: the containers
    holding a changed tensor rebuilt (every container with `new_containers`), once each (a
    container or tensor held in two places stays one object), everything else kept as it is
    (the compiled graphs guard on such identities)."""
    old = leaves(tree)
    if len(old) != len(tensors):
        raise ValueError(f"{len(tensors)} tensors for the tree's {len(old)}")
    replaced = {id(tensor): new for tensor, new in zip(old, tensors, strict=True)}
    built = {}

    def build(node):
        if isinstance(node, Tensor):
            return replaced[id(node)]
        if id(node) in built:
            return built[id(node)]
        children = _children(node)
        if not children:
            return node
        new_children = [build(item) for item in children]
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

    return build(tree)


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


class TickGraph:
    """`tick(roots) -> (new_roots, outputs)` captured as CUDA graphs on buffers holding a copy
    of `roots` (module docstring). `holders`: objects whose tensor attributes the tick may
    reassign (league_holders), restored to their tensors before each capture and updated in
    place by each replay. `roots` is the carried values after the replays so far; `replay()`
    runs one tick and returns its outputs.

    The tick is captured `copies` times (one memory pool: the graphs replay one after
    another), each with its own outputs, and the replays take them in turn: a replay's outputs
    stay valid while the next `copies` - 1 ticks run, so the store's copies of one tick overlap
    the next tick's work."""

    def __init__(self, tick, roots, holders=(), copies: int = 2):
        self.roots = with_leaves(roots, [_buffer(tensor) for tensor in leaves(roots)])
        attributes = _tensor_attributes(holders)
        self.graphs, self.outputs = [], []
        for _ in range(copies):
            graph = torch.cuda.CUDAGraph()
            pool = self.graphs[0].pool() if self.graphs else None
            self.outputs.append(self._capture(graph, pool, tick, attributes))
            self.graphs.append(graph)
        self._outputs = [leaves(outputs) for outputs in self.outputs]
        self.done_reading = [None] * copies
        self.count = 0

    def _capture(self, graph, pool, tick, attributes):
        compute = torch.cuda.current_stream()
        capture = torch.cuda.Stream(compute.device)
        capture.wait_stream(compute)
        with torch.cuda.stream(capture):
            graph.capture_begin(pool, capture_error_mode="thread_local")
            try:
                new_roots, outputs = tick(self.roots)
                before, after = positions(self.roots), positions(new_roots)
                if len(before) != len(after):
                    raise RuntimeError(
                        f"the tick returned {len(after)} carried tensors for {len(before)}"
                    )
                written = {}
                for buffer, value in zip(before, after, strict=True):
                    if value.shape != buffer.shape or value.dtype != buffer.dtype:
                        raise RuntimeError(
                            f"a carried tensor changed from {tuple(buffer.shape)} "
                            f"{buffer.dtype} to {tuple(value.shape)} {value.dtype}"
                        )
                    if written.setdefault(id(buffer), (buffer, value))[1] is not value:
                        raise RuntimeError("one carried tensor took two new values")
                pairs = [
                    (buffer, value) for buffer, value in written.values() if value is not buffer
                ]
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
                for buffer, value in pairs:
                    buffer.copy_(value)
            finally:
                graph.capture_end()
        compute.wait_stream(capture)
        return outputs

    def replay(self, after=None):
        """One tick; returns its outputs in new containers (the tensors are the graph's, valid
        until the replay `copies` ticks later). `after`: a stream (the store's copy stream)
        whose work reads earlier replays' outputs; a replay waits for the reads queued there
        before the previous replay, the ones of its own outputs."""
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

    def release(self, after=None) -> None:
        """Free the graphs and their memory once the work queued so far, and `after`'s (a
        stream still reading the replays' outputs), is done with them."""
        if after is not None:
            torch.cuda.current_stream().wait_stream(after)
        del self.graphs, self.outputs, self._outputs
