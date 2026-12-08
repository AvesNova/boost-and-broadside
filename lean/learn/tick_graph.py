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

A replay's outputs (the tick's records) are overwritten by the next replay: anything kept past
it is copied first (the store's copies are waited for, collect's lists take clones).
"""

import dataclasses

import torch
from torch import Tensor


def leaves(tree) -> list:
    """The tensors of `tree` in a fixed order (dataclass fields set by the constructor, named
    tuple and tuple entries, list entries, dict values in insertion order); other values are
    skipped."""
    found = []

    def visit(node):
        if isinstance(node, Tensor):
            found.append(node)
        elif dataclasses.is_dataclass(node) and not isinstance(node, type):
            for field in dataclasses.fields(node):
                if field.init:
                    visit(getattr(node, field.name))
        elif isinstance(node, (tuple, list)):
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            for item in node.values():
                visit(item)

    visit(tree)
    return found


def with_leaves(tree, tensors: list):
    """`tree` rebuilt (new containers) with its tensors replaced by `tensors`, in leaves'
    order."""
    remaining = iter(tensors)

    def build(node):
        if isinstance(node, Tensor):
            return next(remaining)
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            return dataclasses.replace(
                node,
                **{
                    field.name: build(getattr(node, field.name))
                    for field in dataclasses.fields(node)
                    if field.init
                },
            )
        if isinstance(node, tuple) and hasattr(node, "_fields"):
            return type(node)(*(build(item) for item in node))
        if isinstance(node, (tuple, list)):
            return type(node)(build(item) for item in node)
        if isinstance(node, dict):
            return {name: build(item) for name, item in node.items()}
        return node

    rebuilt = build(tree)
    if next(remaining, None) is not None:
        raise ValueError("more tensors than the tree's leaves")
    return rebuilt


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
    """`tick(roots) -> (new_roots, outputs)` captured once as a CUDA graph on buffers holding
    a copy of `roots` (module docstring). `holders`: objects whose tensor attributes the tick
    may reassign (league_holders), restored to their tensors before the capture and updated in
    place by each replay. `roots` is the carried values after the replays so far; `replay()`
    runs one tick and returns its outputs (valid until the next replay)."""

    def __init__(self, tick, roots, holders=()):
        self.roots = with_leaves(roots, [_buffer(tensor) for tensor in leaves(roots)])
        static = leaves(self.roots)
        attributes = _tensor_attributes(holders)
        self.graph = torch.cuda.CUDAGraph()
        compute = torch.cuda.current_stream()
        capture = torch.cuda.Stream(compute.device)
        capture.wait_stream(compute)
        with torch.cuda.stream(capture):
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                new_roots, outputs = tick(self.roots)
                fresh = leaves(new_roots)
                if len(fresh) != len(static):
                    raise RuntimeError(
                        f"the tick returned {len(fresh)} carried tensors for {len(static)}"
                    )
                pairs = []
                for buffer, value in zip(static, fresh, strict=True):
                    if value is buffer:
                        continue
                    if value.shape != buffer.shape or value.dtype != buffer.dtype:
                        raise RuntimeError(
                            f"a carried tensor changed from {tuple(buffer.shape)} "
                            f"{buffer.dtype} to {tuple(value.shape)} {value.dtype}"
                        )
                    pairs.append((buffer, value))
                for holder, name, original in attributes:
                    value = getattr(holder, name)
                    if value is not original:
                        pairs.append((original, value))
                        setattr(holder, name, original)
                # A new value or an output that shares memory with a buffer about to be
                # written is read out before the writes.
                written = {buffer.untyped_storage().data_ptr() for buffer, _ in pairs}

                def safe(value: Tensor) -> Tensor:
                    shared = value.untyped_storage().data_ptr() in written
                    return value.clone() if shared else value

                pairs = [(buffer, safe(value)) for buffer, value in pairs]
                self.outputs = with_leaves(outputs, [safe(value) for value in leaves(outputs)])
                for buffer, value in pairs:
                    buffer.copy_(value)
            finally:
                self.graph.capture_end()
        compute.wait_stream(capture)
        self._outputs = leaves(self.outputs)

    def replay(self, after=None):
        """One tick; returns its outputs in new containers (the tensors are the graph's, valid
        until the next replay). `after`: a stream (the store's copy stream) whose work so far
        reads the previous replay's outputs; the replay waits for it."""
        if after is not None:
            torch.cuda.current_stream().wait_stream(after)
        self.graph.replay()
        return with_leaves(self.outputs, self._outputs)
