"""lean.learn.tick_graph: the trees' leaves round trip (without reference cycles), and a
replayed tick equals the same tick run one call at a time (carried values, reassigned
tallies, random draws)."""

import dataclasses
import gc
import weakref
from typing import NamedTuple

import pytest
import torch

from lean.learn.tick_graph import TickGraph, league_holders, leaves, with_leaves


@dataclasses.dataclass
class Carry:
    position: torch.Tensor
    count: torch.Tensor
    extra: dict
    label: str = "kept"


class Pair(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor | None


class Tallies:
    def __init__(self, device):
        self.games = torch.zeros(3, device=device)
        self.width = 3

    def record(self, index: torch.Tensor) -> None:
        self.games = self.games.index_add(0, index, torch.ones_like(index, dtype=torch.float32))


class PartView:
    def __init__(self, league):
        self.league = league


def tree(device="cpu"):
    carry = Carry(
        torch.arange(6.0, device=device).view(2, 3),
        torch.zeros((), dtype=torch.long, device=device),
        {"a": torch.ones(2, device=device), "b": [torch.zeros(1, device=device), 3]},
    )
    return (carry, Pair(torch.ones(4, device=device), None))


def test_leaves_round_trip_keeps_structure_and_other_values():
    roots = tree()
    found = leaves(roots)
    assert len(found) == 5
    rebuilt = with_leaves(roots, [tensor + 1 for tensor in found])
    assert isinstance(rebuilt[0], Carry) and isinstance(rebuilt[1], Pair)
    assert rebuilt[0].label == "kept" and rebuilt[0].extra["b"][1] == 3
    assert rebuilt[1].second is None
    assert torch.equal(rebuilt[0].position, roots[0].position + 1)
    assert rebuilt[0] is not roots[0]
    with pytest.raises(ValueError):
        with_leaves(roots, found + [torch.zeros(1)])


def test_rebuilt_trees_are_freed_without_the_garbage_collector():
    # A reference cycle would keep a replay's outputs (graph memory) until a full collection.
    collecting = gc.isenabled()
    gc.disable()
    try:
        original = tree()
        new = [tensor + 1 for tensor in leaves(original)]
        watched = weakref.ref(new[0])
        rebuilt = with_leaves(original, new, new_containers=True)
        container = weakref.ref(rebuilt[0])
        del new, rebuilt
        assert watched() is None and container() is None
    finally:
        if collecting:
            gc.enable()


def test_league_holders_include_the_league_behind_a_part_view():
    league = Tallies("cpu")
    assert league_holders(None) == []
    assert league_holders(league) == [league]
    view = PartView(league)
    holders = league_holders(view)
    assert holders[0] is view and holders[1] is league


def _tick(tallies: Tallies):
    def tick(roots):
        carry, pair = roots
        noise = torch.rand(carry.position.shape, device=carry.position.device)
        position = carry.position * 0.5 + noise
        tallies.record((position[0] * 3).long().clamp(0, 2))
        carry = dataclasses.replace(
            carry,
            position=position,
            count=carry.count + 1,
            extra={"a": carry.extra["a"] + position.sum(), "b": carry.extra["b"]},
        )
        return (carry, pair), {"position": position, "noise_sum": noise.sum()}

    return tick


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_replayed_ticks_equal_ticks_run_one_call_at_a_time():
    device = torch.device("cuda")
    results = []
    for replayed in (False, True):
        torch.manual_seed(7)
        tallies = Tallies(device)
        tick = _tick(tallies)
        roots = tree(device)
        outputs = []
        roots, first = tick(roots)
        games_tensor = tallies.games
        outputs.append(first["position"].clone())
        graph = None
        if replayed:
            graph = TickGraph(tick, roots, league_holders(tallies))
            assert tallies.games is games_tensor  # restored to the tensor it held
        for _ in range(5):  # ends between the two captures
            if graph is None:
                roots, out = tick(roots)
            else:
                out = graph.replay()
            outputs.append(out["position"].clone())
        if graph is not None:
            roots = graph.release()
            assert tallies.games is games_tensor
        results.append((roots, outputs, tallies.games.clone()))
    (eager_roots, eager_outputs, eager_games), (graph_roots, graph_outputs, graph_games) = results
    for eager, replay in zip(eager_outputs, graph_outputs, strict=True):
        torch.testing.assert_close(replay, eager)
    assert not torch.equal(graph_outputs[1], graph_outputs[2])  # fresh draws every replay
    torch.testing.assert_close(graph_games, eager_games)
    assert int(graph_roots[0].count) == 6
    for eager, replay in zip(leaves(eager_roots), leaves(graph_roots), strict=True):
        torch.testing.assert_close(replay, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_segments_reuse_the_graphs_memory():
    device = torch.device("cuda")
    tallies = Tallies(device)
    tick = _tick(tallies)
    roots = tree(device)
    reserved = []
    for _ in range(8):
        roots, _ = tick(roots)
        graph = TickGraph(tick, roots, league_holders(tallies))
        for _ in range(3):
            graph.replay()
        roots = graph.release()
        torch.cuda.synchronize()
        segments = torch.cuda.memory._snapshot()["segments"]
        reserved.append(
            sum(s["total_size"] for s in segments if tuple(s["segment_pool_id"]) != (0, 0))
        )
    assert reserved[-1] == reserved[1]
