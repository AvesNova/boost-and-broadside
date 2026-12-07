"""The learner's hot paths under torch.compile: the two halves of a rollout tick, the scripted
agent's call, the league networks' moves, the critic's target pass and the
minibatch loss (forward and backward). Adam and the gradient clipping stay eager (the framework
spike found nothing to gain there).

`graphs(shapes)` builds them once per `shapes` (LearnConfig.compile_shapes), on the first
compiled collect or update, through lean.contract.compile_graph: "static" (a training run:
every size fixed, a recompile is an error) or "dynamic" (duck sizing off: each graph compiles
once for every team size, environment count and minibatch size). Static, every size is fixed,
the league routing's too (its table width W and slot count S are fixed for the run,
lean.learn.pool). Importing this module changes nothing.
"""

import functools
from types import SimpleNamespace

from lean.contract import compile_graph
from lean.learn import packing, rollout, training


class PerShape:
    """`function` compiled once per key, `key(*arguments)` (a tuple of sizes): the scripted
    agent's call per environment count and slot count (it runs on the league environments
    and, while the teacher is on, the self-play ones, rollout.scripted_moves; at
    self_play_share 0.5 both are one graph), and a packed run's per-part calls, one graph per
    part's sizes (lean.learn.packing). Each compiles on its first call."""

    def __init__(self, function, shapes: str, key, cuda_graphs: bool = False):
        self.function, self.shapes, self.key = function, shapes, key
        self.cuda_graphs, self.compiled = cuda_graphs, {}

    def __call__(self, *arguments, **keywords):
        key = self.key(*arguments)
        if key not in self.compiled:
            self.compiled[key] = compile_graph(self.function, self.shapes, self.cuda_graphs)
        return self.compiled[key](*arguments, **keywords)


def _state_sizes(first, state, *arguments) -> tuple:
    return tuple(state.exists.shape)


def _advance_sizes(config, game_config, policy, opponent, state, *arguments) -> tuple:
    return tuple(state.exists.shape)


def _game_tokens(config, policy, observation, *arguments) -> tuple:
    """The game tokens of a micro-batch's globals: () unpacked, (G,) packed (one graph per
    part's G with the "row_per_size" layout)."""
    return tuple(observation.globals.shape[2:-1])


def _network_sizes(template, bf16, parameters, buffers, positions, slot_network, views, *rest):
    return tuple(views[0].ship.shape[:2])


@functools.cache
def graphs(shapes: str = "static") -> SimpleNamespace:
    """The compiled functions: act, advance, scripted_actions, league_networks
    (lean.learn.rollout), a packed run's packed_act, packed_advance and
    packed_league_networks (lean.learn.packing: one graph of the packed rows' act, one per
    part's sizes of the others), minibatch_values and minibatch_loss (lean.learn.training), and
    minibatch_loss_cuda_graphs, the loss replayed as CUDA graphs under static shapes
    (LearnConfig.loss_cuda_graphs). Each compiles on its first call."""
    return SimpleNamespace(
        act=compile_graph(rollout.act, shapes),
        advance=compile_graph(rollout.advance, shapes),
        scripted_actions=PerShape(rollout.scripted_actions, shapes, _state_sizes),
        league_networks=compile_graph(rollout.league_networks, shapes),
        packed_act=compile_graph(packing.packed_act, shapes),
        packed_advance=PerShape(rollout.advance, shapes, _advance_sizes),
        packed_league_networks=PerShape(rollout.league_networks, shapes, _network_sizes),
        minibatch_values=PerShape(training.minibatch_values, shapes, _game_tokens),
        minibatch_loss=PerShape(training.minibatch_loss, shapes, _game_tokens),
        minibatch_loss_cuda_graphs=PerShape(
            training.minibatch_loss, shapes, _game_tokens, cuda_graphs=True
        ),
    )
