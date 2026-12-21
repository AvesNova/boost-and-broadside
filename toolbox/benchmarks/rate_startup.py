"""Time to a rating call's first segment, per size, in one process (as `lean.eval rate`).

Each size gets one runner call (lean.eval.runner.play, compiled, refill on, as the planner's
calls) over games among the given networks and the yardstick, with `envs` environments
(default lean.eval.planner.envs_for(size)); the call stops after its first segment. Prints
per size the seconds to the end of that segment (the compile and 32 ticks), then Dynamo's
compile times summed over the process and the compile caches' hits and misses. Nothing is
written to a store.

Usage: `PYTHONPATH=. python toolbox/benchmarks/rate_startup.py NET [NET ...] [--sizes 4 1 16 64]
[--envs E]`, a NET `path.pt:ema` or `path.pt:live`. Run it on an idle GPU.
"""

import argparse
import time

import torch
import torch._dynamo.utils as dynamo_utils

from lean import model
from lean.eval import runner
from lean.eval.leaderboard import game_config
from lean.eval.planner import envs_for
from lean.eval.store import ScriptedAgent
from lean.learn import load_checkpoint, policy_weights


class FirstSegment(Exception):
    """Raised by the progress callback to end a call after its first segment."""


def load(text: str, device) -> tuple:
    path, _, weights = text.rpartition(":")
    checkpoint = load_checkpoint(path, device)
    policy = model.Policy(checkpoint["model_config"]).to(device)
    policy.load_state_dict(policy_weights(checkpoint, weights))
    return policy.eval(), checkpoint["learn_config"]["bf16"]


def queue_of(size: int, games: int, networks: int) -> runner.Queue:
    """Games of every network against the next one and against the yardstick, sides
    alternated."""
    game = torch.arange(games)
    net_a = game % networks
    net_b = torch.where(game % 3 == 2, runner.SCRIPTED, (game + 1) % networks)
    zeros = torch.zeros(games, dtype=torch.long)
    return runner.Queue(zeros, zeros, game % 2, zeros + size, zeros + size, net_a, net_b)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="toolbox/benchmarks/rate_startup.py")
    parser.add_argument("networks", nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 1, 16, 64])
    parser.add_argument("--envs", type=int, default=None)
    arguments = parser.parse_args(argv)
    device = torch.device("cuda")
    loaded = [load(text, device) for text in arguments.networks]
    table = torch.tensor([ScriptedAgent.of().values], dtype=torch.float32, device=device)
    config = game_config()

    def stop(*_):
        raise FirstSegment

    for size in arguments.sizes:
        envs = arguments.envs or envs_for(size)
        queue = queue_of(size, envs + envs // 4, len(loaded))
        started = time.perf_counter()
        try:
            runner.play(
                config, queue, table, [policy for policy, _ in loaded],
                bf16=[precision for _, precision in loaded], envs=envs, minimum_envs=envs,
                compiled=True, progress=stop, refill=lambda records: None, scripted_seats=True,
            )  # fmt: skip
        except FirstSegment:
            pass
        torch.cuda.synchronize()
        print(
            f"{size}v{size}: first segment after {time.perf_counter() - started:.1f} s "
            f"(E {envs}, {len(loaded)} networks)",
            flush=True,
        )
    print(dynamo_utils.compile_times(repr="str", aggregate=True), flush=True)
    for group in ("inductor", "aot_autograd", "stats"):
        values = dynamo_utils.counters.get(group, {})
        shown = {
            name: count for name, count in values.items() if "cache" in name or "graph" in name
        }
        print(f"{group}: {shown}", flush=True)


if __name__ == "__main__":
    main()
