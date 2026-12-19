"""Sizes from a memory probe: how many environments run at once and how many views a
micro-batch holds, chosen for the machine, the update itself unchanged.

    python -m lean.learn.autosize --team-size 64 [--envs 2048] [--segments-per-update 1]
        [--micro-batch-views 2] [--memory-fraction 0.8] [--device cuda]
    python -m lean.train --auto-size --team-size 64 --out DIR     # probes, then trains

The logical batch is fixed: an update is `environments x segments_per_update x segment_ticks`
environment ticks (LearnConfig's, or `--envs` and `--segments-per-update`), split into
`minibatches` optimiser steps an epoch. Every hyperparameter is defined on it (the learning
rate and its warm-up in optimiser steps, the minibatch's views, epochs, the league's schedule
in environment steps), so none changes here. What the probe chooses is how the batch is laid
out on the machine:

- the environments run at once, E = environments / 2^k, with segments_per_update x 2^k
  segments an update (the same environment ticks and the same views, V = segments x seats;
  each game then runs 2^k times further within one update, on policy weights as old);
- `micro_batch_views` (memory and speed only: gradients accumulate over a minibatch's
  micro-batches, lean.learn.training), the largest power of two up to the configured one
  that fits.

The probe (`choose`), eager, on a throwaway policy of the run's model with the league open
(RL's memory: the averages' and the snapshots' slots): (1) a few ticks of the real collect
at two small E and a line through their peaks (every large tensor has an environment or seat
axis), the largest E the line puts within the budget, then a measurement at that E (halved
while it does not fit); (2) one segment of the real length at a few environments and one
real update on it per micro-batch size, largest first. The rollout store grows with the
logical batch, not with E: its bytes are measured on the probe's store and scaled to the
update's views and ticks (on a GPU the large records are in pinned host memory, checked
against the host's free memory; the masks and labels stay on the device). The predicted peak
of a layout is the store on the device plus the larger of the collect's peak at E and the
update's peak at the micro-batch size; a layout fits when that is within `memory_fraction`
of the device's free memory (the rest is left for the compiled graphs, the diagnostics pass
and fragmentation: the probe is eager, and peaks are allocated bytes, not reserved).

A run keeps its layout: the checkpoint's LearnConfig and plan hold it, so `--resume` never
probes again. On the CPU the "device" is the host's memory (resident set size, read from
/proc), for tests and small runs.
"""

import argparse
import dataclasses
import gc
import time
from pathlib import Path

import torch

from lean import game, model, scripted
from lean.contract import BULLET_SLOTS
from lean.learn.config import LearnConfig
from lean.learn.pool import League
from lean.learn.rollout import Opponent, collect, start
from lean.learn.store import RolloutStore
from lean.learn.training import make_optimiser, update
from lean.learn.weights import WeightAverages

PROBE_SEED = 49  # the probe's own generator (the run's draws are untouched)
MINIMUM_ENVIRONMENTS = 8
BASE_ENVIRONMENTS = (16, 32)  # the two small sizes the line is fitted through
COLLECT_TICKS = BULLET_SLOTS  # ticks of the collect probe (a full bullet ring in flight)
LEARN_ENVIRONMENTS = 4  # environments of the update probe's segment
GIB = 2**30


class Memory:
    """Allocated bytes on the device: now, the peak since `reset`, and what is free for this
    process. A GPU: torch's allocator. The CPU: the process's resident set (VmRSS, VmHWM;
    the peak reset through /proc/self/clear_refs) and the host's MemAvailable."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.cuda = device.type == "cuda"

    def _status(self, name: str) -> int:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(name + ":"):
                return int(line.split()[1]) * 1024
        raise RuntimeError(f"/proc/self/status has no {name}")

    def reset(self) -> None:
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        else:
            Path("/proc/self/clear_refs").write_text("5")

    def current(self) -> int:
        if self.cuda:
            torch.cuda.synchronize(self.device)
            return torch.cuda.memory_allocated(self.device)
        return self._status("VmRSS")

    def peak(self) -> int:
        if self.cuda:
            torch.cuda.synchronize(self.device)
            return torch.cuda.max_memory_allocated(self.device)
        return self._status("VmHWM")

    def available(self) -> int:
        """Bytes this process could hold in all: what is free plus what it holds already."""
        if self.cuda:
            free, _ = torch.cuda.mem_get_info(self.device)
            return free + torch.cuda.memory_reserved(self.device)
        return host_available() + self.current()

    def release(self) -> None:
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()


def host_available() -> int:
    """The host's MemAvailable in bytes."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("/proc/meminfo has no MemAvailable")


def store_bytes(store: RolloutStore, device: torch.device) -> tuple[int, int]:
    """(bytes on the device, bytes in pinned host memory) of a store's records."""
    tensors = [*store.data.values(), *store.resident.values(), *store.constants.values()]
    tensors.append(store.carry)
    for name in ("bootstrap", "advantage", "target"):
        if getattr(store, name, None) is not None:
            tensors.append(getattr(store, name))
    on_device = sum(t.nbytes for t in tensors if t.device.type == device.type)
    return on_device, sum(t.nbytes for t in tensors) - on_device


@dataclasses.dataclass
class CollectProbe:
    """One collect measurement at `environments`: bytes, the probe's store excluded."""

    environments: int
    peak: int  # the collect's peak
    held: int  # what stays allocated after it (the model, the league, the games, the carries)
    store_device: int  # the probe store's bytes on the device, per environment tick
    store_host: int  # and in pinned host memory, per environment tick
    seconds: float


@dataclasses.dataclass
class LearnProbe:
    """One update measurement at `micro_batch_views`: its peak above what was held before."""

    micro_batch_views: int
    extra: int
    seconds_per_view: float


@dataclasses.dataclass
class Layout:
    """The chosen layout and the probe's record (`lines` prints it)."""

    environments: int
    segments_per_update: int
    micro_batch_views: int
    predicted_peak: int
    budget: int
    store_device: int
    store_host: int
    collect: list[CollectProbe]
    learn: list[LearnProbe]
    team_size: int
    update_ticks: int

    def apply(self, config: LearnConfig) -> LearnConfig:
        return dataclasses.replace(
            config,
            segments_per_update=self.segments_per_update,
            micro_batch_views=self.micro_batch_views,
        )

    def lines(self) -> list[str]:
        size = self.team_size
        out = [
            f"auto-size: {size}v{size}, logical batch {self.update_ticks} environment ticks an "
            f"update; budget {self.budget / GIB:.2f} GiB",
            f"auto-size: rollout store {self.store_device / GIB:.2f} GiB on the device, "
            f"{self.store_host / GIB:.2f} GiB pinned on the host",
        ]
        for row in self.collect:
            out.append(
                f"auto-size: collect at {row.environments} environments: peak "
                f"{row.peak / GIB:.3f} GiB, held {row.held / GIB:.3f} GiB (store excluded), "
                f"{row.seconds:.1f} s"
            )
        for row in self.learn:
            out.append(
                f"auto-size: update at {row.micro_batch_views} views a micro-batch: "
                f"{row.extra / GIB:.3f} GiB above the held, {row.seconds_per_view:.2f} s a view"
            )
        out.append(
            f"auto-size: chosen {self.environments} environments x {self.segments_per_update} "
            f"segments, {self.micro_batch_views} views a micro-batch; predicted peak "
            f"{self.predicted_peak / GIB:.2f} GiB"
        )
        return out


def _stage(config: LearnConfig, game_config, model_config, envs: int, device):
    """A throwaway RL stage's parts at `envs` environments: policy, opponent, state, carry and
    the probe's generator."""
    policy = model.Policy(model_config).to(device)
    league = League(config, device)
    scripted_config = scripted.ScriptedConfig()
    league.open(policy, WeightAverages(policy, config), scripted_config)
    opponent = Opponent(scripted_config, league)
    generator = torch.Generator(device=device).manual_seed(PROBE_SEED)
    state, carry = start(config, game_config, policy, opponent, envs, generator)
    return policy, opponent, state, carry, generator


def probe_collect(
    config: LearnConfig, game_config, model_config, envs: int, ticks: int, memory: Memory
) -> CollectProbe:
    """A `ticks`-tick collect at `envs` environments (eager, the teacher recorded)."""
    device = memory.device
    memory.release()
    before = memory.current() if not memory.cuda else 0
    began = time.perf_counter()
    policy, opponent, state, carry, generator = _stage(
        config, game_config, model_config, envs, device
    )
    store = RolloutStore(1, config.stream_rollout)
    memory.reset()
    rollout = collect(
        config, game_config, policy, opponent, state, carry, ticks, generator, store=store
    )
    peak = memory.peak()
    del state, carry
    memory.release()
    held = memory.current()
    on_device, on_host = store_bytes(store, device)
    del rollout, store, policy, opponent
    memory.release()
    env_ticks = envs * ticks
    return CollectProbe(
        envs,
        peak - before - on_device,
        held - before - on_device,
        on_device // env_ticks,
        on_host // env_ticks,
        time.perf_counter() - began,
    )


def probe_learn(
    config: LearnConfig, game_config, model_config, sizes: list[int], budget: int, memory: Memory
) -> list[LearnProbe]:
    """One segment of the real length at LEARN_ENVIRONMENTS environments, then one update (one
    epoch, one minibatch, RL with the teacher term) per micro-batch size of `sizes` (largest
    first), stopping after the first whose extra bytes are within `budget`."""
    device = memory.device
    policy, opponent, state, carry, generator = _stage(
        config, game_config, model_config, LEARN_ENVIRONMENTS, device
    )
    store = RolloutStore(1, config.stream_rollout)
    collect(
        config,
        game_config,
        policy,
        opponent,
        state,
        carry,
        config.segment_ticks,
        generator,
        store=store,
    )
    del state, carry
    rows = []
    for size in sizes:
        probe_config = dataclasses.replace(
            config, segments_per_update=1, minibatches=1, epochs=1, micro_batch_views=size
        )
        optimiser = make_optimiser(probe_config, policy)
        memory.release()
        held = memory.current()
        memory.reset()
        began = time.perf_counter()
        try:
            update(
                probe_config,
                policy,
                optimiser,
                store,
                teacher_weight=config.teacher_coefficient,
                generator=generator,
                total_steps=1,  # a one-step stage: any learning-rate decay has its length
            )
            extra = memory.peak() - held
        except torch.OutOfMemoryError:
            extra = budget + 1
        del optimiser
        rows.append(LearnProbe(size, extra, (time.perf_counter() - began) / store.views))
        if extra <= budget:
            break
    return rows


def halvings(value: int, floor: int) -> list[int]:
    """value, value / 2, ... down to `floor`, while the halves are whole."""
    out = [value]
    while out[-1] % 2 == 0 and out[-1] // 2 >= floor:
        out.append(out[-1] // 2)
    return out


def choose(
    config: LearnConfig,
    game_config,
    model_config,
    envs: int,
    device: torch.device,
    memory_fraction: float = 0.8,
    budget: int | None = None,
    host_budget: int | None = None,
) -> Layout:
    """The layout for a logical batch of `envs` x config.segments_per_update segments (module
    docstring). `budget`, `host_budget`: bytes, instead of `memory_fraction` of what is free
    (tests). Raises MemoryError when no layout fits."""
    memory = Memory(device)
    if budget is None:
        budget = int(memory_fraction * memory.available())
    pinned = config.stream_rollout and memory.cuda
    if host_budget is None:
        host_budget = int(memory_fraction * host_available()) if pinned else 0
    ticks = config.segment_ticks
    update_ticks = envs * config.segments_per_update * ticks
    candidates = halvings(envs, MINIMUM_ENVIRONMENTS)
    collect_ticks = min(COLLECT_TICKS, ticks)
    size = config.team_size_maximum

    def measured(count: int) -> CollectProbe:
        try:
            return probe_collect(config, game_config, model_config, count, collect_ticks, memory)
        except torch.OutOfMemoryError:
            memory.release()
            return CollectProbe(count, budget + 1, budget + 1, 0, 0, 0.0)

    # The line through two small sizes, after one discarded probe (the first builds the game's
    # and the scripted agent's tables, kept for the process: not a cost per environment).
    base = sorted({min(count, candidates[0]) for count in BASE_ENVIRONMENTS})
    base = [count for count in base if count >= candidates[-1]] or [candidates[-1]]
    measured(base[0])
    probes = {count: measured(count) for count in base}
    first = probes[base[0]]
    store_device = first.store_device * update_ticks
    store_host = first.store_host * update_ticks
    if pinned and store_host > host_budget:
        raise MemoryError(
            f"the rollout store of a {update_ticks}-tick update at {size}v{size} needs "
            f"{store_host / GIB:.1f} GiB of pinned host memory, {host_budget / GIB:.1f} GiB is "
            "within the budget: a smaller logical batch (--envs, a different update) or more RAM"
        )
    room = budget - store_device
    if len(base) == 2:
        last = probes[base[1]]
        slope = max(0.0, (last.peak - first.peak) / (last.environments - first.environments))
    else:
        last, slope = first, first.peak / first.environments
    fitting = [
        count
        for count in candidates
        if last.peak + slope * (count - last.environments) <= room or count <= base[0]
    ]
    # Largest first; each measured before it is taken.
    chosen = None
    for count in fitting:
        if count not in probes:
            probes[count] = measured(count)
        if probes[count].peak <= room:
            chosen = probes[count]
            break
    learn: list[LearnProbe] = []
    sizes = halvings(config.micro_batch_views, 1)
    while chosen is not None:
        learn_room = room - chosen.held
        learn = probe_learn(config, game_config, model_config, sizes, learn_room, memory)
        if learn[-1].extra <= learn_room:
            break
        # Not even the smallest micro-batch beside this many environments: fewer of them.
        smaller = [count for count in candidates if count < chosen.environments]
        chosen = None
        for count in smaller:
            if count not in probes:
                probes[count] = measured(count)
            if probes[count].peak <= room:
                chosen = probes[count]
                break
    rows = [probes[count] for count in sorted(probes)]
    if chosen is None:
        raise MemoryError(
            f"no layout of a {update_ticks}-tick update at {size}v{size} fits "
            f"{budget / GIB:.1f} GiB: the store alone is {store_device / GIB:.1f} GiB on the "
            f"device, the smallest collect ({rows[0].environments} environments) "
            f"{rows[0].peak / GIB:.1f} GiB"
            + (f", the smallest update {learn[-1].extra / GIB:.1f} GiB" if learn else "")
        )
    return Layout(
        chosen.environments,
        config.segments_per_update * (envs // chosen.environments),
        learn[-1].micro_batch_views,
        store_device + max(chosen.peak, chosen.held + learn[-1].extra),
        budget,
        store_device,
        store_host,
        rows,
        learn,
        size,
        update_ticks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--team-size", type=int, default=None)
    parser.add_argument("--envs", type=int, default=None, help="default: LearnConfig.environments")
    parser.add_argument("--segments-per-update", type=int, default=None)
    parser.add_argument("--segment-ticks", type=int, default=None)
    parser.add_argument("--micro-batch-views", type=int, default=None, help="the largest tried")
    parser.add_argument("--memory-fraction", type=float, default=0.8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args()
    config = LearnConfig()
    changes = {
        "segments_per_update": arguments.segments_per_update,
        "segment_ticks": arguments.segment_ticks,
        "micro_batch_views": arguments.micro_batch_views,
        "team_size_minimum": arguments.team_size,
        "team_size_maximum": arguments.team_size,
    }
    config = dataclasses.replace(
        config, **{name: value for name, value in changes.items() if value is not None}
    )
    envs = arguments.envs or config.environments
    game_config = game.GameConfig(training_spawn=True)
    model_config = model.ModelConfig.for_arena(
        game_config.arena_radius,
        value_level_names=config.level_names,
        aggression_input=config.aggression_dial,
    )
    layout = choose(
        config,
        game_config,
        model_config,
        envs,
        torch.device(arguments.device),
        arguments.memory_fraction,
    )
    print("\n".join(layout.lines()))
    print(
        "the same layout, by hand: python -m lean.train "
        f"--team-size {config.team_size_maximum} --envs {layout.environments} "
        f"--segments-per-update {layout.segments_per_update} "
        f"--micro-batch-views {layout.micro_batch_views}"
    )


if __name__ == "__main__":
    main()
