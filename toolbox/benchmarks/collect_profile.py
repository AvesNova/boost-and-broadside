"""Where a steady collection tick's time goes: host or GPU.

Runs the real trainer (lean.train, its arguments after `--`) and profiles `ticks` ticks of
the collect of update `update` (counted from the run's first update in this process; 1 is the
first warm one), from tick `skip` of the segment on, with torch.profiler (CPU and CUDA
activity). Prints the window's wall time per tick, the GPU's kernel time per tick (the sum of
kernel durations), the host's launch calls per tick (kernel launches, graph launches, copies)
and every synchronising call (stream or device synchronise, a blocking copy), then one JSON
line; writes the Chrome trace to `trace` when given. The run stops after that update (the
trainer's own graceful stop).

Usage: `PYTHONPATH=. python toolbox/benchmarks/collect_profile.py [update=1] [skip=100]
[ticks=10] [trace=PATH] -- --fork CKPT --out DIR --updates N --wandb off`
"""

import collections
import json
import os
import signal
import sys
import time

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch  # noqa: E402

SYNCHRONISING = ("Synchronize", "cudaMemcpy", "cudaStreamWaitEvent", "cudaEventSynchronize")


def main() -> None:
    split = sys.argv.index("--")
    options = dict(argument.split("=", 1) for argument in sys.argv[1:split])
    update, skip, ticks = (
        int(options.get(name, default))
        for name, default in (("update", 1), ("skip", 100), ("ticks", 10))
    )
    sys.argv = [sys.argv[0], *sys.argv[split + 1 :]]

    from lean import train
    from lean.learn import store as store_module

    collect = train.collect
    state = {"collects": 0, "tick": None, "profiler": None, "began": None, "wall": None}

    def counted_collect(*arguments, **keywords):
        state["tick"] = 0 if state["collects"] == update else None
        state["collects"] += 1
        result = collect(*arguments, **keywords)
        if state["wall"] is not None and state["collects"] == update + 1:
            report(state, ticks, options.get("trace"))
            os.kill(os.getpid(), signal.SIGTERM)
        return result

    write_tick = store_module.RolloutStore.write_tick

    def counted_write_tick(self, segment, tick, records):
        write_tick(self, segment, tick, records)
        if state["tick"] is None:
            return
        if tick == skip - 1:
            torch.cuda.synchronize()
            state["profiler"] = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            state["profiler"].start()
            state["began"] = time.perf_counter()
        elif tick == skip + ticks - 1:
            torch.cuda.synchronize()
            state["wall"] = time.perf_counter() - state["began"]
            state["profiler"].stop()

    train.collect = counted_collect
    store_module.RolloutStore.write_tick = counted_write_tick
    train.main()


def report(state: dict, ticks: int, trace: str | None) -> None:
    profiler = state["profiler"]
    events = profiler.events()
    kernel_us = 0.0
    calls = collections.Counter()
    synchronising = collections.Counter()
    for event in events:
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernel_us += event.device_time
            continue
        name = event.name
        if name.startswith("cuda") or name.startswith("cu"):
            calls[name] += 1
            if any(fragment in name for fragment in SYNCHRONISING):
                synchronising[name] += 1
    wall_ms = state["wall"] * 1000.0 / ticks
    kernel_ms = kernel_us / 1000.0 / ticks
    print(f"collect tick: wall {wall_ms:.2f} ms, kernels {kernel_ms:.2f} ms ({ticks} ticks)")
    for name, count in calls.most_common(12):
        print(f"  {name}: {count / ticks:.1f} a tick")
    print("synchronising calls:", dict(synchronising) or "none")
    if trace:
        profiler.export_chrome_trace(trace)
    print(
        json.dumps(
            {
                "wall_ms_per_tick": round(wall_ms, 3),
                "kernel_ms_per_tick": round(kernel_ms, 3),
                "calls_per_tick": {name: count / ticks for name, count in calls.items()},
                "synchronising": dict(synchronising),
            }
        )
    )
    sys.stdout.flush()


if __name__ == "__main__":
    main()
