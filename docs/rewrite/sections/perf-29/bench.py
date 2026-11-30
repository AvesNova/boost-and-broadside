"""Queue item 29: the real trainer (lean.train.run_stage) at the real shapes, timed per part,
with the league optionally filled to its cap; or a torch.profiler pass over a few ticks and
micro-batches.

    WANDB_MODE=disabled PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/perf-29/bench.py \\
        --stage bc|rl [--updates 3] [--fill] [--profile] [--label TEXT] [--out rows.jsonl]
        [--recurrence rg_lru|gru] [--recurrent-width N] [--micro N] [--no-loss-graphs] [--chunks N]

`--fill` (RL): the league's snapshot members at their cap (LearnConfig.snapshot_members), copies
of the fresh policy, and the uniform average, before the first collect (League.after_update
over the schedule's points), so every network slot runs as in a long run's steady state.

Per update: collect s, target pass s, the rest of the update (the loss loop and Adam) s and the
trainer's own line. Every number after a torch.cuda.synchronize. `--profile`: one warm update,
then torch.profiler over PROFILE_TICKS collect ticks and PROFILE_MICRO loss micro-batches:
kernel time against wall time, the top kernels and host calls (a JSON line and a trace in
DATA/perf29/).
"""

import argparse
import dataclasses
import json
import os
import subprocess
import time

import torch

import lean.learn.training as training_module
import lean.train as train
from lean import game, model
from lean.learn import LearnConfig

DATA = "/home/vizia/avesnova/boost-and-broadside/data/perf29"
PROFILE_TICKS = 24
PROFILE_MICRO = 40


def machine() -> dict:
    return {
        "power": subprocess.run(
            ["powerprofilesctl", "get"], capture_output=True, text=True
        ).stdout.strip(),
        "load": os.getloadavg(),
        "commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "time": time.strftime("%H:%M:%S"),
    }


def fill_league(stage, policy, config) -> None:
    league = stage.league
    stage.averages.update(policy, 10**9)  # the uniform average holds an update
    points = league.schedule.points(10**13)
    for step in points:
        if league.snapshots >= config.snapshot_members:
            break
        member = league.after_update(
            policy, stage.averages, step - 1, step, stage.carry.member, stage.carry.slot
        )
        stage.carry = dataclasses.replace(stage.carry, member=member)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("bc", "rl"), default="bc")
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--fill", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default=None)
    parser.add_argument("--envs", type=int, default=None)
    parser.add_argument("--micro", type=int, default=None, help="LearnConfig.micro_batch_views")
    parser.add_argument("--spares", type=int, default=None, help="LearnConfig.league_spare_slots")
    parser.add_argument(
        "--capacity-factor", type=float, default=None, help="LearnConfig.league_capacity_factor"
    )
    parser.add_argument(
        "--recurrence", choices=("rg_lru", "gru"), default="rg_lru", help="ModelConfig.recurrence"
    )
    parser.add_argument(
        "--recurrent-width", type=int, default=None, help="ModelConfig.recurrent_width"
    )
    parser.add_argument(
        "--no-loss-graphs", action="store_true", help="LearnConfig.loss_cuda_graphs False"
    )
    parser.add_argument("--chunks", type=int, default=None, help="LearnConfig.policy_step_chunks")
    arguments = parser.parse_args()
    os.makedirs(DATA, exist_ok=True)

    device = torch.device("cuda")
    config = LearnConfig(diagnostics_every=0)
    if arguments.micro is not None:
        config = dataclasses.replace(config, micro_batch_views=arguments.micro)
    if arguments.chunks is not None:
        config = dataclasses.replace(config, policy_step_chunks=arguments.chunks)
    if arguments.no_loss_graphs:
        config = dataclasses.replace(config, loss_cuda_graphs=False)
    if arguments.spares is not None:
        config = dataclasses.replace(config, league_spare_slots=arguments.spares)
    if arguments.capacity_factor is not None:
        config = dataclasses.replace(config, league_capacity_factor=arguments.capacity_factor)
    envs = arguments.envs or config.environments
    game_config = game.GameConfig(training_spawn=True)
    generator = torch.Generator(device=device).manual_seed(train.GENERATOR_SEED_OFFSET)
    torch.manual_seed(0)
    model_config = model.ModelConfig.for_arena(
        game_config.arena_radius,
        value_level_names=config.level_names,
        recurrence=arguments.recurrence,
        recurrent_width=arguments.recurrent_width,
    )
    policy = model.Policy(model_config).to(device)
    stage = train.new_stage(
        arguments.stage, arguments.updates, config, game_config, policy, envs, generator
    )
    if arguments.fill:
        fill_league(stage, policy, config)
    setting = {
        "label": arguments.label,
        "stage": arguments.stage,
        "fill": arguments.fill,
        "snapshots": stage.league.snapshots,
        "envs": envs,
        "micro_batch_views": config.micro_batch_views,
        "loss_cuda_graphs": config.loss_cuda_graphs,
        "policy_step_chunks": config.policy_step_chunks,
        "league_spare_slots": config.league_spare_slots,
        "league_capacity_factor": config.league_capacity_factor,
        "recurrence": model_config.recurrence,
        "state_width": model_config.state_width,
        "parameters": model.parameter_counts(model_config),
        **machine(),
    }
    print(json.dumps(setting), flush=True)

    def persist(row: dict) -> None:
        if arguments.out:
            with open(arguments.out, "a") as file:
                file.write(json.dumps({**setting, **row}) + "\n")

    timed: dict[str, list[float]] = {"collect": [], "target_pass": [], "update": []}

    def timing(name, function):
        def wrapped(*args, **kwargs):
            torch.cuda.synchronize()
            began = time.perf_counter()
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            timed[name].append(time.perf_counter() - began)
            return result

        return wrapped

    if arguments.profile:
        profile(arguments, config, game_config, policy, stage, generator, setting)
        return

    original_collect, original_update = train.collect, train.update
    train.collect = timing("collect", original_collect)
    train.update = timing("update", original_update)
    training_module.target_pass = timing("target_pass", training_module.target_pass)
    began = time.perf_counter()
    train.run_stage(stage, config, game_config, policy, generator, True, None, {})
    total = time.perf_counter() - began
    steps = envs * config.segment_ticks * config.segments_per_update
    rows = []
    for index in range(arguments.updates):
        collect = timed["collect"][index]
        update = timed["update"][index]
        target = timed["target_pass"][index]
        row = {
            "update": index,
            "collect_s": round(collect, 3),
            "target_pass_s": round(target, 3),
            "loss_loop_s": round(update - target, 3),
            "update_s": round(update, 3),
            "loop_steps_per_s": round(steps / (collect + update)),
        }
        rows.append(row)
        persist(row)
        print("ROW", json.dumps(row), flush=True)
    steady = rows[1:] or rows
    summary = {
        "summary": True,
        **{
            name: round(sum(row[name] for row in steady) / len(steady), 3)
            for name in ("collect_s", "target_pass_s", "loss_loop_s", "update_s")
        },
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "total_s": round(total, 1),
        "end": machine(),
    }
    summary["steps_per_s"] = round(steps / (summary["collect_s"] + summary["update_s"]))
    persist(summary)
    print("SUMMARY", json.dumps(summary), flush=True)


def profile(arguments, config, game_config, policy, stage, generator, setting) -> None:
    from torch.profiler import ProfilerActivity, profile

    from lean import scripted
    from lean.learn import Opponent, RolloutStore, collect, update
    from lean.learn.compiled import graphs

    opponent = Opponent(scripted.ScriptedConfig(), stage.league)
    store = RolloutStore(config.segments_per_update, config.stream_rollout)
    teacher = arguments.stage == "bc"
    if not teacher:
        store.drop("teacher")
    # One warm update (the compile).
    rollout = collect(
        config,
        game_config,
        policy,
        opponent,
        stage.state,
        stage.carry,
        config.segment_ticks,
        generator,
        compiled=True,
        store=store,
        teacher=teacher,
    )
    stage.state, stage.carry = rollout.state, rollout.carry
    del rollout
    update(
        config, policy, stage.optimiser, store, generator=generator, compiled=True, cloning=teacher
    )
    torch.cuda.synchronize()
    compiled = graphs("static")

    # Collect: a short segment into its own store, profiled whole.
    small = RolloutStore(1, config.stream_rollout)
    if not teacher:
        small.drop("teacher")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        began = time.perf_counter()
        rollout = collect(
            config,
            game_config,
            policy,
            opponent,
            stage.state,
            stage.carry,
            PROFILE_TICKS,
            generator,
            compiled=True,
            store=small,
            teacher=teacher,
        )
        torch.cuda.synchronize()
        wall = time.perf_counter() - began
    stage.state, stage.carry = rollout.state, rollout.carry
    del rollout, small
    report(prof, wall, "collect", PROFILE_TICKS, setting, arguments)

    # The loss: PROFILE_MICRO micro-batches inside a real update (the profiler steps per call).
    name = "minibatch_loss_cuda_graphs" if config.loss_cuda_graphs else "minibatch_loss"
    loss = getattr(compiled, name)
    holder = {}
    calls = {"count": 0}
    start_at = 200

    class Wrapped:
        def __call__(self, *args, **kwargs):
            calls["count"] += 1
            if calls["count"] == start_at:
                torch.cuda.synchronize()
                holder["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
                holder["prof"].__enter__()
                holder["began"] = time.perf_counter()
            if calls["count"] == start_at + PROFILE_MICRO:
                torch.cuda.synchronize()
                holder["wall"] = time.perf_counter() - holder["began"]
                holder["prof"].__exit__(None, None, None)
            return loss(*args, **kwargs)

    setattr(compiled, name, Wrapped())
    try:
        update(
            config,
            policy,
            stage.optimiser,
            store,
            generator=generator,
            compiled=True,
            cloning=teacher,
        )
    finally:
        setattr(compiled, name, loss)
    report(holder["prof"], holder["wall"], "learn", PROFILE_MICRO, setting, arguments)


def report(prof, wall: float, name: str, count: int, setting: dict, arguments) -> None:
    path = os.path.join(DATA, f"trace_{name}_{arguments.stage}_{arguments.label or 'x'}.json")
    prof.export_chrome_trace(path)
    with open(path) as file:
        trace = json.load(file)["traceEvents"]
    kernels = [event for event in trace if event.get("cat") == "kernel"]
    copies = [event for event in trace if event.get("cat") in ("gpu_memcpy", "gpu_memset")]
    kernel_us = sum(event["dur"] for event in kernels)
    copy_us = sum(event["dur"] for event in copies)
    table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
    host = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30)
    record = {
        **setting,
        "part": name,
        "count": count,
        "wall_ms_per": round(1000 * wall / count, 2),
        "kernel_ms_per": round(kernel_us / 1000 / count, 2),
        "copy_ms_per": round(copy_us / 1000 / count, 2),
        "kernels_per": round(len(kernels) / count, 1),
        "trace": path,
    }
    print("PROFILE", json.dumps(record), flush=True)
    print(table, flush=True)
    print(host, flush=True)
    if arguments.out:
        with open(arguments.out, "a") as file:
            file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
