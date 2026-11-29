"""Queue item 29: a collect tick's parts timed alone (CUDA-synchronised), with the league at its
cap (RL) or the BC stage's scripted-only league: act, the scripted call, the league networks'
moves (network_actions: one compiled call per network slot, then the merge), advance and the
store's write. Then network_actions alone, repeated on one tick's inputs: its wall time per
call and per slot call.

    WANDB_MODE=disabled PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/perf-29/league_tick.py \\
        [--stage rl] [--fill] [--ticks 48]
"""

import argparse
import dataclasses
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, "docs/rewrite/sections/perf-29")
import bench  # noqa: E402
import lean.train as train  # noqa: E402
from lean import game, model, scripted  # noqa: E402
from lean.learn import LearnConfig, Opponent, RolloutStore, collect  # noqa: E402
from lean.learn.compiled import graphs  # noqa: E402
from lean.learn.returns import value_support  # noqa: E402
from lean.learn.rollout import (  # noqa: E402
    draw_next_episodes,
    league_actions,
    scripted_moves,
    seats,
)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("bc", "rl"), default="rl")
    parser.add_argument("--fill", action="store_true")
    parser.add_argument("--ticks", type=int, default=48)
    parser.add_argument("--label", default="")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--chunks", type=int, default=None, help="LearnConfig.policy_step_chunks")
    arguments = parser.parse_args()
    device = torch.device("cuda")
    config = LearnConfig(diagnostics_every=0)
    if arguments.chunks is not None:
        config = dataclasses.replace(config, policy_step_chunks=arguments.chunks)
    envs = config.environments
    game_config = game.GameConfig(training_spawn=True)
    generator = torch.Generator(device=device).manual_seed(train.GENERATOR_SEED_OFFSET)
    torch.manual_seed(0)
    model_config = model.ModelConfig.for_arena(
        game_config.arena_radius, value_level_names=config.level_names
    )
    policy = model.Policy(model_config).to(device)
    stage = train.new_stage(arguments.stage, 1, config, game_config, policy, envs, generator)
    if arguments.fill:
        bench.fill_league(stage, policy, config)
    teacher = arguments.stage == "bc"
    opponent = Opponent(scripted.ScriptedConfig(), stage.league)
    store = RolloutStore(1, config.stream_rollout)
    # Warm: a 64-tick segment compiles every graph.
    began = time.perf_counter()
    rollout = collect(
        config,
        game_config,
        policy,
        opponent,
        stage.state,
        stage.carry,
        64,
        generator,
        compiled=True,
        store=store,
        teacher=teacher,
    )
    torch.cuda.synchronize()
    print(f"warm segment {time.perf_counter() - began:.1f} s", flush=True)
    state, carry = rollout.state, rollout.carry
    del rollout

    compiled = graphs("static")
    league = stage.league
    league.prepare(carry.member.shape[0], carry.slot)
    carry = dataclasses.replace(
        carry,
        next_episodes=draw_next_episodes(
            config, game_config, policy, opponent, envs, state.exists.shape[1], None, device
        ),
    )
    support = value_support(config, policy.config.value_bins, device)
    self_play = envs - carry.member.shape[0]
    seat_environment, _ = seats(carry.learner_team, self_play)
    parts = {name: [] for name in ("act", "scripted", "league", "advance", "write", "tick")}

    def timed(name, function, *args):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = function(*args)
        torch.cuda.synchronize()
        parts[name].append(time.perf_counter() - start)
        return result

    store.begin_segment(0, 64, carry.policy, bench_table(game_config, state, carry))
    for index in range(arguments.ticks):
        tick_began = time.perf_counter()
        decision = timed(
            "act", compiled.act, config, game_config, policy, opponent, state, carry, None, support
        )
        scripted_action, teacher_record = timed(
            "scripted",
            scripted_moves,
            config,
            opponent,
            state,
            carry,
            decision,
            teacher,
            None,
            compiled.scripted_actions,
        )
        league_move = timed(
            "league",
            league_actions,
            config,
            opponent,
            decision.views,
            carry,
            scripted_action,
            None,
            *NETWORKS(compiled),
        )
        new_state, new_carry, records = timed(
            "advance",
            compiled.advance,
            config,
            game_config,
            policy,
            opponent,
            state,
            carry,
            decision,
            league_move,
            None,
        )
        records.pop("hit_outcome")
        records.pop("game")
        records = {
            "observation": decision.observation,
            "action": decision.joint,
            "log_probability": decision.log_probability,
            "value": decision.value,
            "position_offset": decision.position_offset,
            "deal_row": carry.deal_row.index_select(0, seat_environment),
            **records,
        }
        if teacher:
            records["teacher"] = teacher_record
        timed("write", store.write_tick, 0, index % 64, records)
        state, carry = new_state, new_carry
        parts["tick"].append(time.perf_counter() - tick_began)
    row = {
        "label": arguments.label,
        "stage": arguments.stage,
        "fill": arguments.fill,
        "snapshots": league.snapshots,
        "slot_calls": 0 if league.table is None else len(league.table.slots),
        "width": league.width,
        "chunks": config.policy_step_chunks,
        **{
            f"{name}_ms": round(1000 * statistics.median(values[4:]), 2)
            for name, values in parts.items()
        },
        **bench.machine(),
    }
    # network_actions alone on one tick's inputs.
    if league.table is not None:
        decision = compiled.act(config, game_config, policy, opponent, state, carry, None, support)
        scripted_action, _ = scripted_moves(
            config, opponent, state, carry, decision, teacher, None, compiled.scripted_actions
        )
        times = []
        for _ in range(30):
            torch.cuda.synchronize()
            start = time.perf_counter()
            league_actions(
                config,
                opponent,
                decision.views,
                carry,
                scripted_action,
                None,
                *NETWORKS(compiled),
            )
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        median = statistics.median(times[5:])
        row["network_actions_alone_ms"] = round(1000 * median, 2)
        # Host time alone (no sync): how long Python takes to enqueue it.
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            league_actions(
                config,
                opponent,
                decision.views,
                carry,
                scripted_action,
                None,
                *NETWORKS(compiled),
            )
        enqueue = (time.perf_counter() - start) / 10
        torch.cuda.synchronize()
        row["network_actions_enqueue_ms"] = round(1000 * enqueue, 2)
        if arguments.profile:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(10):
                    league_actions(
                        config,
                        opponent,
                        decision.views,
                        carry,
                        scripted_action,
                        None,
                        *NETWORKS(compiled),
                    )
                torch.cuda.synchronize()
            print(
                prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30),
                flush=True,
            )
    print("ROW", json.dumps(row), flush=True)
    with open(f"{bench.DATA}/league_tick.jsonl", "a") as file:
        file.write(json.dumps(row) + "\n")


def NETWORKS(compiled):  # noqa: N802
    if hasattr(compiled, "league_networks"):
        return (compiled.league_networks,)
    return (compiled.slot_actions, compiled.merge_league)


def bench_table(game_config, state, carry):
    from lean.learn.rollout import deal_table

    return deal_table(game_config, state, carry)


if __name__ == "__main__":
    main()
