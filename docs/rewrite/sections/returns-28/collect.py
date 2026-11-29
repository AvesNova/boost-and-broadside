"""Queue item 28: per-tick rewards of the default scripted agent against itself, for the
returns, supports and advantage shares under one discount (analyse.py reads them).

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/returns-28/collect.py TEAM_SIZE ENVS TICKS OUT.pt

As calibrate-15/calibrate.py: ScriptedConfig() on both teams (persona spread 0,
lean.learn.rollout.scripted_actions), the training game (GameConfig(training_spawn=True):
drawn fields, fog, the zone), TEAM_SIZE v TEAM_SIZE, finished environments re-dealt. The
rewards are the learner's (lean.learn.rewards.reward_step with LearnConfig()'s
reward_weights and damage_unit), on the levels that train (damage, kill_death, outcome).

Saved per tick (OUT.pt): reward (T, E, N, L) float32, alive (T, E, N) bool (alive at the
tick's start: the rows that train), exists (T, E, N) bool, team (T, E, N) int8, shield
(T, E, N) float16 (points), done (T, E) bool, plus the config's weights. Every
PROGRESS_EVERY ticks a progress line with a clock-time ETA; the run is bounded by TICKS.
"""

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import torch

from lean import game, scripted
from lean.learn.config import LearnConfig
from lean.learn.rewards import blank_ledger, clear_ledger, reward_step, tick_events
from lean.learn.rollout import draw_team_sizes, scripted_actions

PROGRESS_EVERY = 250


def main() -> None:
    team_size, envs, ticks = (int(argument) for argument in sys.argv[1:4])
    out = Path(sys.argv[4])
    device = torch.device("cpu")
    torch.manual_seed(0)
    generator = torch.Generator(device=device).manual_seed(team_size)
    learn = LearnConfig(team_size_minimum=team_size, team_size_maximum=team_size)
    game_config = game.GameConfig(training_spawn=True)
    scripted_config = scripted.ScriptedConfig()
    state = game.reset(
        game_config, envs, draw_team_sizes(learn, envs, generator), generator, device
    )
    slots = state.exists.shape[1]
    levels = learn.level_names
    record = {
        "reward": torch.zeros(ticks, envs, slots, len(levels)),
        "alive": torch.zeros(ticks, envs, slots, dtype=torch.bool),
        "exists": torch.zeros(ticks, envs, slots, dtype=torch.bool),
        "team": torch.zeros(ticks, envs, slots, dtype=torch.int8),
        "shield": torch.zeros(ticks, envs, slots, dtype=torch.float16),
        "done": torch.zeros(ticks, envs, dtype=torch.bool),
    }
    ledger = blank_ledger(envs, slots, device)
    began = time.time()
    with torch.no_grad():
        for tick in range(ticks):
            move = scripted_actions(scripted_config, state, None, generator, team_size)
            next_state, step_out = game.tick(game_config, state, move.action, generator)
            reward, ledger = reward_step(learn, ledger, tick_events(step_out, state), state.team)
            record["reward"][tick] = reward
            record["alive"][tick] = state.alive
            record["exists"][tick] = state.exists
            record["team"][tick] = state.team.to(torch.int8)
            record["shield"][tick] = state.shield.to(torch.float16)
            record["done"][tick] = step_out.done
            ledger = clear_ledger(ledger, step_out.done)
            fresh = game.deal(
                game_config, envs, slots, draw_team_sizes(learn, envs, generator), generator, device
            )
            state = game.take_deal(next_state, step_out.done, fresh)
            if (tick + 1) % PROGRESS_EVERY == 0 or tick + 1 == ticks:
                elapsed = time.time() - began
                eta = datetime.now() + timedelta(seconds=elapsed / (tick + 1) * (ticks - tick - 1))
                print(
                    f"{team_size}v{team_size} tick {tick + 1} of {ticks}, {elapsed:.0f} s, "
                    f"ETA {eta:%H:%M:%S}, episodes ended {int(record['done'][: tick + 1].sum())}",
                    flush=True,
                )
    record["levels"] = levels
    record["reward_weights"] = learn.per_level(learn.reward_weights)
    record["damage_unit"] = learn.damage_unit
    record["seconds"] = time.time() - began
    torch.save(record, out)
    print(f"wrote {out} at {datetime.now():%H:%M:%S}", flush=True)


if __name__ == "__main__":
    main()
