"""llm-options-46: the next-state columns' spread at horizons beyond one tick, measured. The
default scripted agent on both teams under the training game (as heads-27/collect_seen.py),
CPU. For each ship alive at a tick's start and still alive h ticks later in the same episode,
the next-state columns of lean.model.policy.next_state_change between the two ticks (the
change against dead reckoning over h ticks).

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/horizons-46/measure.py TEAM_SIZE ENVS TICKS OUT.json

Writes OUT.json: per horizon and column the row count, the 0.1st / 50th / 99.9th percentiles,
the median |change| and the extremes, from a 1-in-SUBSAMPLE subsample of the environments.
"""

import json
import sys
import time

import numpy as np
import torch

from lean import game, scripted
from lean.learn.config import LearnConfig
from lean.learn.rollout import draw_team_sizes, scripted_actions
from lean.model import ModelConfig
from lean.model.policy import motion_after, motion_before, next_state_change

HORIZONS = (1, 2, 4, 8, 16, 32, 64)
SUBSAMPLE = 2
PROGRESS_EVERY = 250


def main() -> None:
    team_size, envs, ticks = (int(argument) for argument in sys.argv[1:4])
    out = sys.argv[4]
    device = torch.device("cpu")
    torch.manual_seed(0)
    generator = torch.Generator(device=device).manual_seed(0)
    learn = LearnConfig(team_size_minimum=team_size, team_size_maximum=team_size)
    game_config = game.GameConfig(training_spawn=True)
    scripted_config = scripted.ScriptedConfig()
    model_config = ModelConfig()
    state = game.reset(
        game_config, envs, draw_team_sizes(learn, envs, generator), generator, device
    )
    slots = state.exists.shape[1]
    befores, alives = [], []  # the last max(HORIZONS) ticks' records, newest last
    quiet = torch.zeros(envs, dtype=torch.long)  # ticks since the environment's last deal
    values = {horizon: [] for horizon in HORIZONS}
    began = time.time()
    with torch.no_grad():
        for tick in range(ticks):
            befores.append(motion_before(state))
            alives.append(state.alive & state.exists)
            befores, alives = befores[-max(HORIZONS) :], alives[-max(HORIZONS) :]
            move = scripted_actions(scripted_config, state, None, generator, team_size)
            next_state, step_out = game.tick(game_config, state, move.action, generator)
            after = motion_after(next_state)
            quiet = quiet + 1
            for horizon in HORIZONS:
                if horizon > len(befores):
                    continue
                keep = (
                    alives[-horizon]
                    & next_state.alive
                    & (quiet >= horizon)[:, None]
                    & ~step_out.done[:, None]
                    & (torch.arange(envs)[:, None] % SUBSAMPLE == tick % SUBSAMPLE)
                )
                change = next_state_change(
                    model_config, befores[-horizon], after, horizon * game_config.tick_length
                )
                values[horizon].append(change[keep].numpy().astype(np.float32))
            done = step_out.done
            quiet = torch.where(done, 0, quiet)
            fresh = game.deal(
                game_config, envs, slots, draw_team_sizes(learn, envs, generator), generator, device
            )
            state = game.take_deal(next_state, done, fresh)
            if (tick + 1) % PROGRESS_EVERY == 0:
                print(f"tick {tick + 1}/{ticks}, {time.time() - began:.0f} s", flush=True)
    result = {}
    for horizon, parts in values.items():
        rows = np.concatenate(parts)
        result[horizon] = {}
        for index, column in enumerate(model_config.next_state_columns):
            data = rows[:, index]
            low, middle, high = np.percentile(data, [0.1, 50.0, 99.9])
            result[horizon][column.name] = dict(
                rows=int(data.size),
                low=float(low),
                median=float(middle),
                high=float(high),
                median_absolute=float(np.median(np.abs(data))),
                minimum=float(data.min()),
                maximum=float(data.max()),
            )
            print(
                f"{team_size}v{team_size} h {horizon:3d} {column.name:8s} rows {data.size:9d} "
                f"0.1% {low:10.4g} 99.9% {high:10.4g} median|x| {np.median(np.abs(data)):10.4g} "
                f"min {data.min():10.4g} max {data.max():10.4g}",
                flush=True,
            )
    with open(out, "w") as file:
        json.dump(dict(team_size=team_size, envs=envs, ticks=ticks, horizons=result), file, indent=1)


if __name__ == "__main__":
    main()
