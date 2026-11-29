"""Queue item 27: the seen-by-enemy base rate and the new ship inputs' ranges, measured. The
default scripted agent on both teams under the training game (as heads-25/collect_damage.py),
CPU, every tick. For each ship alive at the tick's start:

- sighted: some living enemy sees it after the tick's step (lean.game.sighted_by_enemy on the
  step's state, the tracking circle from the state before, as the step's own perceive does:
  the seen head's label, lean.learn.rollout.advance);
- the medium at the ship (ln n, d ln n / dx, d ln n / dy: the state's stored log_index,
  gradient_x, gradient_y, which the physics sets from lean.game.medium);
- the signed distance inside the current zone's edge (radius - |position - centre|, metres).

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/heads-27/collect_seen.py TEAM_SIZE ENVS TICKS OUT.npz

Writes OUT.npz: the count of rows and of sighted rows per tick (durable: a partial file every
SAVE_EVERY ticks), and a 1-in-SUBSAMPLE subsample of the per-row values. A progress line with a
clock-time ETA every PROGRESS_EVERY ticks.
"""

import sys
import time
from datetime import datetime, timedelta

import numpy as np
import torch

from lean import game, scripted
from lean.game import core
from lean.learn.config import LearnConfig
from lean.learn.rollout import draw_team_sizes, scripted_actions

PROGRESS_EVERY = 250
SAVE_EVERY = 500
SUBSAMPLE = 4


def save(out: str, parts: dict, counts: list) -> None:
    arrays = {name: np.concatenate(values) for name, values in parts.items()}
    arrays["counts"] = np.array(counts, dtype=np.int64).reshape(-1, 3)
    np.savez(out, **arrays)


def main() -> None:
    team_size, envs, ticks = (int(argument) for argument in sys.argv[1:4])
    out = sys.argv[4]
    device = torch.device("cpu")
    torch.manual_seed(0)
    generator = torch.Generator(device=device).manual_seed(0)
    learn = LearnConfig(team_size_minimum=team_size, team_size_maximum=team_size)
    game_config = game.GameConfig(training_spawn=True)
    scripted_config = scripted.ScriptedConfig()
    state = game.reset(
        game_config, envs, draw_team_sizes(learn, envs, generator), generator, device
    )
    slots = state.exists.shape[1]
    parts: dict[str, list[np.ndarray]] = {}
    counts = []  # per tick: alive rows, sighted rows, alive rows inside a field's band or core
    began = time.time()
    with torch.no_grad():
        for tick in range(ticks):
            move = scripted_actions(scripted_config, state, None, generator, team_size)
            next_state, step_out = game.tick(game_config, state, move.action, generator)
            alive = state.alive & state.exists
            tracked = core.tracked_by_enemy(state) if game_config.fog_tracking else None
            sighted = core.sighted_by_enemy(next_state, tracked)
            centre_x, centre_y, radius = core.zone_at_tick(state.constants, state.tick)
            inside = radius - torch.sqrt((state.x - centre_x) ** 2 + (state.y - centre_y) ** 2)
            counts.append(
                (
                    int(alive.sum()),
                    int((sighted & alive).sum()),
                    int((alive & (state.log_index.abs() > 0)).sum()),
                )
            )
            keep = alive.clone()
            keep[:, :] &= (torch.arange(envs)[:, None] % SUBSAMPLE) == (tick % SUBSAMPLE)
            for name, values in (
                ("log_index", state.log_index),
                ("gradient_x", state.gradient_x),
                ("gradient_y", state.gradient_y),
                ("zone_inside", inside),
                ("sighted", sighted.float()),
                ("tick", state.tick[:, None].expand_as(state.x).float()),
            ):
                parts.setdefault(name, []).append(values[keep].numpy().astype(np.float32))
            done = step_out.done
            fresh = game.deal(
                game_config, envs, slots, draw_team_sizes(learn, envs, generator), generator, device
            )
            state = game.take_deal(next_state, done, fresh)
            if (tick + 1) % SAVE_EVERY == 0:
                save(out, parts, counts)
            if (tick + 1) % PROGRESS_EVERY == 0 or tick + 1 == ticks:
                elapsed = time.time() - began
                eta = datetime.now() + timedelta(seconds=elapsed / (tick + 1) * (ticks - tick - 1))
                rows, seen = np.array(counts)[:, :2].sum(0)
                print(
                    f"{team_size}v{team_size} tick {tick + 1}/{ticks}, {elapsed:.0f} s, "
                    f"sighted {seen / max(rows, 1):.4f} of {rows} rows, ETA {eta:%H:%M:%S}",
                    flush=True,
                )
    save(out, parts, counts)


if __name__ == "__main__":
    main()
