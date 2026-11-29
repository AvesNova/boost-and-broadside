"""Queue item 25: the incoming-hit head's labels, measured. The default scripted agent on both
teams under the training game (as calibrate-15/calibrate.py), CPU, every tick: for each ship
alive at the tick's start, the damage it took on the tick by kind (real bullets, collisions,
the boundary; each before the shield's clamp, lean.contract.StepOut), whether it died, and the
bullet hits it took (count of shooters).

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/heads-25/collect_damage.py TEAM_SIZE ENVS TICKS OUT.npz

Writes OUT.npz: per alive row the bullet damage, collision damage and boundary damage of the
rows with any bullet or collision damage (all of them), and the counts of every row. A
progress line with a clock-time ETA every PROGRESS_EVERY ticks; the arrays are written at the
end (a short CPU job, minutes).
"""

import sys
import time
from datetime import datetime, timedelta

import numpy as np
import torch

from lean import game, scripted
from lean.learn.config import LearnConfig
from lean.learn.rollout import draw_team_sizes, scripted_actions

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
    state = game.reset(
        game_config, envs, draw_team_sizes(learn, envs, generator), generator, device
    )
    slots = state.exists.shape[1]
    rows = 0
    parts: dict[str, list[np.ndarray]] = {}
    began = time.time()
    with torch.no_grad():
        for tick in range(ticks):
            move = scripted_actions(scripted_config, state, None, generator, team_size)
            next_state, step_out = game.tick(game_config, state, move.action, generator)
            alive = state.alive & state.exists
            bullet = step_out.bullet_damage.sum(1)  # [shooter, target] -> per target
            collision = step_out.collision_damage.sum(1)
            shooters = (step_out.bullet_damage > 0).sum(1)
            boundary = step_out.boundary_damage
            rows += int(alive.sum())
            struck = alive & ((bullet > 0) | (collision > 0))
            for name, values in (
                ("bullet", bullet),
                ("collision", collision),
                ("boundary", boundary),
                ("shooters", shooters.float()),
                ("died", step_out.died.float()),
                ("shield_before", state.shield),
            ):
                parts.setdefault(name, []).append(values[struck].numpy().astype(np.float32))
            parts.setdefault("boundary_all", []).append(
                (boundary[alive] > 0).float().sum().reshape(1).numpy()
            )
            done = step_out.done
            fresh = game.deal(
                game_config, envs, slots, draw_team_sizes(learn, envs, generator), generator, device
            )
            state = game.take_deal(next_state, done, fresh)
            if (tick + 1) % PROGRESS_EVERY == 0 or tick + 1 == ticks:
                elapsed = time.time() - began
                eta = datetime.now() + timedelta(seconds=elapsed / (tick + 1) * (ticks - tick - 1))
                print(
                    f"{team_size}v{team_size} tick {tick + 1}/{ticks}, {elapsed:.0f} s, "
                    f"ETA {eta:%H:%M:%S}",
                    flush=True,
                )
    arrays = {name: np.concatenate(values) for name, values in parts.items()}
    arrays["rows"] = np.array([rows])
    np.savez(out, **arrays)
    print(f"rows {rows}, struck {arrays['bullet'].shape[0]}", flush=True)


if __name__ == "__main__":
    main()
