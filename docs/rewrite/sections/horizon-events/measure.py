"""The horizon event heads' numbers, measured (branch feat/horizon-event-heads). The default
scripted agent on both teams under the training game (as horizons-46/measure.py), CPU. For
every horizon h of HORIZONS:

- the spread of the angle-of-attack and shield changes from a tick to h ticks later, of ships
  alive on both in one episode (horizons-46's rows: the motion columns' rule);
- over the rows a team observes at a tick (its living ships and the living enemies it sees,
  lean.learn.rollout.observed_rows; both teams' views), with the window of ticks t to
  t + h - 1 inside one episode (its last tick may be the episode's last):
  the fate of the ship after the window (FATE: for an own row in an enemy's sight, out of
  every enemy's sight or dead; for an enemy row visible to the viewing team, hidden from it
  or dead), what hit it in the window (none, real bullets only, any collision) and, for the
  rows hit, the window's total bullet and collision damage (shield points before the clamp).

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/horizon-events/measure.py TEAM_SIZE ENVS TICKS OUT.json [OUT.npz]

Writes OUT.json (per horizon: the columns' row count, 0.1st / 50th / 99.9th percentiles, the
median |change|, the share of exact zeros and the extremes; the fate and incoming counts; the
damage's percentiles) and, when named, OUT.npz: a subsample of the raw values (at most KEPT
per horizon and quantity) for make_priors.py.
"""

import json
import sys
import time

import numpy as np
import torch

from lean import game, scripted
from lean.game import core
from lean.learn.config import LearnConfig
from lean.learn.rollout import draw_team_sizes, scripted_actions

HORIZONS = (1, 2, 4, 8, 16, 32, 64)
SUBSAMPLE = 2
KEPT = 200_000
PROGRESS_EVERY = 250
FATE = ("in_sight", "out_of_sight", "dead")
KINDS = ("own", "enemy")
INCOMING = ("none", "bullet", "collision")
DAMAGE_PERCENTILES = (1.0, 10.0, 50.0, 90.0, 99.0, 99.9)


def wrapped(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def main() -> None:
    team_size, envs, ticks = (int(argument) for argument in sys.argv[1:4])
    out = sys.argv[4]
    raw_out = sys.argv[5] if len(sys.argv) > 5 else None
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
    longest = max(HORIZONS)
    # The last `longest` ticks' records, newest last: each ship's angle and shield and whether
    # it is alive at the tick's start, the rows each team observes, the running sums before
    # the tick's step.
    angles, shields, alives, observed, sums = [], [], [], [], []
    # Running sums per ship (float64, exact differences): steps with a real bullet's damage,
    # steps with a collision's, and the damage of both.
    running = torch.zeros(3, envs, slots, dtype=torch.float64)
    columns = {horizon: {"angle": [], "shield": []} for horizon in HORIZONS}
    damages = {horizon: [] for horizon in HORIZONS}
    fate = torch.zeros(len(HORIZONS), len(KINDS), len(FATE), dtype=torch.long)
    incoming = torch.zeros(len(HORIZONS), len(INCOMING), dtype=torch.long)
    teams = torch.arange(2)[:, None, None]
    began = time.time()
    with torch.no_grad():
        for tick in range(ticks):
            alive = state.alive & state.exists
            own = state.team[None] == teams  # (2, E, N): the rows of each team's view
            visible = torch.stack(
                [core.visible_rows(game_config, state, team) for team in range(2)]
            )
            angles.append(state.angle.clone())
            shields.append(state.shield.clone())
            alives.append(alive)
            observed.append(alive[None] & visible)
            sums.append(running.clone())
            angles, shields, alives = angles[-longest:], shields[-longest:], alives[-longest:]
            observed, sums = observed[-longest:], sums[-longest:]
            move = scripted_actions(scripted_config, state, None, generator, team_size)
            next_state, step_out = game.tick(game_config, state, move.action, generator)
            bullet, collision = step_out.bullet_damage.sum(1), step_out.collision_damage.sum(1)
            running = running + torch.stack(
                [(bullet > 0).double(), (collision > 0).double(), (bullet + collision).double()]
            )
            tracked = core.tracked_by_enemy(state) if game_config.fog_tracking else None
            sighted = core.sighted_by_enemy(next_state, tracked)
            visible_after = torch.stack(
                [core.visible_rows(game_config, next_state, team) for team in range(2)]
            )
            living = next_state.alive
            in_sight = torch.where(own, sighted[None], visible_after)
            label = torch.where(living[None], torch.where(in_sight, 0, 1), 2)  # (2, E, N)
            sampled = (torch.arange(envs)[:, None] % SUBSAMPLE) == (tick % SUBSAMPLE)
            for position, horizon in enumerate(HORIZONS):
                if horizon > len(alives):
                    continue
                # The window's ticks in one episode: the state's tick counts from its deal.
                inside = (state.tick >= horizon - 1)[:, None]
                both = alives[-horizon] & living & inside & ~step_out.done[:, None] & sampled
                columns[horizon]["angle"].append(
                    wrapped(next_state.angle - angles[-horizon])[both].numpy().astype(np.float32)
                )
                columns[horizon]["shield"].append(
                    (next_state.shield - shields[-horizon])[both].numpy().astype(np.float32)
                )
                rows = observed[-horizon] & inside[None]  # (2, E, N)
                for kind, mask in enumerate((own, ~own)):
                    fate[position, kind] += torch.bincount(label[rows & mask], minlength=len(FATE))
                window = running - sums[-horizon]
                kind = torch.where(window[1] > 0, 2, torch.where(window[0] > 0, 1, 0))
                incoming[position] += torch.bincount(
                    kind[None].expand_as(rows)[rows], minlength=len(INCOMING)
                )
                struck = rows & (kind > 0)[None]
                damages[horizon].append(
                    window[2][None].expand_as(rows)[struck].numpy().astype(np.float32)
                )
            done = step_out.done
            fresh = game.deal(
                game_config, envs, slots, draw_team_sizes(learn, envs, generator), generator, device
            )
            state = game.take_deal(next_state, done, fresh)
            if (tick + 1) % PROGRESS_EVERY == 0:
                print(f"tick {tick + 1}/{ticks}, {time.time() - began:.0f} s", flush=True)
    result, raw = {}, {}
    pick = np.random.default_rng(0)
    for position, horizon in enumerate(HORIZONS):
        entry = {}
        for name, parts in columns[horizon].items():
            data = np.concatenate(parts)
            low, middle, high = np.percentile(data, [0.1, 50.0, 99.9])
            entry[name] = dict(
                rows=int(data.size),
                low=float(low),
                median=float(middle),
                high=float(high),
                median_absolute=float(np.median(np.abs(data))),
                zero_share=float(np.mean(data == 0.0)),
                minimum=float(data.min()),
                maximum=float(data.max()),
            )
            raw[f"{name}_{horizon}"] = pick.choice(data, min(KEPT, data.size), replace=False)
            print(
                f"{team_size}v{team_size} h {horizon:3d} {name:8s} rows {data.size:9d} "
                f"0.1% {low:10.4g} 99.9% {high:10.4g} median|x| {np.median(np.abs(data)):10.4g} "
                f"zeros {np.mean(data == 0.0):6.3f} min {data.min():10.4g} max {data.max():10.4g}",
                flush=True,
            )
        for kind, name in enumerate(KINDS):
            counts = fate[position, kind]
            entry[f"fate_{name}"] = dict(zip(FATE, counts.tolist(), strict=True))
            shares = (counts.double() / counts.sum().clamp(min=1)).tolist()
            print(
                f"{team_size}v{team_size} h {horizon:3d} fate {name:5s} rows {int(counts.sum()):9d} "
                + " ".join(f"{label} {share:.5f}" for label, share in zip(FATE, shares)),
                flush=True,
            )
        counts = incoming[position]
        entry["incoming"] = dict(zip(INCOMING, counts.tolist(), strict=True))
        shares = (counts.double() / counts.sum().clamp(min=1)).tolist()
        data = np.concatenate(damages[horizon])
        percentiles = np.percentile(data, DAMAGE_PERCENTILES)
        entry["damage"] = dict(
            rows=int(data.size),
            percentiles=dict(zip(map(str, DAMAGE_PERCENTILES), map(float, percentiles))),
            maximum=float(data.max()),
        )
        raw[f"damage_{horizon}"] = pick.choice(data, min(KEPT, data.size), replace=False)
        print(
            f"{team_size}v{team_size} h {horizon:3d} incoming "
            + " ".join(f"{label} {share:.5f}" for label, share in zip(INCOMING, shares))
            + f" | damage rows {data.size} "
            + " ".join(f"{p:g}% {v:.4g}" for p, v in zip(DAMAGE_PERCENTILES, percentiles))
            + f" max {data.max():.4g}",
            flush=True,
        )
        result[horizon] = entry
    with open(out, "w") as file:
        json.dump(
            dict(team_size=team_size, envs=envs, ticks=ticks, horizons=result), file, indent=1
        )
    if raw_out is not None:
        np.savez_compressed(raw_out, **raw)


if __name__ == "__main__":
    main()
