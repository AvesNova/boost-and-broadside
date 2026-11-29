"""Queue item 27: the pair probe's stability and cost on real trunk tokens, CPU.

Arm 3's final BC checkpoint (bc.pt, 100M steps) mapped onto this branch's inputs (the new ship
scalars' columns of the first ship projection zero; the field row's band-width column folded
into the bias, as it was a constant 4.0; the level column rescaled from half-octaves over 2 to
ln n; the zone-distance column kept, its input now symlog(d / 300 m) instead of clip(d / 1000
m): an approximation, fine for a probe study; the removed heads dropped, the new seen head at
its prior). The default scripted league: 4v4, ENVS environments x 512 ticks (one segment, as
a run's update), then the diagnostics pass's views (the first 64) forwarded eagerly and their
observed ordered pairs drawn as lean.learn.diagnostics.diagnose does.

For each probe_pairs in SIZES and SEEDS seeds (the probe's draws and initialisation): a cold
fit, then a warm fit on a fresh draw; the held-out errors, the fit's steps and seconds. Each
fit's result is appended to OUT.jsonl as it finishes, with a progress line and a clock ETA.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/heads-27/probe_study.py CHECKPOINT ENVS OUT.jsonl
"""

import dataclasses
import json
import sys
import time
from datetime import datetime, timedelta

import torch

from lean import game, model, scripted
from lean.game import card
from lean.learn import League, LearnConfig, Opponent, RolloutStore, collect, start
from lean.learn.probe import PairRows, Probe, draw_rows
from lean.learn.rollout import observed_rows
from lean.learn.weights import load_checkpoint
from lean.model.agent import precision

SIZES = (8192, 16384, 32768, 65536)
SEEDS = (0, 1, 2, 3)
OLD_SCALARS = 18
NEW_SCALARS = 3  # inserted after the old scalars (lean.game.core observe: the medium)


def adapted(checkpoint: dict, policy) -> dict:
    """The checkpoint's live weights in this branch's shapes (module docstring)."""
    old = dict(checkpoint["live"])
    new = policy.state_dict()
    out = {}
    for name, value in new.items():
        if name not in old:
            out[name] = value
            continue
        weight = old[name]
        if name == "encoder.ship.first.weight":
            zeros = torch.zeros(weight.shape[0], NEW_SCALARS, dtype=weight.dtype)
            weight = torch.cat([weight[:, :OLD_SCALARS], zeros, weight[:, OLD_SCALARS:]], 1)
        elif name == "encoder.field.first.weight":
            radius, band, level = weight[:, 0:1], weight[:, 1:2], weight[:, 2:3]
            weight = torch.cat([radius, level / (2.0 * card.LN_SQRT2), weight[:, 3:]], 1)
            out["encoder.field.first.bias"] = old["encoder.field.first.bias"] + 4.0 * band[:, 0]
        elif name == "encoder.field.first.bias":
            continue
        elif weight.shape != value.shape:
            out[name] = value  # a head whose size changed: its fresh initialisation
            continue
        out[name] = weight
    return out


def main() -> None:
    path, envs, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    config = dataclasses.replace(
        LearnConfig(), team_size_minimum=4, team_size_maximum=4, league_personas=()
    )
    game_config = game.GameConfig(training_spawn=True)
    policy = model.Policy(model.ModelConfig.for_arena(game_config.arena_radius))
    policy.load_state_dict(adapted(load_checkpoint(path, "cpu"), policy))
    policy.eval()
    opponent = Opponent(scripted.ScriptedConfig(), League(config))
    state, carry = start(config, game_config, policy, opponent, envs, generator)
    began = time.time()
    rollout = collect(
        config, game_config, policy, opponent, state, carry, config.segment_ticks, generator
    )
    print(f"collected {envs} environments x 512 ticks in {time.time() - began:.0f} s", flush=True)
    store = RolloutStore.of(rollout)
    store.ready()
    views = min(config.diagnostics_views, store.views)
    size = config.micro_batch_views
    index = torch.arange(views).reshape(-1, size)
    batches = []
    began = time.time()
    with torch.no_grad():
        for batch in store.batches(
            store.observation_names + ("deal_row", "reset", "geometry"), index
        ):
            observation, offset = store.observation(batch)
            with precision("cpu", False):
                outputs = policy.sequence(observation, batch["carry"], batch["reset"], offset)
            batches.append(
                (outputs.ships.detach(), observation, batch["geometry"], observed_rows(observation))
            )
    forward = time.time() - began
    print(f"forwarded {views} views in {forward:.0f} s ({len(batches)} micro-batches)", flush=True)
    total = len(SIZES) * len(SEEDS)
    done = 0
    began = time.time()
    with open(out_path, "a") as out:
        for pairs in SIZES:
            for seed in SEEDS:
                variant = dataclasses.replace(config, probe_pairs=pairs)
                probe = Probe(variant, seed=1000 + seed)
                for kind in ("cold", "warm"):
                    rows = PairRows()
                    draw_began = time.perf_counter()
                    for tokens, observation, geometry, observed in batches:
                        draw_rows(
                            rows,
                            tokens,
                            observation,
                            geometry,
                            observed,
                            probe.per_batch(len(batches)),
                            probe.draws,
                        )
                    draw_seconds = time.perf_counter() - draw_began
                    result = probe.fit(rows)
                    result.update(pairs=pairs, seed=seed, kind=kind, draw_seconds=draw_seconds)
                    out.write(json.dumps(result) + "\n")
                    out.flush()
                done += 1
                elapsed = time.time() - began
                eta = datetime.now() + timedelta(seconds=elapsed / done * (total - done))
                print(
                    f"pairs {pairs} seed {seed}: range {result['heads/pair/error/range_m']:.0f} m"
                    f" (baseline {result['heads/pair/baseline/range_m']:.0f}), steps "
                    f"{result['probe/pair/fit_steps']:.0f}, {result['probe/pair/fit_seconds']:.1f}"
                    f" s; {done}/{total}, ETA {eta:%H:%M:%S}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
