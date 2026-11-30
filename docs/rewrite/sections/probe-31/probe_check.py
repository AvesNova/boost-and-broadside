"""Is the pair probe's weak reading in arm 4 the trunk or the probe? (2026-11-30)

Refits lean.learn.probe.Probe on trunk tokens of real 4v4 games (the default scripted league,
ENVS environments x 512 ticks, collected by the checkpoint's own live policy) under variants:
  run     the run's settings (LearnConfig probe_*, the first diagnostics_views views)
  long    the same rows, fit to convergence (patience 40, tolerance 0, up to 6,000 steps)
  data    4x the views and 4x the pairs, long fit
for each checkpoint given, plus a fresh untrained policy (a floor: what the encoder's position
codes give through a random trunk). Rows to OUT.jsonl as each fit ends.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/probe-31/probe_check.py \
        ENVS OUT.jsonl CHECKPOINT [CHECKPOINT ...]
"""

import dataclasses
import json
import sys
import time

import torch

from lean import game, model, scripted
from lean.learn import League, LearnConfig, Opponent, RolloutStore, collect, start
from lean.learn.probe import PairRows, Probe, draw_rows
from lean.learn.rollout import observed_rows
from lean.learn.weights import load_checkpoint
from lean.model.agent import precision


def tokens_of(policy, config, game_config, envs, views, device, generator):
    opponent = Opponent(scripted.ScriptedConfig(), League(config, device))
    state, carry = start(config, game_config, policy, opponent, envs, generator)
    rollout = collect(
        config, game_config, policy, opponent, state, carry, config.segment_ticks, generator
    )
    store = RolloutStore.of(rollout)
    store.ready()
    views = min(views, store.views)
    index = torch.arange(views).reshape(-1, config.micro_batch_views)
    batches = []
    with torch.no_grad():
        for batch in store.batches(
            store.observation_names + ("deal_row", "reset", "geometry"), index
        ):
            observation, offset = store.observation(batch)
            with precision(device.type, True):
                outputs = policy.sequence(observation, batch["carry"], batch["reset"], offset)
            batches.append(
                (outputs.ships.detach().float(), observation, batch["geometry"],
                 observed_rows(observation))
            )
    return batches


def fit(config, batches, seed):
    probe = Probe(config, seed=seed)
    rows = PairRows()
    for tokens, observation, geometry, observed in batches:
        draw_rows(rows, tokens, observation, geometry, observed, probe.per_batch(len(batches)),
                  probe.draws)
    return probe.fit(rows)


def main() -> None:
    envs, out_path, paths = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    device = torch.device("cuda")
    base = dataclasses.replace(
        LearnConfig(), team_size_minimum=4, team_size_maximum=4, league_personas=()
    )
    game_config = game.GameConfig(training_spawn=True)
    long = dict(probe_patience=40, probe_tolerance=0.0, probe_max_steps=6000)
    variants = {
        "run": (base, base.diagnostics_views),
        "long": (dataclasses.replace(base, **long), base.diagnostics_views),
        "data": (dataclasses.replace(base, probe_pairs=4 * base.probe_pairs, **long),
                 4 * base.diagnostics_views),
    }
    sources = [(p, load_checkpoint(p, device)) for p in paths] + [("untrained", None)]
    with open(out_path, "a") as out:
        for name, checkpoint in sources:
            torch.manual_seed(0)
            generator = torch.Generator(device=device).manual_seed(0)
            if checkpoint is None:
                policy = model.Policy(model.ModelConfig.for_arena(game_config.arena_radius))
            else:
                policy = model.Policy(checkpoint["model_config"])
                policy.load_state_dict(checkpoint["live"])
            policy = policy.to(device).eval()
            began = time.time()
            batches = tokens_of(policy, base, game_config, envs, 4 * base.diagnostics_views,
                                device, generator)
            print(f"{name}: tokens in {time.time() - began:.0f} s", flush=True)
            for variant, (config, views) in variants.items():
                chosen = batches[: max(1, views // base.micro_batch_views)]
                result = fit(config, chosen, seed=1000)
                result.update(source=name, variant=variant, views=views)
                out.write(json.dumps(result) + "\n")
                out.flush()
                print(f"  {variant}: nats {result['probe/pair/held_out_nats']:.3f}, range "
                      f"{result['heads/pair/error/range_m']:.0f} m (baseline "
                      f"{result['heads/pair/baseline/range_m']:.0f}), gun "
                      f"{result['heads/pair/error/gun_error_mrad']:.0f} mrad (baseline "
                      f"{result['heads/pair/baseline/gun_error_mrad']:.0f}), steps "
                      f"{result['probe/pair/fit_steps']:.0f}", flush=True)


if __name__ == "__main__":
    main()
