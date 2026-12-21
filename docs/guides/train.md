---
covers: [lean/train.py]
reviewed: 2026-12-21
---

# Train an agent

The trainer, `python -m lean.train`, runs two stages: behaviour cloning of the scripted
teacher (BC), then reinforcement learning against the league (RL). This page runs it at
smoke size on the CPU, then gives the same commands at full size. Run each from the
repository root as [Install](../getting-started/install.md) describes.

## The smoke run

`--smoke` replaces the learner's settings with `lean.train.smoke_config` and runs without
compiling. With `--out` it writes a run directory:

<!-- runnable -->
```bash
run="$(mktemp -d)"
uv run --no-sync python -m lean.train --smoke --device cpu --wandb off --out "$run"
ls "$run" "$run/checkpoints" "$run/snapshots"
```

The settings a smoke run changes:

<!-- generated: smoke-settings -->

## What to check afterwards

- The last line of each stage starts with `bc: saved`{.plain} or `rl: saved`{.plain} and
  names the stage's file and its step counts.
- The run directory holds `bc.pt`{.plain} and `rl.pt`{.plain} (each stage's live weights
  and both averages), `checkpoints/`{.plain} with one file per checkpoint named by stage
  and environment steps, `snapshots/`{.plain} with the league's snapshot weights, and
  `machine.json`{.plain} with one entry per stage start.
- Each update prints one line that starts with the stage, `update`, the update's index and
  the cumulative `steps` and `agent_steps`. Lines for `detail`, the gradients and the
  diagnostics follow it on the updates that compute them.

W&B logging is on by default when `--out` is given (`--wandb`); the examples here turn it
off.

## A full run

<!-- not-runnable: needs a GPU and hours; each command was run here at smoke size -->
```bash
uv run --no-sync python -m lean.train --out DIR                               # BC, then RL
uv run --no-sync python -m lean.train --stage bc --out DIR                    # BC only
uv run --no-sync python -m lean.train --stage rl --start DIR/bc.pt --out DIR  # RL from a BC checkpoint
```

Without `--smoke` the settings are the defaults of `LearnConfig`, `ModelConfig` and
`GameConfig`, and the trainer compiles unless `--no-compile` is given. `--start` takes a BC
or an RL checkpoint, with an optional `:ema`{.plain}, `:live`{.plain} or
`:uniform`{.plain} suffix that names the weights.

## Change settings

`--settings` takes a JSON file with up to three sections, `learn`, `game` and `model`,
whose fields replace the defaults of the three config classes
(`lean.train.read_settings`). It applies to a fresh run:

<!-- runnable -->
```bash
run="$(mktemp -d)"
echo '{"learn": {"entropy_coefficient": 0.01}}' > "$run/settings.json"
uv run --no-sync python -m lean.train --smoke --stage bc --settings "$run/settings.json" \
    --device cpu --wandb off --out "$run/bc"
ls "$run/bc"
```

The fields are in the reference: [LearnConfig][lean.learn.config.LearnConfig],
[ModelConfig][lean.model.policy.ModelConfig] and
[GameConfig][lean.game.core.GameConfig].

## Resume and fork

`--resume` continues a run from a checkpoint file, or from a run directory's latest
checkpoint, with the run's own settings; `--updates` sets RL's total. `--fork` continues a
checkpoint in a new run directory and needs `--out` and `--updates`. With `--settings`, a
fork may change the learn fields listed in `lean.train.FORK_FIELDS`.

<!-- runnable -->
```bash
run="$(mktemp -d)"
uv run --no-sync python -m lean.train --smoke --device cpu --wandb off --out "$run/first"
uv run --no-sync python -m lean.train --resume "$run/first" --updates 3 --device cpu --wandb off
uv run --no-sync python -m lean.train --fork "$run/first/checkpoints/rl_000000000128.pt" \
    --out "$run/fork" --updates 4 --device cpu --wandb off
ls "$run/fork" "$run/fork/checkpoints"
```

Check that the resumed run's first line starts with `resume:` and the fork's with `fork:`;
each names the checkpoint, its stage and its update. The fork's directory holds its own
`checkpoints/`{.plain} and a copy of the source run's snapshots.

## Every flag

<!-- generated: train-flags -->

Next: [rate the agents](rate-agents.md) the run saved, or [watch one play](viewer.md).
