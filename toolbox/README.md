# Toolbox

Scripts run by hand: benchmarks, analysis and one-off checks, grouped by topic. The package
does not import them.

The rule: a script here runs, or it is deleted (git history is the archive). A change that
breaks one fixes it or removes it, with its line below.

Run each from the repository root with `PYTHONPATH=src` (and `uv run --no-sync` in front where
uv manages the environment). "The data directory" is `data/` beside the checkout. Each
script's docstring has the details.

## benchmarks

| Script | What it does | Run | Needs |
|---|---|---|---|
| `benchmarks/body_frame_cost.py` | Body-frame attention against rotary attention: parameters, the time of the rollout step and of the learner's forward and backward (eager and compiled), and the output's change when the scene turns. | `python toolbox/benchmarks/body_frame_cost.py [device=cpu] [repeats=20] [warmup=3] [scenes=20]` | CPU or GPU. It compiles: 5 to 10 minutes on one CPU thread with `repeats=1 warmup=1 scenes=1`. |
| `benchmarks/collect_profile.py` | Where a collection tick's time goes, host or GPU: runs the real trainer and profiles some ticks of one collect. | `python toolbox/benchmarks/collect_profile.py [update=1] [skip=100] [ticks=10] [trace=PATH] -- --fork CKPT --out DIR --updates N --wandb off` | A GPU (it profiles CUDA activity) and a checkpoint to fork. |
| `benchmarks/compile_check.py` | The compile tripwire: a cold compile of every training graph in miniature, against `benchmarks/compile_baseline.json`. Fails on a graph break, a new graph, a recompile or grown traced operations. | `python toolbox/benchmarks/compile_check.py [--update-baseline]` | A GPU for the times: the baseline's are the laptop's, compared on that GPU only (a few minutes there). On a CPU it compares the graphs and the operations alone: about 5 minutes on 3 threads. |
| `benchmarks/rate_startup.py` | The time to a rating call's first segment, per team size, in one process. | `python toolbox/benchmarks/rate_startup.py NET [NET ...] [--sizes 4 1 16 64] [--envs E]` | An idle GPU and checkpoints (`path.pt:ema`). It compiles once per size. |
| `benchmarks/view_frame_times.py` | Frame times of the live window's session drawing a match offscreen: mean, percentiles and worst, the frame's stages, and each renderer pass's GPU and Python time. | `python toolbox/benchmarks/view_frame_times.py [--sizes 4 16 64] [--views team0 spectator] [--seconds 10]` | OpenGL through EGL and the `view` extra. A GPU for numbers that mean anything: on software OpenGL it runs, and they do not. By default 10 s of timed play per size and view, after the warm-up and before the per-pass frames. |

## model

| Script | What it does | Run | Needs |
|---|---|---|---|
| `model/rotary_aliasing.py` | Aliasing of a rotary position ladder in 2D: the confusion and the phase margin of each candidate code, by branch and bound. Imports nothing of the package. | `python toolbox/model/rotary_aliasing.py --out DIR [--only NAME] [--search] [--turns] [--profile]` | CPU, numpy (matplotlib for `--profile`). The default run: about 15 minutes on one core. It resumes from `DIR`'s records. |

## ratings

| Script | What it does | Run | Needs |
|---|---|---|---|
| `ratings/rating_round.py` | Picks a rating round's members per team size (the new networks, the anchors of `ratings/rating_anchors.txt`, the strongest or a spread of the latest table) and runs `rate.sh` once per size. Tested by `tests/test_rating_round.py`. | `python toolbox/ratings/rating_round.py --new PATH... --sizes "1 4 16 64" --dry-run` | The data directory: the rating tables and `rate.sh` under `data/ratings`, the runs under `data/runs`. Without `--dry-run` it rates: a GPU, hours. |

## rename

| Script | What it does | Run | Needs |
|---|---|---|---|
| `rename/lean_to_bnb.py` | Moves what was written before the package was renamed: `checkpoints` rewrites old checkpoint files in today's format (every tensor bit for bit the same), `ratings` gives the rating stores the ids the new files have. Goes when nothing old is left. Tested by `tests/test_lean_to_bnb.py`. | `python toolbox/rename/lean_to_bnb.py checkpoints PATH... --map MAP.tsv [--apply --backup DIR]`, then `ratings POOL_DIRECTORY --map MAP.tsv [--apply --backup DIR]` | CPU. Without `--apply` it only prints. The backup holds every old file, so the disk needs their size again. |

## training

| Script | What it does | Run | Needs |
|---|---|---|---|
| `training/league_simulation.py` | The league (`bnb.learn.pool`) on its own, without a game: how far the games dealt are from the PFSP targets, and how often a member is held back by its capacity. Writes nothing. | `python toolbox/training/league_simulation.py [--envs 8192] [--segments 1] [--updates 300] [--spare 4] [--seed 0]` | CPU. |
| `training/wandb_backfill.py` | Logs a `bnb.train` train.log to W&B after the fact, as the trainer would have. | `python toolbox/training/wandb_backfill.py RUN_DIR/train.log [--mode online\|offline] [--wandb-dir DIR] [--no-keep-id] [--no-checkpoint]` | A run directory with its `train.log` (the data directory's runs); a W&B login for `--mode online`. Seconds. |

## tests

`tests/` holds the tests of these scripts; `pytest` runs them with the package's
(`pyproject.toml`'s `testpaths`). `tests/docs/` holds the checks of the documentation site
(`docs/`, `mkdocs.yml`): what each checks is in `docs/contributing/writing-docs.md`.
