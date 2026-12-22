# The bnb package

Boost and Broadside in PyTorch: one map with a shrinking zone, elimination, a point-mass flight model, a scripted opponent, an attention + recurrent
policy trained by behaviour cloning and then PPO against a league, and a runner that rates the
results. Plain eager code that also compiles.

| Package | What it is | Notes |
|---|---|---|
| `contract.py` | The shared types (`State`, `StepOut`, `Obs`, `Constants`) and action helpers | `CONTRACT.md` |
| `game/` | The game step, the ship card, spawns, fog, the flight tuning analysis | `game/NOTES.md` |
| `scripted/` | The scripted opponent (yardstick, BC teacher, personas) and a weaker chaser | `scripted/NOTES.md` |
| `model/` | The policy: gated rotary attention, a Griffin recurrent block per token, categorical heads | `model/NOTES.md` |
| `learn/`, `train.py` | Rollout, the BC stage, PPO with a shrinking teacher term, the league, checkpoints | `learn/NOTES.md` |
| `eval/` | The evaluation runner, the game store, Elo, the crossover | `eval/NOTES.md` |
| `experiment/` | Paired-seed experiments: a committed spec of arms and seeds, the runner, the analysis | `experiment/NOTES.md` |
| `sandbox/`, `tool/` | The flight sandbox's world and the local web tool (tuning charts, fly the game) | `sandbox/NOTES.md`, `tool/NOTES.md` |

Where things are written down:

- Decisions (what the game and its training are for, and every deliberate change to the previous version): `docs/rewrite/core-decisions.md`.
- Planned work and status: `docs/rewrite/core-backlog.md`. What was done, when and how it was
  checked: `docs/rewrite/core-worklog.md`. Open items for the author: `docs/rewrite/author-review.md`
  and `docs/questions.md`.
- Measured speed, memory and compile time: `docs/rewrite/scoreboard.md`.

## Commands

Run from the repository root, each with `uv run --no-sync` in front and `PYTHONPATH=src`.

    pytest -m "not slow" -q                         # the fast tests: about a minute on 4 cores, CPU
    pytest -m slow -q                               # training runs, full games, compiled code, the web tool
    pytest -n 0 PATH::TEST                          # one process (a debugger); the rules: src/bnb/conftest.py
    ruff format . && ruff check .                   # format and lint at the project line length (100); run often
    python -m bnb.train --smoke --device cpu       # BC then RL, a few tiny eager updates
    python -m bnb.train --out DIR                  # BC (96 updates), then RL (1,000 updates)
    python -m bnb.train --stage bc --out DIR       # BC only: DIR/bc.pt
    python -m bnb.train --stage rl --start DIR/bc.pt --out DIR   # RL from the BC hand-off: DIR/rl.pt
    python -m bnb.train --resume DIR [--updates N] # continue from DIR's latest checkpoint
    TORCH_ELASTIC_SHUTDOWN_TIMEOUT=600 torchrun --standalone --nproc_per_node N -m bnb.train --out DIR
                                                    # data-parallel, N GPUs; the timeout lets a stop reach its checkpoint
    python -m bnb.train --settings FILE.json ...   # LearnConfig / GameConfig / ModelConfig changes (src/bnb/train.py)
    python -m bnb.train --team-size 16 --auto-size --out DIR   # 16v16 (64: 64v64), laid out by a memory probe
    bash src/bnb/tool/node_setup.sh                 # a fresh GPU node: clone, sync, cache, smoke test, service

    python -m bnb.eval play STORE yardstick net:DIR/rl.pt:ema --games 512   # agents: src/bnb/eval/NOTES.md
    python -m bnb.eval report STORE yardstick net:DIR/rl.pt
    python -m bnb.eval elo STORE --sizes 4 4
    python -m bnb.eval crossover STORE DIR/rl.pt --sizes 4 8 --games 64
    python -m bnb.experiment run experiments/NAME.toml --dry-run      # paired-seed experiments: src/bnb/experiment/NOTES.md

    uv sync --extra tools                           # once: fastapi, uvicorn, websockets
    python -m bnb.tool [--port 8000]               # web tool at http://127.0.0.1:8000/

    PYTHONPATH=src python toolbox/benchmarks/compile_check.py   # the compile tripwire

Training and evaluation use a GPU when there is one, and training compiles; `--device cpu` and `--no-compile`
run eagerly. The compile tripwire needs the GPU (a cold compile of about 2 minutes on the
laptop's 4070, budget 150 s): run it at the end of every step that touches `src/bnb/`; it fails on a
graph break, a new graph, a recompile, a function's traced operations growing by more than 10%,
or a cold compile over the budget. Set `OMP_NUM_THREADS` to a few threads for small CPU runs.
A checkpoint plays in the evaluation as `net:CHECKPOINT[:live|ema|uniform]`.

## Tests read the code's values

A test never copies a number the code defines: it reads it (`GameConfig`, `bnb.game.card` and
`card.CARD`, `bnb.game.tuning`'s tables such as `P51D_VALUES`, the game's constants through
`bnb.game.tests.values.game_value`, `bnb.scripted.parameters`, `LearnConfig`, `ModelConfig`,
`bnb.contract`) and derives its thresholds from it, so a design change breaks only the tests whose
rule it really breaks. Four kinds of number appear in tests: (a) a copy of a value the code
defines (a range, a radius, a speed, a bin count, a share, a size): always read it; (b) a scenario
input the test chooses (positions, seeds, environments, ticks): fine, unless it silently depends
on a game value (a distance meant to be inside the vision or gun range, a speed meant to be below
the top speed), which is then written as a share of that value; (c) an external reference the
code must reproduce (the P-51D's 375 mph and 3,600 ft/min, a unit conversion, v2's league
schedule): fixed, but named once (in the code, or as one test-module constant with its source);
(d) a measured result (the farthest a seed reached): kept only as a bound derived from the game's
values when it guards something real, never as the current number.
