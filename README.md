# Boost and Broadside

A game in which two teams of ships fight an elimination match, and the PyTorch stack that
trains agents to play it: a scripted opponent, a policy (attention plus a recurrent block per
token) trained by behaviour cloning and then PPO against a league, and a runner that rates
the results. The code is in [`lean/`](lean/README.md).

## Install

Python 3.14 and [uv](https://docs.astral.sh/uv/). The versions are pinned in `uv.lock`
(torch 2.15.0 from the cu132 index).

```bash
uv sync --all-extras
```

## Run

From the repository root:

```bash
export PYTHONPATH=.
uv run --no-sync pytest -m "not slow" -q        # the fast tests (CPU)
uv run --no-sync pytest -m slow -q              # training runs, full games, compiled code
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync python -m lean.view.live       # the live window on a match (needs OpenGL)
uv run --no-sync python -m lean.view.video --ships-per-team 4 --seeds 0 --out DIR
                                                # a match as an MP4 (needs ffmpeg)
```

Training, evaluation, experiments and the web tool: the commands are in
[`lean/README.md`](lean/README.md). The viewer's flags are in
[`lean/view/NOTES.md`](lean/view/NOTES.md).

## Where things are written down

- Each package's notes: `lean/*/NOTES.md`, listed in `lean/README.md`.
- Scripts run by hand (benchmarks, rating rounds, one-off checks): `toolbox/README.md`.
- The docs site (MkDocs, built from `docs/`): preview with `uv run --no-sync mkdocs serve`, check with `uv run --no-sync mkdocs build --strict --site-dir /tmp/site`; its rules are in `docs/contributing/writing-docs.md`.
- Goals and standards: `docs/rewrite/core-brief.md`. Decisions: `docs/rewrite/core-decisions.md`.
- The previous codebase (the `bnb` package under `src/`, its tests, benchmarks and docs
  site) is not in the tree. It is in git history at commit d360a367.

MIT license.
