# Boost and Broadside

A game in which two teams of ships fight an elimination match, and the PyTorch stack that
trains agents to play it: a scripted opponent, a policy (attention plus a recurrent block per
token) trained by behaviour cloning and then PPO against a league, and a runner that rates
the results. The code is in [`src/bnb/`](src/bnb/README.md).

## Install

Python 3.14 and [uv](https://docs.astral.sh/uv/). The versions are pinned in `uv.lock`
(torch 2.15.0 from the cu132 index).

```bash
uv sync --all-extras
```

## Run

From the repository root:

```bash
export PYTHONPATH=src
uv run --no-sync pytest -m "not slow" -q        # the fast tests (CPU)
uv run --no-sync pytest -m "slow and not gpu" -q  # training runs, full games
uv run --no-sync pytest -m gpu -n 2 -q         # compiled networks, on a GPU
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync python -m bnb.view.live       # the live window on a match (needs OpenGL)
uv run --no-sync python -m bnb.view.video --ships-per-team 4 --seeds 0 --out DIR
                                                # a match as an MP4 (needs ffmpeg)
```

Training, evaluation, experiments and the web tool: the commands are in
[`src/bnb/README.md`](src/bnb/README.md). The viewer's flags are in
[`src/bnb/view/NOTES.md`](src/bnb/view/NOTES.md).

## White paper

[The white paper (PDF)](docs/portfolio/whitepaper.pdf) is a seven-page summary of the first
version's results (v1, November 2026): a policy trained only at 4 against 4, run unchanged at
1 to 64 ships a side. The code here is a later version; `docs/portfolio/README.md` says where
v1's is.

## Where things are written down

- Each package's notes: `src/bnb/*/NOTES.md`, listed in `src/bnb/README.md`.
- Scripts run by hand (benchmarks, rating rounds, one-off checks): `toolbox/README.md`.
- The docs site (MkDocs, built from `docs/`): preview with `uv run --no-sync mkdocs serve`, check with `uv run --no-sync mkdocs build --strict --site-dir /tmp/site`; its rules are in `docs/contributing/writing-docs.md`.
- Every run and what it scored: `docs/results/runs.md` and `docs/results/arms-results.md`.
- Where each part of the model, the learner and the game comes from: `docs/provenance.md`.
- Experiments planned for the paper: `docs/paper-plan.md`.
- The working notes and measurements of October to December 2026 (decisions, work log, queue,
  studies) are in git history: a comment that cites `records:PATH` means
  `git show e8b19fd:docs/rewrite/PATH`.
- The previous version of the game and its training (also a package named `bnb`, with its own
  tests, benchmarks and docs site) is not in the tree. It is in git history at commit d360a367;
  comments cite its files as `v2-final:PATH`, the tag on that commit.

MIT license.
