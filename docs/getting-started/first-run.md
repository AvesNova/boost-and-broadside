---
covers: [src/bnb/README.md, src/bnb/conftest.py, src/bnb/view/live.py, src/bnb/train.py]
reviewed: 2026-12-23 01:17
---

# A first run

Three things to run after the [install](install.md): the fast tests, a match in the
viewer, and a smoke training run. Each command is run from the repository root with
`PYTHONPATH=src` set.

## The fast tests

<!-- not-runnable: runs the test suite, which itself runs these examples -->
```bash
uv run --no-sync pytest -m "not slow" -q
```

The fast tests need no GPU and run in parallel. A test that trains, plays full games or
compiles is marked `slow` and left out here; `src/bnb/conftest.py` has the rules (how many
processes run the suite, what a fast test is, and which tests want a GPU). To run one file in one process:

<!-- runnable -->
```bash
uv run --no-sync pytest -n 0 -q src/bnb/game/tests/test_rules.py
```

## Watch a match

<!-- not-runnable: opens a window, needs a display -->
```bash
uv run --no-sync python -m bnb.view.live
```

This opens the live window on a match between two scripted teams. F1 lists the keys:

<!-- generated: play-keys -->

The command's flags are the fields of `bnb.view.play.app.Options`. Without a display,
the same session renders frames to PNG files:

<!-- runnable: needs EGL -->
```bash
frames="$(mktemp -d)"
uv run --no-sync python -m bnb.view.live --ships-per-team 4 --seed 0 --offscreen "$frames" --frames 5
ls "$frames"
```

## A smoke training run

<!-- runnable -->
```bash
uv run --no-sync python -m bnb.train --smoke --device cpu
```

This runs the behaviour-cloning stage and then the reinforcement-learning stage, a few
tiny updates each, without compiling. The settings are `bnb.train.smoke_config`. It
prints its progress update by update. Without `--out` it saves no checkpoint and logs
nothing to W&B.

`src/bnb/README.md` lists the other commands: full training runs, evaluation and the
web tool.
