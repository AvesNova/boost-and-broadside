---
covers: [pyproject.toml, .python-version, README.md, src/bnb/view/video.py]
reviewed: 2026-12-23 01:51
---

# Install

## Requirements

- **uv** manages the environment. The lock file, `uv.lock`, pins every dependency.
- **The versions** below are read from `pyproject.toml` when the site is built.
- **OpenGL** for the viewer: a display for its window, or EGL to render offscreen.
- **ffmpeg** at `/usr/bin/ffmpeg` to render a match to a video: `src/bnb/view/video.py` calls
  it by that path.

<!-- generated: versions -->

## Set up

From the repository root:

<!-- not-runnable: changes the environment -->
```bash
uv sync --all-extras
```

## Run commands through uv

Every command on these pages is run from the repository root, with `uv run --no-sync` in
front and `src/` on the Python path:

<!-- not-runnable: sets a variable in your shell -->
```bash
export PYTHONPATH=src
```

`--no-sync` uses the environment as it is, so running a command does not change it. To
check the installation:

<!-- runnable -->
```bash
uv run --no-sync python -c "import bnb, torch; print(torch.__version__)"
```

Next: [a first run](first-run.md).
