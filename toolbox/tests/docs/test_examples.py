"""Every example marked `<!-- runnable -->` runs, on the CPU, from the repository root.

Python blocks run in a fresh interpreter; command blocks in bash. Both get this test run's
own environment: its interpreter first on the PATH, as uv's project environment (so
`uv run --no-sync ...` in a block runs in it too), and src/ and the repository root on PYTHONPATH.
CUDA is hidden, so a runnable example cannot use the GPU by accident. An example that
needs something a machine may lack says so (`<!-- runnable: needs EGL -->`) and skips
there. Examples that need a GPU, a display or minutes are marked
`<!-- not-runnable: reason -->` instead.
"""

import ctypes.util
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from . import pages

pytest.importorskip("mkdocs", reason="the docs checks need the docs dependency group: uv sync")

TIMEOUT_S = 300
RUNNABLE = [fence for fence in pages.fences() if fence.runnable]
# What `<!-- runnable: needs NAME -->` can name, and whether this machine has it.
NEEDS = {
    "EGL": lambda: ctypes.util.find_library("EGL") is not None,  # offscreen OpenGL
}


def _environment() -> dict[str, str]:
    path = os.pathsep.join([str(pathlib.Path(sys.executable).parent), os.environ.get("PATH", "")])
    python_path = os.pathsep.join(
        filter(None, [str(pages.HOOK.SOURCE), str(pages.ROOT), os.environ.get("PYTHONPATH")])
    )
    return dict(
        os.environ,
        PATH=path,
        PYTHONPATH=python_path,
        UV_PROJECT_ENVIRONMENT=sys.prefix,
        CUDA_VISIBLE_DEVICES="",
        NO_MKDOCS_2_WARNING="1",
    )


def test_every_need_of_a_runnable_example_is_one_the_check_knows():
    unknown = [
        f"{fence.location}: needs {name!r}; known: {sorted(NEEDS)}"
        for fence in RUNNABLE
        for name in fence.needs
        if name not in NEEDS
    ]
    assert not unknown, "\n".join(unknown)


@pytest.mark.slow
@pytest.mark.parametrize("fence", RUNNABLE, ids=lambda fence: fence.location)
def test_runnable_example_runs(fence):
    missing = [name for name in fence.needs if name in NEEDS and not NEEDS[name]()]
    if missing:
        pytest.skip(f"{fence.location}: this machine has no {', '.join(missing)}")
    if fence.language == "python":
        command = [sys.executable, "-c", fence.code]
    else:
        if "uv " in fence.code and shutil.which("uv") is None:
            pytest.skip(f"{fence.location}: uv is not on the PATH")
        command = ["bash", "-euo", "pipefail", "-c", fence.code]
    done = subprocess.run(
        command,
        cwd=pages.ROOT,
        env=_environment(),
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    assert done.returncode == 0, (
        f"{fence.location}: exit {done.returncode}\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}"
    )
