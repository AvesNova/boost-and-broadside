"""The site builds in strict mode: broken links, missing pages, pages left out of the nav,
bad mkdocstrings targets, unresolved name links and unknown generated blocks all fail.

Needs the `docs` dependency group, which `uv sync` installs by default; without it, the
test skips and says so.
"""

import os
import subprocess
import sys

import pytest

from . import pages

pytestmark = pytest.mark.slow


def test_the_site_builds_in_strict_mode(tmp_path):
    reason = "the docs build needs the docs dependency group: uv sync"
    pytest.importorskip("mkdocs", reason=reason)
    pytest.importorskip("material", reason=reason)
    done = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict", "--site-dir", str(tmp_path)],
        cwd=pages.ROOT,
        env=dict(os.environ, NO_MKDOCS_2_WARNING="1", CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-8000:]
    built = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("index.html")}
    for page in pages.site_pages():
        source = page.path.relative_to(pages.DOCS).with_suffix("")
        target = source.parent if source.name == "index" else source
        assert (target / "index.html").as_posix() in built, f"{page.name} was not built"
