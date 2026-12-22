---
covers: [src/bnb/tool/__main__.py, src/bnb/tool/app.py, src/bnb/tool/index.html, src/bnb/tool/saved.py]
reviewed: 2026-12-22 18:20
---

# Tune a ship in the web tool

The web tool is a local server and one page in the browser. It draws a ship's turn
performance charts from its design inputs and fires its guns at a pinned target. The
server calls the game's own code (`bnb.game.tuning`, `bnb.tool.hit_range.HitRange`); the
page shows what the server returns.

## Start the server

The server needs the `tools`{.plain} extra, which `uv sync --all-extras` installs
([Install](../getting-started/install.md)).

<!-- not-runnable: serves until it is stopped -->
```bash
uv run --no-sync python -m bnb.tool --port 8000
```

It prints the page's address, `http://127.0.0.1:8000/`{.plain}, and serves on localhost
only. Ctrl-C stops it. To check the server without a browser, start it, fetch the page and
stop it:

<!-- runnable -->
```bash
uv run --no-sync python -m bnb.tool --port 8765 &
server=$!
trap 'kill "$server"' EXIT
uv run --no-sync python - <<'PY'
import time
import urllib.request

for attempt in range(120):
    try:
        page = urllib.request.urlopen("http://127.0.0.1:8765/").read().decode()
        break
    except OSError:
        time.sleep(0.5)
assert "Ships" in page, "the page is served"
PY
```

The page then fetches the presets from the server (`bnb.tool.design.presets`). That
request took about two minutes on two threads of the CPU sandbox this page was checked on,
so on a slow machine the sliders take a while to appear.

## Tune

The page (`src/bnb/tool/index.html`) has two tabs: Ships and Hit range.

1. On the Ships tab, pick a preset. The sliders are the preset's design inputs; the table
   below lists the game's own. Each sets one field of the ship card, by a closed formula
   or by a solve.
2. Move a slider. The server solves the card row for the new design
   (`bnb.game.tuning.design_row`) and redraws the charts, the warnings and the solved
   coefficients.
3. Press Fly checks to fly the design in the game and redraw the charts with its flown
   limits and points.
4. Open the Hit range tab to shoot at a pinned target with the design. To fly it, use the
   viewer's Ships panel ([Watch and fly a match](viewer.md#the-ships-panel-and-themes)).
5. Press Save to keep the design as a preset. Reset to preset puts the sliders back.

<!-- generated: design-inputs -->

## What to check afterwards

- A design that does not solve leaves the earlier charts in place and names the inputs it
  could not meet in the Warnings area.
- Save writes one JSON file per preset to the directory `bnb.tool.saved.DIRECTORY`, which
  is outside the repository. The viewer's Ships panel reads and writes the same files
  ([Watch and fly a match](viewer.md#the-ships-panel-and-themes)).
