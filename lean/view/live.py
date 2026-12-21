"""The live window on a match: `python -m lean.view.live`.

The entry point over the play shell (`lean.view.play`): `Options` describes the match and
the look, `Window` opens the desktop window on a `Session`, and `--offscreen DIR --frames N`
renders the session's frames to PNG files instead (a check without a display). `--replay FILE`
opens a saved match (`lean.view.replays`) instead of starting one, and `--record` saves every
live match by itself.

    PYTHONPATH=. uv run --no-sync python -m lean.view.live [--map NAME]
        [--ships-per-team 4 | --ships-per-team 2 3] [--seed 0] [--fields 0]
        [--agent0 SPEC] [--agent1 SPEC] [--temperature0 T] [--temperature1 T]
        [--no-tracking] [--draw-vision]
        [--view team0] [--theme NAME] [--fly SHIP] [--offscreen DIR --frames N]
        [--replay FILE] [--replays DIR] [--record] [--runs DIR]

SPEC: scripted (default) or net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES].
T: the temperature a network side samples its actions at (1, the policy's own distribution, by
default; 0 takes its most likely action). `--runs DIR`: where the agent controls list the local
runs from (`lean.view.runs`: `data/runs` beside the checkout when not given).
SHIP: the index of a ship to fly from the deal (team 0's ships first).
See lean/view/NOTES.md.
"""

import time

import tyro

from .play.app import Options, run_offscreen


def main(arguments: list[str] | None = None) -> None:
    options = tyro.cli(Options, args=arguments, prog="python -m lean.view.live")
    try:
        if options.offscreen is not None:
            paths = run_offscreen(options)
            print(f"wrote {len(paths)} frames to {options.offscreen}")
            return
        from .play.window import Window

        started = time.perf_counter()
        window = Window(options)
    except ValueError as error:  # an unknown map, a bad size or agent, a match or replay that fails
        raise SystemExit(str(error)) from error
    print(f"window open in {time.perf_counter() - started:.1f} s", flush=True)
    window.run()


if __name__ == "__main__":
    main()
