"""Rates new networks in a "rating round": a small member list per team size, so a call to
data/ratings/rate.sh stays at about 12 members.

A round is, per size: the new networks, the fixed anchors (a committed file), and the K strongest
networks of the latest full rating table at that size that are not already in the set. rate.sh
adds the yardstick and the arm7b rungs itself. Without --dry-run the script appends the chosen
sets to the round log and runs one rate.sh call per size, one after another.

    uv run --no-sync python toolbox/ratings/rating_round.py --new PATH...
        --sizes "1 4 16 64" --dry-run
"""

import argparse
import csv
import datetime
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
DATA = REPOSITORY.parent / "data"
RATINGS = DATA / "ratings"
RUNS = DATA / "runs"
DEFAULT_ANCHORS = Path(__file__).with_name("rating_anchors.txt")
DEFAULT_TABLES = RATINGS / "out-roster-2026-12-04"
# The 64v64 table of the roster directory is used when it exists, else the first of these.
FALLBACK_TABLES_64 = ("out-roster-2026-12-04-64", "out-B4AR4C", "out-seed1-pair")
RUNG_NAMES = (
    "bc_000100663296.pt",
    "rl_000010485760.pt",
    "rl_000030408704.pt",
    "rl_000060817408.pt",
)
YARDSTICK_RATING = 1000.0
RUNG_DIRECTORY = "arm7b-newgame-2026-11-30/checkpoints"


def normalize_path(text, runs=RUNS):
    """Turns "net:PATH", "PATH" or a table name ("net PATH (ema)") into one absolute path."""
    text = text.strip()
    if text.startswith("net:"):
        text = text[len("net:") :]
    elif text.startswith("net "):
        text = text[len("net ") :]
    if text.endswith(" (ema)"):
        text = text[: -len(" (ema)")]
    path = Path(text)
    if not path.is_absolute():
        path = path.resolve() if path.exists() else Path(runs) / path
    return os.path.realpath(path)


def rung_paths(runs=RUNS):
    return {normalize_path(f"{RUNG_DIRECTORY}/{name}", runs) for name in RUNG_NAMES}


def read_anchors(anchors_file, runs=RUNS):
    """Reads the anchor checkpoints (one per line, "#" starts the reason)."""
    anchors = []
    for line in Path(anchors_file).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            anchors.append(normalize_path(line, runs))
    return anchors


def read_table(table_file, runs=RUNS):
    """Reads a ladder CSV into (path, rating) pairs of its networks, strongest first."""
    rows = []
    with open(table_file, newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["name"]
            if not name.startswith("net "):
                continue
            rows.append((normalize_path(name, runs), float(row["rating"])))
    return sorted(rows, key=lambda item: -item[1])


def strongest_not_in(table, excluded, count):
    """The `count` strongest networks of the table that are not in `excluded`."""
    chosen = []
    for path, _ in table:
        if len(chosen) == count:
            break
        if path not in excluded and path not in chosen:
            chosen.append(path)
    return chosen


def spread_picks(table, excluded, count, floor=YARDSTICK_RATING):
    """The strongest network not in `excluded`, then nets nearest to evenly spaced ratings.

    The targets divide the span from the strongest rating down to the yardstick rating into
    `count` equal steps, so `count` picks cover the range from the best towards the worst.
    """
    candidates = [(path, rating) for path, rating in table if path not in excluded]
    if count <= 0 or not candidates:
        return []
    chosen = [candidates[0]]
    best = candidates[0][1]
    for step in range(1, count):
        target = best - step * (best - floor) / count
        remaining = [item for item in candidates if item not in chosen]
        if not remaining:
            break
        chosen.append(min(remaining, key=lambda item: abs(item[1] - target)))
    return [path for path, _ in chosen]


def choose_members(new, anchors, table, top, cap, rungs=frozenset(), mode="spread"):
    """The ordered member list: new networks, anchors, then the table picks.

    Mode "spread" picks the strongest network and evenly spaced ones below it down to the
    yardstick rating; mode "strongest" picks the `top` strongest. Networks already in the set,
    and the rungs rate.sh adds itself, are never picked again. The picks shrink so the list
    never exceeds `cap`; new networks plus anchors above the cap is an error.
    """
    fixed = []
    for path in [*new, *anchors]:
        if path not in fixed:
            fixed.append(path)
    if len(fixed) > cap:
        raise ValueError(f"{len(fixed)} new networks and anchors exceed the cap of {cap}")
    count = min(top, cap - len(fixed))
    excluded = set(fixed) | set(rungs)
    if mode == "strongest":
        return fixed + strongest_not_in(table, excluded, count)
    return fixed + spread_picks(table, excluded, count)


def table_file(size, tables_dir, ratings=RATINGS):
    """The latest full table at a size, and the file used (64v64 falls back to older tables)."""
    name = f"ladder-{size}v{size}.csv"
    candidates = [Path(tables_dir) / f"size{size}" / name]
    if size == 64:
        candidates = [
            Path(ratings) / "out-roster-2026-12-04-64" / "size64" / name,
            *(Path(ratings) / directory / "size64" / name for directory in FALLBACK_TABLES_64[1:]),
        ]
        candidates.insert(0, Path(tables_dir) / "size64" / name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no table for size {size}: tried {[str(c) for c in candidates]}")


def build_commands(round_name, members_by_size, ratings=RATINGS):
    """One rate.sh call per size; rate.sh keeps its own reuse of the pooled store per size."""
    return {
        size: [
            str(Path(ratings) / "rate.sh"),
            round_name,
            str(size),
            *[f"net:{path}" for path in members],
        ]
        for size, members in members_by_size.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--new", nargs="+", required=True, help="checkpoints under test")
    parser.add_argument("--sizes", default="1 4 16 64", help='team sizes, e.g. "1 4 16 64"')
    parser.add_argument("--top", type=int, default=5, help="strongest table networks per size")
    parser.add_argument(
        "--top-mode",
        choices=("spread", "strongest"),
        default="spread",
        help="spread: the best plus evenly spaced ratings down to the yardstick",
    )
    parser.add_argument("--cap", type=int, default=12, help="members per call (excluding rungs)")
    parser.add_argument("--anchors", default=str(DEFAULT_ANCHORS))
    parser.add_argument("--tables-dir", default=str(DEFAULT_TABLES))
    parser.add_argument("--round-name", help="rate.sh output name (default: round-<timestamp>)")
    parser.add_argument("--log", default=str(RATINGS / "rounds.jsonl"))
    parser.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    args = parser.parse_args(argv)

    round_name = args.round_name or datetime.datetime.now().strftime("round-%Y%m%d-%H%M")
    new = [normalize_path(path) for path in args.new]
    missing = [path for path in new if not os.path.exists(path)]
    if missing:
        parser.error(f"new networks not found: {missing}")
    anchors = read_anchors(args.anchors)
    rungs = rung_paths()
    sizes = [int(size) for size in args.sizes.split()]

    members_by_size, tables_used = {}, {}
    for size in sizes:
        tables_used[size] = table_file(size, args.tables_dir)
        table = read_table(tables_used[size])
        members_by_size[size] = choose_members(
            new, anchors, table, args.top, args.cap, rungs, args.top_mode
        )
    commands = build_commands(round_name, members_by_size)

    for size in sizes:
        count = len(members_by_size[size])
        print(f"== size {size}v{size}: {count} members, table {tables_used[size]}")
        best = read_table(tables_used[size])[0]
        print(f"  best of table: {best[0]} ({best[1]:.0f}); worst: scripted yardstick (1000)")
        print("  rate.sh adds the yardstick and the four arm7b rungs")
        for path in members_by_size[size]:
            role = "new" if path in new else "anchor" if path in anchors else "top"
            print(f"  {role:6s} {path}")
        print("  " + shlex.join(commands[size]))

    if args.dry_run:
        return 0
    record = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "round": round_name,
        "tables": {str(size): str(path) for size, path in tables_used.items()},
        "members": {str(size): members for size, members in members_by_size.items()},
    }
    with open(args.log, "a") as handle:
        handle.write(json.dumps(record) + "\n")
    for size in sizes:
        subprocess.run(commands[size], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
