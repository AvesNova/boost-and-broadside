"""Per-size Elo from the whole pool: published leaderboards with fit stamps, and gaps between
two agents read from one fit.

For team size n, every eligible n-vs-n game in the pool (`sd_elo.Pool.read`: every
`store-*.sqlite` in the pool directory) enters one plain Bradley-Terry fit (`sd_elo.Fit.solve`
with `slopes=False`): the anchor (the scripted yardstick) at 1000 Elo, 400 Elo per factor 10
in the odds, a draw half a win. Members with no finite estimate are left out and listed as
unratable with their game counts: those the separation check finds (`Fit.solve`), and those
in a part of the game graph with no path to the anchor (a rank-deficient fit; they are
dropped and the rest refitted). The fit's covariance gives any gap A - B and its standard
error.

    python -m lean.eval leaderboard POOL [--sizes 1 4 16 64] [--out DIR]
    python -m lean.eval gap POOL A B --size 64

Each published table carries the stamp of its fit: the time, the games used per size, the
game and inference versions and the fit's id, a hash of the counts fitted, the anchor and the
model. The same pool gives the same id, so a gap whose id matches a table's comes from the
same fit.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from lean.eval.rating import ELO_PER_NAT
from lean.eval.sd_elo import (
    ANCHOR,
    ANCHOR_ELO,
    Z95,
    AnchorWithoutGames,
    Counts,
    Fit,
    Pairing,
    Pool,
)
from lean.eval.store import (
    NetworkAgent,
    RandomAgent,
    ScriptedAgent,
    network_agents,
    short_hash,
)
from lean.eval.versions import GAME_VERSION, INFERENCE_VERSION

SIZES = (1, 4, 16, 64)
YARDSTICK = ScriptedAgent.of().id
MODEL = "plain Bradley-Terry on equal-size games"


def size_counts(pool: Pool, size: int) -> dict[Pairing, Counts]:
    """The pool's games of `size` against `size` ships."""
    return {key: value for key, value in pool.counts.items() if key[2] == key[3] == size}


@dataclass
class SizeFit:
    """One size's fit: `fit` (sd_elo.Fit, plain; None when the anchor has no games at the
    size), `games` the eligible n-vs-n games, `unratable` the members left out with their
    games, `id` the fit's hash, `seconds` its time."""

    size: int
    fit: Fit | None
    games: int
    unratable: dict[str, int]
    id: str
    seconds: float

    @property
    def status(self) -> str:
        return "anchor_without_games" if self.fit is None else self.fit.status

    @property
    def usable(self) -> bool:
        return self.fit is not None and self.fit.usable

    @property
    def members(self) -> tuple[str, ...]:
        """The rated members (none unless the fit is usable)."""
        return self.fit.design.members if self.usable else ()

    def rated(self, member: str) -> bool:
        return member in self.members

    def rating(self, member: str) -> tuple[float, float]:
        """(Elo, standard error) of a rated member."""
        value, error = self.fit.contrast(self.fit.design.ratings(member, [0.0])[0])
        return ANCHOR_ELO + ELO_PER_NAT * value, ELO_PER_NAT * error

    def gap(self, a: str, b: str) -> tuple[float, float]:
        """(A's rating - B's, its standard error) in Elo, from the fit's covariance."""
        if not self.usable:
            raise ValueError(f"the {self.size}v{self.size} fit is {self.status}")
        for member in (a, b):
            if not self.rated(member):
                state = "unratable" if member in self.unratable else "not in the fit"
                raise ValueError(f"{member} is {state} at {self.size}v{self.size}")
        design = self.fit.design
        row = design.ratings(a, [0.0])[0] - design.ratings(b, [0.0])[0]
        value, error = self.fit.contrast(row)
        return ELO_PER_NAT * value, ELO_PER_NAT * error

    def member_games(self) -> dict[str, int]:
        """Each rated member's games in the fit."""
        games = dict.fromkeys(self.members, 0)
        for (a, b, _, _), value in self.fit.counts.items() if self.usable else ():
            games[a] += sum(value)
            games[b] += sum(value)
        return games


def fit_size(pool: Pool, size: int, anchor: str = ANCHOR) -> SizeFit:
    """The plain fit of the pool's `size`-vs-`size` games, anchored at `anchor`. Without a
    fit (the anchor has no games, or only games against members whose results are separated,
    such as a new size's first won or lost games) the fit is None and every member is
    unratable."""
    started = time.monotonic()
    counts = size_counts(pool, size)
    identity = short_hash(
        MODEL, size, anchor, sorted([*key, *value] for key, value in counts.items())
    )
    games = sum(map(sum, counts.values()))
    unratable: dict[str, int] = {}

    def without_fit() -> SizeFit:
        unratable.clear()
        for (a, b, _, _), value in counts.items():
            for member in {a, b}:
                unratable[member] = unratable.get(member, 0) + sum(value)
        return SizeFit(size, None, games, unratable, identity, time.monotonic() - started)

    if anchor not in {member for key in counts for member in key[:2]}:
        return without_fit()
    remaining = counts
    while True:
        try:
            fit = Fit.solve(remaining, anchor, slopes=False)
        except AnchorWithoutGames:
            return without_fit()
        unratable.update(fit.unratable)
        loose = set(fit.unidentified) - {anchor}
        if fit.status != "rank_deficient" or not loose:
            break
        for (a, b, _, _), value in fit.counts.items():
            for member in loose & {a, b}:
                unratable[member] = unratable.get(member, 0) + sum(value)
        remaining = {key: value for key, value in fit.counts.items() if not loose & set(key[:2])}
    return SizeFit(size, fit, games, unratable, identity, time.monotonic() - started)


def agent_name(pool: Pool, identity: str) -> str:
    """Checkpoint paths and weights for a network, `scripted (yardstick)`, `scripted` or
    `random`."""
    kind = pool.kinds.get(identity)
    if kind == "network":
        specs = pool.agents.get(identity, [])
        paths = sorted({spec["checkpoint"] for spec in specs})
        weights = sorted({NetworkAgent.of(spec).label for spec in specs})
        return f"{' ; '.join(paths)} ({','.join(weights)})"
    if kind == "scripted":
        return "scripted (yardstick)" if identity == YARDSTICK else "scripted"
    return kind or "unknown"


def table(pool: Pool, result: SizeFit) -> list[dict]:
    """The size's rows, rated members by rating (highest first), then the unratable."""
    games = result.member_games()
    rows = []
    for member in result.members:
        rating, error = result.rating(member)
        rows.append(
            dict(agent=member, name=agent_name(pool, member), kind=pool.kinds.get(member),
                 rating=rating, error=error, games=games[member], unratable=False)
        )  # fmt: skip
    rows.sort(key=lambda row: -row["rating"])
    for member, played in sorted(result.unratable.items()):
        rows.append(
            dict(agent=member, name=agent_name(pool, member), kind=pool.kinds.get(member),
                 rating=None, error=None, games=played, unratable=True)
        )  # fmt: skip
    return rows


def stamp(pool_directory: Path, pool: Pool, results: dict[int, SizeFit], anchor: str) -> dict:
    """The fit stamp: time, versions, anchor, and per size the games used and the fit's id."""
    return dict(
        generated_at=datetime.now(UTC).isoformat(),
        pool=str(pool_directory),
        game_version=GAME_VERSION,
        inference_version=INFERENCE_VERSION,
        model=MODEL,
        anchor=anchor,
        anchor_elo=ANCHOR_ELO,
        stores=pool.stores,
        fit_id=short_hash(anchor, {size: result.id for size, result in results.items()}),
        sizes={
            str(size): dict(
                fit_id=result.id,
                status=result.status,
                games=result.games,
                games_fitted=sum(result.member_games().values()) // 2,
                rated=len(result.members),
                unratable=len(result.unratable),
                seconds=round(result.seconds, 3),
            )
            for size, result in results.items()
        },
    )


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(text)
            file.flush()
            os.chmod(file.name, 0o644)
            os.replace(file.name, path)
        finally:
            temporary.unlink(missing_ok=True)


CSV_COLUMNS = ("size", "agent", "name", "kind", "rating", "error", "games", "unratable")


def table_csv(size: int, rows: list[dict], size_stamp: dict) -> str:
    """The table as CSV, after comment lines carrying the stamp."""
    text = io.StringIO()
    for key, value in size_stamp.items():
        text.write(f"# {key}: {value}\n")
    writer = csv.writer(text)
    writer.writerow(CSV_COLUMNS)
    for row in rows:
        writer.writerow(
            [f"{size}v{size}", row["agent"], row["name"], row["kind"],
             "" if row["rating"] is None else f"{row['rating']:.1f}",
             "" if row["error"] is None else f"{row['error']:.1f}",
             row["games"], int(row["unratable"])]
        )  # fmt: skip
    return text.getvalue()


def format_table(size: int, rows: list[dict]) -> str:
    lines = [f"{size}v{size}    rating    error   games  agent         name"]
    for row in rows:
        if row["unratable"]:
            figures = f"{'unratable':>18}"
        else:
            figures = f"{row['rating']:8.1f} +- {row['error']:6.1f}"
        lines.append(f"      {figures}  {row['games']:6d}  {row['agent']}  {row['name']}")
    return "\n".join(lines)


def publish(pool_directory: Path, sizes, output: Path, anchor: str = ANCHOR) -> dict:
    """Fits every size over all eligible data and writes, per size, `leaderboard-NvN.csv`
    (stamp lines, then the table) and `leaderboard-NvN.json` (stamp and rows), and
    `stamp.json` for all sizes. Returns the stamp."""
    pool = Pool.read(pool_directory, game_config())
    results = {size: fit_size(pool, size, anchor) for size in sizes}
    return write_tables(pool_directory, pool, results, output, anchor)


def write_tables(
    pool_directory: Path, pool: Pool, results: dict[int, SizeFit], output: Path, anchor: str
) -> dict:
    """`publish`'s files for fits already made from `pool`; returns the stamp."""
    whole = stamp(pool_directory, pool, results, anchor)
    for size, result in results.items():
        size_stamp = dict(
            generated_at=whole["generated_at"],
            game_version=GAME_VERSION,
            inference_version=INFERENCE_VERSION,
            anchor=anchor,
            anchor_elo=ANCHOR_ELO,
            **whole["sizes"][str(size)],
        )
        rows = table(pool, result)
        write_atomic(output / f"leaderboard-{size}v{size}.csv", table_csv(size, rows, size_stamp))
        write_atomic(
            output / f"leaderboard-{size}v{size}.json",
            json.dumps(dict(stamp=size_stamp, rows=rows), indent=2, allow_nan=False) + "\n",
        )
        print(f"{size}v{size}: fit {result.id}, {result.status}, {result.games} games")
        if rows:
            print(format_table(size, rows), flush=True)
    write_atomic(output / "stamp.json", json.dumps(whole, indent=2, allow_nan=False) + "\n")
    return whole


def agent_id(text: str) -> str:
    """`net:CHECKPOINT[:live|ema|uniform][:nearest=A,E][:aggression=A][:levels=W1/...]` (ema
    by default;
    lean.eval.store.network_agents), `yardstick`, `random` or an id."""
    if text == "yardstick":
        return YARDSTICK
    if text == "random":
        return RandomAgent().id
    if text.startswith("net:"):
        return network_agents(text)[0].id
    return text


def gap_report(pool: Pool, result: SizeFit, a: str, b: str) -> dict:
    """A - B at the fit's size: the gap, its standard error and 95% interval, and each side's
    rating and games."""
    value, error = result.gap(a, b)
    games = result.member_games()
    sides = {}
    for name, member in (("a", a), ("b", b)):
        rating, rating_error = result.rating(member)
        sides[name] = dict(
            agent=member, name=agent_name(pool, member), rating=rating, error=rating_error,
            games=games[member],
        )  # fmt: skip
    return dict(
        size=result.size,
        fit_id=result.id,
        games=result.games,
        gap=value,
        error=error,
        ci95=[value - Z95 * error, value + Z95 * error],
        **sides,
    )


def game_config():
    from lean.game import GameConfig

    return GameConfig()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m lean.eval leaderboard|gap",
        description="Per-size Elo leaderboards from the whole pool, or a gap from one fit.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    board = commands.add_parser("leaderboard", help="fit every size and write the tables")
    board.add_argument("pool", type=Path, help="directory of the store-*.sqlite files")
    board.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    board.add_argument("--out", type=Path, default=None, help="default POOL/leaderboard")
    board.add_argument("--anchor", default="yardstick", help="agent at 1000 Elo")
    gap = commands.add_parser("gap", help="A's rating minus B's at one size, from one fit")
    gap.add_argument("pool", type=Path, help="directory of the store-*.sqlite files")
    gap.add_argument("a")
    gap.add_argument("b")
    gap.add_argument("--size", type=int, required=True)
    gap.add_argument("--anchor", default="yardstick", help="agent at 1000 Elo")
    gap.add_argument("--json", action="store_true", help="print the report as JSON")
    arguments = parser.parse_args(argv)
    anchor = agent_id(arguments.anchor)
    try:
        if arguments.command == "leaderboard":
            publish(
                arguments.pool,
                arguments.sizes,
                arguments.out or arguments.pool / "leaderboard",
                anchor,
            )
            return
        pool = Pool.read(arguments.pool, game_config())
        result = fit_size(pool, arguments.size, anchor)
        report = gap_report(pool, result, agent_id(arguments.a), agent_id(arguments.b))
    except ValueError as error:
        parser.error(str(error))
    if arguments.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    size = report["size"]
    for side in ("a", "b"):
        entry = report[side]
        print(
            f"{side.upper()}: {entry['rating']:7.1f} +- {entry['error']:5.1f}  "
            f"{entry['games']:6d} games  {entry['agent']}  {entry['name']}"
        )
    low, high = report["ci95"]
    ratio = report["gap"] / report["error"] if report["error"] else math.inf
    print(
        f"{size}v{size} gap A - B: {report['gap']:+.1f} +- {report['error']:.1f} Elo "
        f"(95% {low:+.1f} .. {high:+.1f}; z {ratio:+.2f}); "
        f"fit {report['fit_id']}, {report['games']} games"
    )
