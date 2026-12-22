"""The scale-dependent Elo report: one fit over the whole pool (bnb.eval.sd_elo.Fit).

    python -m bnb.eval sd-elo POOL_DIRECTORY [--pair A B [--sizes 8 8] [--crossover-size N]
        [--surface [MAX]]] [--anchor AGENT] [--output FILE]

Reads every store of the pool and plays nothing; `python -m bnb.eval rate` plays the games.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from bnb.eval import versions
from bnb.eval.leaderboard import game_config, write_atomic
from bnb.eval.sd_elo import ANCHOR, ANCHOR_ELO, MAX_SHIPS, REFERENCE_SIZE, Fit, Pool


def snapshot(pool: Pool, fit: Fit, elapsed: float) -> dict:
    policies = fit.policies((1, 2, 4, 8, 16, 32, 64))
    for identity, policy in policies.items():
        descriptions = pool.agents.get(identity, [])
        policy["kind"] = pool.kinds.get(identity)
        policy["checkpoints"] = sorted({spec["checkpoint"] for spec in descriptions})
        policy["weights"] = descriptions[0]["weights"] if descriptions else None
        policy["observed_size_range"] = fit.size_ranges[identity]
    return dict(
        generated_at=datetime.now(UTC).isoformat(),
        versions=versions.numbers(),
        anchor=fit.design.anchor,
        anchor_elo=ANCHOR_ELO,
        reference_size=REFERENCE_SIZE,
        status=fit.status,
        parameter_rank=fit.rank,
        free_parameters=fit.design.width,
        seconds=elapsed,
        model="per-policy quadratic in log2 fleet size, slopes at 1 and 64 ships bounded below",
        interval_method="95% model-based joint Wald; crossover inverts the Wald band",
        stores=pool.stores,
        eligible_games=sum(map(sum, pool.counts.values())),
        unequal_games=sum(sum(v) for (*_, n, m), v in pool.counts.items() if n != m),
        cells=len(pool.counts),
        members=list(fit.design.members),
        unratable=[
            dict(
                id=identity,
                games=games,
                checkpoints=sorted({spec["checkpoint"] for spec in pool.agents.get(identity, [])}),
            )
            for identity, games in sorted(fit.unratable.items())
        ],
        policies=policies,
        covariance_log_odds=fit.covariance.tolist() if fit.usable else None,
        intercept_indices=fit.design.bases,
        low_slope_indices=fit.design.low_slopes,
        high_slope_indices=fit.design.high_slopes,
    )


def report(
    pool_directory: Path,
    anchor: str = ANCHOR,
    pair=None,
    sizes=(8, 8),
    crossover_size=None,
    surface=None,
) -> dict:
    """The fit as JSON values; with `pair` (two agent ids of the pool) their matchup at `sizes`
    and, when asked, the size at which they are level and the score at every size."""
    started = time.monotonic()
    pool = Pool.read(pool_directory, game_config())
    fit = Fit.solve(pool.counts, anchor)
    result = snapshot(pool, fit, time.monotonic() - started)
    if pair:
        a, b = pair
        if a not in fit.design.members or b not in fit.design.members:
            raise ValueError("both policy IDs must have eligible games in the pool")
        prediction = fit.prediction(a, b, *sizes)
        result["matchup"] = dict(a=a, b=b, a_ships=sizes[0], b_ships=sizes[1], **prediction)
        if crossover_size is not None:
            result["crossover"] = fit.crossover(a, b, crossover_size)
        if surface is not None:
            result["surface"] = fit.surface(a, b, surface)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m bnb.eval sd-elo",
        description="Fit scale-dependent Elo to every game of a pool.",
    )
    parser.add_argument("pool", type=Path, help="directory of the store-*.sqlite files")
    parser.add_argument("--anchor", default=ANCHOR, help="agent id at 1000 (default the yardstick)")
    parser.add_argument("--output", type=Path, help="JSON file (default: printed)")
    parser.add_argument("--pair", nargs=2, metavar=("A", "B"), help="agent ids to compare")
    parser.add_argument("--sizes", type=float, nargs=2, default=(8, 8), help="A's and B's ships")
    parser.add_argument("--crossover-size", type=float, help="the weaker one's ships")
    parser.add_argument(
        "--surface",
        nargs="?",
        const=MAX_SHIPS,
        type=int,
        help=f"the score at every size up to this many ships per side (default {MAX_SHIPS})",
    )
    arguments = parser.parse_args(argv)
    if (arguments.crossover_size or arguments.surface) and arguments.pair is None:
        parser.error("--crossover-size and --surface need --pair")
    try:
        result = report(
            arguments.pool,
            arguments.anchor,
            arguments.pair,
            arguments.sizes,
            arguments.crossover_size,
            arguments.surface,
        )
    except ValueError as error:
        parser.error(str(error))
    text = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if arguments.output is None:
        print(text, end="")
    else:
        write_atomic(arguments.output, text)
