"""Command line and reporting for the full-store SD-Elo evaluator."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import tempfile
import time
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import torch

from lean.eval import Store, versions
from lean.eval.sd_batch import DEFAULT_BUCKETS, SEGMENT, Archive, Worker, checkpoints
from lean.eval.sd_crossover import CrossoverDraw, crossover_targets, plan_crossover
from lean.eval.sd_elo import ANCHOR, ANCHOR_ELO, MAX_SHIPS, REFERENCE_SIZE, Fit, Pool
from lean.eval.sd_followup import (
    FOLLOW_UP_EVERY,
    confirmed_errors,
    follow_up_targets,
    plan_follow_up,
    recent_forecasts,
)
from lean.eval.sd_sample import COVERAGE_SHARE, Sampler
from lean.game import GameConfig

# While a playable policy is unratable, one batch in this many is chosen by the coverage sampler
# over every playable policy, so it can collect the games that make it ratable.
UNRATABLE_COVERAGE_EVERY = 4


def emit(event: str, **data):
    print(
        json.dumps(dict(event=event, utc=datetime.now(UTC).isoformat(), **data), allow_nan=False),
        flush=True,
    )


def publish(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(obj, file, allow_nan=False, indent=2)
            file.write("\n")
            file.flush()
            os.replace(file.name, path)
        finally:
            temporary.unlink(missing_ok=True)


def fit_pool(root, game, anchor, start: Fit | None = None):
    started = time.monotonic()
    pool = Pool.read(root, game)
    fit = Fit.solve(pool.counts, anchor, start)
    return pool, fit, time.monotonic() - started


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


def report(args, root, game):
    pool, fit, seconds = fit_pool(root, game, args.anchor)
    result = snapshot(pool, fit, seconds)
    if args.pair:
        a, b = args.pair
        if a not in fit.design.members or b not in fit.design.members:
            raise ValueError("both policy IDs must have eligible games in the pool")
        result["matchup"] = dict(
            a=a,
            b=b,
            a_ships=args.sizes[0],
            b_ships=args.sizes[1],
            **fit.prediction(a, b, *args.sizes),
        )
        if args.crossover_size is not None:
            result["crossover"] = fit.crossover(a, b, args.crossover_size)
        if args.surface is not None:
            result["surface"] = fit.surface(a, b, args.surface)
    if args.output is None:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        publish(args.output, result)
        emit("fit", path=str(args.output), status=fit.status, eligible=result["eligible_games"])


def collect(args, root, game, archive, worker, output):
    count = 0
    stop = False

    def stop_after_batch(_signal, _frame):
        nonlocal stop
        stop = True

    previous = {
        sig: signal.signal(sig, stop_after_batch) for sig in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        pool, fit, elapsed = fit_pool(root, game, args.anchor)
        agents = checkpoints(pool, args.checkpoint, args.exclude)
        publish(output / "latest-fit.json", snapshot(pool, fit, elapsed))
        emit(
            "catalog",
            status=fit.status,
            seconds=elapsed,
            playable=len(agents),
            fitted=len(fit.design.members),
            unratable=len(fit.unratable),
            unavailable=sorted(set(fit.design.members) - set(agents)),
        )
        while not stop and (args.batches == 0 or count < args.batches):
            before = time.monotonic()
            history = archive.history()
            costs = archive.costs()
            seed = args.seed + len(history)
            plan = None
            diagnostics = {}
            reason = "crossover_floor"
            ratable = agents.keys() & fit.design.low_slopes.keys()
            unratable = agents.keys() & fit.unratable.keys()
            if (
                args.strategy == "crossover"
                and fit.usable
                and agents.keys() <= ratable | unratable
                and not (unratable and len(history) % UNRATABLE_COVERAGE_EVERY == 0)
            ):
                targets = crossover_targets(fit, ratable, pool.counts, args.buckets)
                plan = plan_crossover(targets, args.roster, costs)
                cycles = sum(
                    any(key.startswith("crossover_") for key in batch.get("allocation", {}))
                    for batch in history
                )
                if plan is None or (cycles + 1) % FOLLOW_UP_EVERY == 0:
                    signals = confirmed_errors(fit, targets, recent_forecasts(archive.db, game))
                    follow_ups = follow_up_targets(fit, pool.counts, signals, args.buckets)
                    diagnostics.update(
                        crossover_confirmed_errors=len(signals),
                        crossover_follow_ups_due=len(follow_ups),
                    )
                    if follow_ups:
                        plan = plan_follow_up(targets, follow_ups, args.roster)
                        reason = "crossover_forecast_error"
                        strongest = follow_ups[0]
                        diagnostics["crossover_probe"] = dict(
                            cell=strongest.target.cell,
                            residual=strongest.residual,
                            evidence_games=strongest.evidence_games,
                            expected_score=fit.prediction(*strongest.target.cell)["expected_score"],
                        )
            if plan is None:
                sampler = Sampler(
                    fit, agents, pool.counts, history, coverage_share=args.coverage_share
                )
                bucket, roster, reason, rates = sampler.choose(args.buckets, args.roster, costs)
                source = sampler.games(bucket, roster, seed)
            else:
                bucket, roster, rates = plan.bucket, plan.roster, {}
                source = CrossoverDraw(plan, seed)
                diagnostics.update(
                    crossover_scale=plan.scale,
                    crossover_coverage=plan.coverage,
                    crossover_selected_targets=len(plan.targets),
                )
            envs, cutoff = DEFAULT_BUCKETS[bucket]
            if args.max_envs:
                envs = min(envs, args.max_envs)
            if args.tick_cutoff is not None:
                cutoff = args.tick_cutoff
            fixed = None
            if reason == "crossover_forecast_error":
                missing = sum(target.missing for target in plan.targets)
                probes = sum(
                    target.missing
                    for target in plan.targets
                    if target.purpose == "crossover_follow_up"
                )
                fixed = source.draw(min(missing, max(envs, probes)))
                envs = min(envs, len(fixed))
                cutoff = None
            emit(
                "batch_selected",
                bucket=bucket,
                roster=roster,
                reason=reason,
                gain_per_second=rates,
                selection_s=time.monotonic() - before,
                envs=envs,
                tick_cutoff=cutoff,
                coverage_share=args.coverage_share,
                strategy=args.strategy,
                fixed_games=len(fixed) if fixed is not None else None,
                **diagnostics,
            )
            batch, metrics = worker.play(
                kind="collect",
                bucket=bucket,
                envs=envs,
                cutoff=cutoff,
                roster=roster,
                agents=agents,
                fit=fit,
                seed_base=args.seed,
                draw=source.draw if fixed is None else None,
                fixed=fixed,
            )
            pool, fit, elapsed = fit_pool(root, game, args.anchor, fit if fit.usable else None)
            result = snapshot(pool, fit, elapsed)
            result.update(batch=batch, last_selection=reason, last_batch=metrics)
            publish(output / "latest-fit.json", result)
            emit(
                "refit",
                batch=batch,
                status=fit.status,
                seconds=elapsed,
                unratable=len(fit.unratable),
                eligible=result["eligible_games"],
                unequal=result["unequal_games"],
            )
            count += 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def validate(args, root, game, archive, worker, output):
    from lean.eval import sd_validate

    pool, fit, elapsed = fit_pool(root, game, args.anchor)
    agents = checkpoints(pool, args.checkpoint, args.exclude)
    plan = sd_validate.plan(fit, agents)
    run = output / datetime.now(UTC).strftime("validation-%Y%m%dT%H%M%S%fZ.json")
    details = dict(
        frozen_fit=snapshot(pool, fit, elapsed),
        plan=plan,
        completed_batches=[],
        predictive_interval_method="95% binomial reference mixed over fitted logit uncertainty",
    )
    publish(run, details)
    emit("validation_started", plan=str(run), games=sum(cell["games"] for cell in plan))
    outcomes = defaultdict(list)
    for bucket, games in sd_validate.queues(plan, args.seed):
        envs, _ = DEFAULT_BUCKETS[bucket]
        # Limit validation routing widths: its roster is unrestricted and its queue finite.
        envs = min(envs, args.max_envs or 64, len(games))
        roster = sorted({a for game_spec in games for a in game_spec.cell[:2]})
        batch, _ = worker.play(
            kind="validation",
            bucket=bucket,
            envs=envs,
            cutoff=None,
            roster=roster,
            agents=agents,
            fit=fit,
            seed_base=args.seed,
            fixed=games,
        )
        for i, result in archive.db.execute(
            "SELECT game_index,result FROM sd_games WHERE batch_id=? ORDER BY game_index", (batch,)
        ):
            outcomes[games[i].cell].append(result)
        details["completed_batches"].append(batch)
        publish(run, details)
    details["result"] = sd_validate.summarize(plan, outcomes)
    publish(run, details)
    publish(output / "latest-validation.json", details)
    pool, fit, elapsed = fit_pool(root, game, args.anchor)
    publish(output / "latest-fit.json", snapshot(pool, fit, elapsed))
    emit(
        "validation_completed",
        path=str(run),
        **{k: v for k, v in details["result"].items() if k != "cells"},
    )


CHECKPOINT_WEIGHTS = ("ema", "live", "uniform")


def checkpoint_argument(text: str) -> tuple[Path, str]:
    """`--checkpoint`'s value: (path, weights) of PATH (the EMA weights) or PATH:WEIGHTS
    (CHECKPOINT_WEIGHTS)."""
    path, colon, weights = text.rpartition(":")
    if colon and weights in CHECKPOINT_WEIGHTS:
        return Path(path), weights
    return Path(text), "ema"


def make_parser():
    parser = argparse.ArgumentParser(
        prog="python -m lean.eval sd-elo",
        description="Fit, validate, or collect games for full-store scale-dependent Elo.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "collect", "validate"):
        command = commands.add_parser(name)
        command.add_argument("pool", type=Path, help="directory containing the master stores")
        command.add_argument(
            "--anchor", default=ANCHOR, help="reference agent ID (default the yardstick)"
        )
        command.add_argument(
            "--output", type=Path, help="fit JSON file or collection report folder"
        )
        if name == "fit":
            command.add_argument("--pair", nargs=2, metavar=("A", "B"))
            command.add_argument("--sizes", type=float, nargs=2, default=(8, 8))
            command.add_argument("--crossover-size", type=float)
            command.add_argument(
                "--surface",
                nargs="?",
                const=MAX_SHIPS,
                type=int,
                help="export the matchup surface up to this many ships per side (default 64)",
            )
            continue
        command.add_argument(
            "--checkpoint",
            type=checkpoint_argument,
            action="append",
            default=[],
            metavar="PATH[:WEIGHTS]",
            help=(
                "add a readable checkpoint to the catalog: its EMA weights, or the weights named "
                "after a colon (ema, live or uniform); repeat the option for several"
            ),
        )
        command.add_argument(
            "--exclude",
            type=checkpoint_argument,
            action="append",
            default=[],
            metavar="PATH[:WEIGHTS]",
            help="leave this checkpoint out of the catalog (it stays in the fit); repeatable",
        )
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        command.add_argument("--max-envs", type=int, help="cap environments per batch")
        command.add_argument("--seed", type=int, default=741000)
        if name == "collect":
            command.add_argument("--batches", type=int, default=1, help="0 collects continuously")
            command.add_argument("--roster", type=int, default=8, help="maximum models per batch")
            command.add_argument(
                "--strategy",
                choices=("information", "crossover"),
                default="information",
                help="global Fisher information or repeat games per pair and log-scale crossover",
            )
            command.add_argument(
                "--coverage-share",
                type=float,
                default=COVERAGE_SHARE,
                help="fraction of within-bucket sampling weighted toward underplayed matchups",
            )
            command.add_argument(
                "--tick-cutoff", type=int, help="override the bucket refill cutoff"
            )
            command.add_argument(
                "--buckets",
                nargs="+",
                type=int,
                choices=DEFAULT_BUCKETS,
                default=list(DEFAULT_BUCKETS),
            )
    return parser


def main(argv=None) -> None:
    parser = make_parser()
    args = parser.parse_args(argv)
    root = args.pool.resolve()
    game = GameConfig()
    # Keep the small linear algebra and simulator's CPU overhead bounded.
    torch.set_num_threads(2)
    try:
        if args.command == "fit":
            if (args.crossover_size is not None or args.surface is not None) and args.pair is None:
                parser.error("--crossover-size and --surface require --pair")
            return report(args, root, game)
        if args.max_envs is not None and args.max_envs < 1:
            parser.error("--max-envs must be positive")
        if args.command == "collect":
            if args.batches < 0 or args.roster < 2:
                parser.error("--batches must be nonnegative and --roster at least 2")
            if not 0 <= args.coverage_share <= 1:
                parser.error("--coverage-share must be between 0 and 1")
            if len(set(args.buckets)) != len(args.buckets):
                parser.error("--buckets must be unique")
            if args.tick_cutoff is not None and (
                args.tick_cutoff < 0 or args.tick_cutoff % SEGMENT
            ):
                parser.error(f"--tick-cutoff must be a nonnegative multiple of {SEGMENT}")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        if versions.stale_kinds():
            parser.error("evaluation versions need to acknowledge changed game or inference code")
        if not root.is_dir() or not any(root.glob("store-*.sqlite")):
            parser.error(f"no master stores in {root}")
        output = args.output or root / "sd-elo"
        with (root / ".sd-elo.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"an SD-Elo worker already holds {root / '.sd-elo.lock'}")
            store = Store(root / "store-sd-elo.sqlite")
            with closing(store.connection):
                archive = Archive(store)
                recovered = archive.interrupt_incomplete()
                if recovered:
                    emit("interrupted_batches", count=recovered)
                worker = Worker(archive, game, args.device, emit)
                action = collect if args.command == "collect" else validate
                action(args, root, game, archive, worker, output)
    except ValueError as error:
        parser.error(str(error))
