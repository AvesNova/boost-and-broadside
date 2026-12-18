"""The `rate` command: per-size Elo jobs on the shared planner (lean.eval.planner) over the
whole pool, with pool opponents, the arm test and the per-size leaderboard objective.

    python -m lean.eval rate POOL --arm A [A ...] --control C [C ...] [--sizes 1 4 16 64]
    python -m lean.eval rate POOL AGENT [AGENT ...] [--sizes 1 4 16 64]
    python -m lean.eval rate POOL --all --sizes 4

Per size, games go to `POOL/store-NvN.sqlite` and every refill refits the size from the whole
pool. The arm test decides on the averaged weights, ema(arm) - ema(control) (live - live is
reported alongside), and stops a size when that gap is decided (its 99% interval excludes 0)
or measured (its standard error within the size's target: planner.ARM_TARGET_ELO, or
--target-elo for every size; --target-scale multiplies the by-size targets, 2 for a coarse
round that a later run at 1 refines, its games kept), or the cap is spent;
the arm wins when it wins at 64v64 and loses at none of 1v1, 4v4 and 16v16. The leaderboards
are published again at the end (lean.eval.leaderboard), and, for the default pool, the arms
results page (lean.eval.arms).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from lean.eval.leaderboard import SIZES, agent_name, game_config, publish, write_atomic
from lean.eval.planner import (
    ARM_TARGET_ELO,
    LOT,
    ROSTER_LIMIT,
    TARGET_ELO,
    Z99,
    Agents,
    ArmTest,
    Leaderboard,
    SizePlanner,
    budget_for,
    envs_for,
    run_size,
    store_name,
)
from lean.eval.rating import ELO_PER_NAT
from lean.eval.sd_elo import ANCHOR, Pool
from lean.eval.store import NetworkAgent, RandomAgent, ScriptedAgent, short_hash
from lean.eval.versions import GAME_VERSION, INFERENCE_VERSION

# The arm verdict: a winner wins at DECIDING_SIZE and loses at none of GUARD_SIZES.
DECIDING_SIZE = 64
GUARD_SIZES = (1, 4, 16)


def agents_of(text: str) -> list:
    """`net:CHECKPOINT[:live|ema|uniform]` (ema by default; `:live,ema` gives both),
    `yardstick`, `random`, or an agent id (a string, resolved from the pool)."""
    if text.startswith("net:"):
        path, _, weights = text.removeprefix("net:").partition(":")
        absolute = str(Path(path).absolute())
        return [NetworkAgent(absolute, name) for name in (weights or "ema").split(",")]
    if text == "yardstick":
        return [ScriptedAgent.of()]
    if text == "random":
        return [RandomAgent()]
    return [text]


def decision_agent(ids: list[str], objects: list) -> str:
    """The agent of one side that decides the arm test: its averaged (ema) network weights,
    else (one weights kind given) the side's first agent."""
    for agent in objects:
        if isinstance(agent, NetworkAgent) and agent.weights == "ema" and agent.id in ids:
            return agent.id
    return ids[0]


def identities(texts) -> tuple[list[str], list]:
    """(ids, the agent objects among them) of command-line agents."""
    ids, objects = [], []
    for text in texts:
        for agent in agents_of(text):
            if isinstance(agent, str):
                ids.append(agent)
            else:
                ids.append(agent.id)
                objects.append(agent)
    return list(dict.fromkeys(ids)), objects


def arm_verdict(results: dict[int, tuple[str | None, float | None]]) -> dict:
    """From each size's (verdict, gap): a winner wins at 64v64 and loses at none of 1v1, 4v4
    and 16v16. `sizes`: each needed size's verdict. `close`: the verdict rests on a level
    result (64v64 level, or a winner with a guard size level and the arm behind there), to be
    settled by a second seed."""
    needed = (DECIDING_SIZE, *GUARD_SIZES)
    missing = [size for size in needed if results.get(size, (None, None))[0] is None]
    if missing:
        return dict(verdict="incomplete", missing=missing, close=None, sizes={})
    verdicts = {size: results[size][0] for size in needed}
    winner = verdicts[DECIDING_SIZE] == "win" and all(
        verdicts[size] != "loss" for size in GUARD_SIZES
    )
    close = verdicts[DECIDING_SIZE] == "level" or (
        winner and any(verdicts[size] == "level" and results[size][1] < 0 for size in GUARD_SIZES)
    )
    return dict(
        verdict="winner" if winner else "not a winner", missing=[], close=close, sizes=verdicts
    )


def member_name(planner: SizePlanner, member: str) -> str:
    """The agent's name from the pool (lean.eval.leaderboard.agent_name), else, for an agent
    being rated whose row the pool read did not hold yet, from its own description."""
    name = agent_name(planner.pool, member)
    agent = planner.agents.known.get(member)
    if name == "unknown" and isinstance(agent, NetworkAgent):
        return f"{agent.checkpoint} ({agent.weights})"
    if name == "unknown" and isinstance(agent, (ScriptedAgent, RandomAgent)):
        return "scripted" if isinstance(agent, ScriptedAgent) else "random"
    return name


def size_entry(planner: SizePlanner, run=None) -> dict:
    """The report of one size: the fit, the agents rated, and for the arm test the gap, its
    99% interval and the verdict."""
    state = planner.current()
    result = state.result
    games = result.member_games()
    entry = dict(
        size=planner.size,
        fit_id=result.id,
        status=result.status,
        games=result.games,
        budget=planner.budget,
        played=planner.played,
        stop=planner.stop_reason(),
        agents=[
            dict(
                agent=member, name=member_name(planner, member), elo=state.elo(member),
                error=state.error(member),
                games=games.get(member, result.unratable.get(member, 0)),
                unratable=member in result.unratable,
            )
            for member in planner.objective.named or planner.targets()
        ],
    )  # fmt: skip
    if run is not None:
        entry.update(reason=run.reason, calls=run.calls, seconds=round(run.seconds, 1))
    objective = planner.objective
    if isinstance(objective, ArmTest):
        gap = objective.gap(state)
        entry.update(
            decision=" - ".join(objective.decision), gap=None, error=None, ci99=None,
            verdict=None, pairs=objective.pair_gaps(state), target_elo=objective.target_elo,
        )  # fmt: skip
        if gap is not None:
            value, error = gap
            entry.update(
                gap=value,
                error=error,
                ci99=[value - Z99 * error, value + Z99 * error],
                verdict=ArmTest.verdict(value, error),
            )
    return entry


def describe(planner: SizePlanner, envs: int, show: int = 6) -> list[str]:
    """The dry run's account of the first call: the fit, the stop check, each named agent's
    ranked opponents (why), the roster and the planned games with their expected
    information."""
    state = planner.current()
    result = state.result
    size = planner.size
    lines = [
        f"{size}v{size}: fit {result.id} ({result.status}, {result.games} games, "
        f"{len(result.members)} rated, {len(result.unratable)} unratable); "
        f"cap {planner.budget} new games, {envs} environments"
    ]
    entry = size_entry(planner)
    if "gap" in entry and entry["gap"] is not None:
        low, high = entry["ci99"]
        lines.append(
            f"  decision gap {entry['decision']} now: {entry['gap']:+.1f} +- "
            f"{entry['error']:.1f} Elo "
            f"(99% {low:+.1f} .. {high:+.1f}), {entry['verdict']}; stop now: {entry['stop']} "
            f"(target +- {entry['target_elo']:g})"
        )
        for pair in entry["pairs"]:
            lines.append(
                f"    {pair['arm']} - {pair['control']}: {pair['gap']:+.1f} +- {pair['error']:.1f}"
            )
    else:
        lines.append(f"  stop now: {entry['stop']}")
    roles = {}
    if isinstance(planner.objective, ArmTest):
        roles = {a: "arm" for a in planner.objective.arm} | {
            c: "control" for c in planner.objective.control
        }
    for agent in entry["agents"]:
        rating = (
            "unplaced" if agent["elo"] is None else f"{agent['elo']:.1f} +- {agent['error']:.1f}"
        )
        lines.append(
            f"  {roles.get(agent['agent'], 'rated'):7s} {agent['agent']}  {rating}  "
            f"{agent['games']} games  {agent['name']}"
        )
    roster, ranking = planner.roster()
    for target, opponents in ranking.items():
        own = state.elo(target)
        heading = "unplaced: seeding" if own is None else f"{own:.1f}"
        lines.append(f"  opponents of {target} ({heading}), most informative first:")
        for opponent in opponents[:show]:
            member = opponent.agent
            elo = state.elo(member)
            figures = "" if elo is None else f"{elo:7.1f}"
            if opponent.gain is None:
                why = opponent.reason
            else:
                score = state.expected(target, member)
                figures += f" ({opponent.difference:+6.1f}, p={score:.2f})"
                why = f"gain {opponent.gain * ELO_PER_NAT**2:8.1f} Elo^2 per lot"
            lines.append(
                f"    {member}  {figures}  {why}{'  [roster]' if member in roster else ''}  "
                f"{member_name(planner, member)[-70:]}"
            )
        anchor_rank = next(
            (n for n, opponent in enumerate(opponents) if opponent.agent == planner.anchor), None
        )
        if anchor_rank is not None and anchor_rank >= show:
            lines.append(f"    (the anchor {planner.anchor} ranks {anchor_rank + 1})")
    networks = [member for member in roster if planner.agents.network(member)]
    lines.append(
        f"  roster: {len(networks)} networks (limit {planner.roster_limit}) + "
        f"{len(roster) - len(networks)} scripted/random: {', '.join(roster)}"
    )
    refill_below = max(planner.lot, envs // 4)
    plan = planner.plan(envs + refill_below, roster)
    stopped = entry["stop"]
    lines.append(
        f"  first call: {len(plan.games)} games planned (the call refills as they finish)"
        + (f"; the stop rule is already met ({stopped}), so a run plays none" if stopped else "")
    )
    for (a, b), cell in sorted(plan.pairings.items(), key=lambda item: -item[1]["games"]):
        p = "" if cell["expected"] is None else f"p(A)={cell['expected']:.2f}"
        lines.append(
            f"    {a} v {b}  {cell['games']:5d} games  {p:10s} "
            f"information {cell['information']:7.1f}  ({cell['purpose']})"
        )
    if isinstance(planner.objective, ArmTest) and entry.get("gap") is not None:
        pending = Counter()
        for a, b, _ in plan.games:
            pending[a, b] += 1
        covariance = state.with_pending(pending)
        contrasts, _ = planner.objective.terms(state)
        gap_row = contrasts[0]
        after = float(gap_row @ covariance @ gap_row) ** 0.5 * ELO_PER_NAT
        lines.append(f"  expected gap error after these games: {entry['error']:.1f} -> {after:.1f}")
    return lines


def text_report(report: dict) -> str:
    lines = [f"rate {report['generated_at']} pool {report['pool']} (fit {report['fit_id']})"]
    for entry in report["sizes"]:
        size = entry["size"]
        head = (
            f"{size}v{size}: fit {entry['fit_id']}, {entry['games']} games, "
            f"{entry['played']} played (cap {entry['budget']}), "
            f"stop {entry.get('reason', entry['stop'])}"
            + (f" (target +- {entry['target_elo']:g})" if entry.get("target_elo") else "")
        )
        lines.append(head)
        if entry.get("gap") is not None:
            low, high = entry["ci99"]
            lines.append(
                f"  decision gap {entry['decision']}: {entry['gap']:+.1f} +- "
                f"{entry['error']:.1f} Elo (99% {low:+.1f} .. "
                f"{high:+.1f}): {entry['verdict']}"
            )
            for pair in entry["pairs"]:
                lines.append(
                    f"    {pair['arm']} - {pair['control']}: {pair['gap']:+.1f} +- "
                    f"{pair['error']:.1f}"
                )
        elif "gap" in entry:
            lines.append("  gap: a side is not placed (no verdict)")
        for agent in entry["agents"]:
            rating = (
                "unplaced"
                if agent["elo"] is None
                else f"{agent['elo']:.1f} +- {agent['error']:.1f}"
            )
            lines.append(f"  {agent['agent']}  {rating}  {agent['games']} games  {agent['name']}")
    if "arm" in report:
        arm = report["arm"]
        results = ", ".join(f"{size}v{size} {verdict}" for size, verdict in arm["sizes"].items())
        lines.append(
            f"arm verdict: {arm['verdict']}"
            + (f" ({results})" if results else "")
            + (f"; missing sizes {arm['missing']}" if arm["missing"] else "")
            + " [a winner wins at 64v64 and loses at none of 1v1, 4v4, 16v16]"
        )
        if arm["close"]:
            lines.append("  a close call: settle it with a second seed, not more games")
    return "\n".join(lines) + "\n"


def rate(
    pool_directory: Path,
    objective,
    extra,
    sizes,
    *,
    budgets: dict[int, int] | None = None,
    envs: int | None = None,
    roster_limit: int = ROSTER_LIMIT,
    lot: int = LOT,
    dry_run: bool = False,
    device=None,
    seed: int = 0,
    log=None,
) -> dict:
    """Runs (or, with `dry_run`, plans and describes) the objective at each size; returns the
    report."""
    log = log or (lambda line: print(line, file=sys.stderr, flush=True))
    game = game_config()
    budgets = budgets or {}
    evaluator = None
    entries = []
    fit_ids = {}
    for size in sizes:
        pool = Pool.read(pool_directory, game)
        agents = Agents(pool_directory, pool, extra)
        planner = SizePlanner(
            pool, size, objective, agents, lot=lot, roster_limit=roster_limit,
            budget=budgets.get(size, budget_for(size)),
        )  # fmt: skip
        size_envs = envs or envs_for(size)
        if dry_run:
            for line in describe(planner, size_envs):
                print(line, flush=True)
            entries.append(size_entry(planner))
            fit_ids[size] = planner.state.result.id
            continue
        from lean.eval import Evaluator, Store

        store = Store(pool_directory / store_name(size, size))
        if evaluator is None:
            evaluator = Evaluator(
                store, game, device=device, envs=size_envs, minimum_envs=size_envs, seed=seed
            )
        evaluator.store, evaluator.envs, evaluator.minimum_envs = store, size_envs, size_envs
        run = run_size(planner, evaluator, envs=size_envs, log=log)
        store.connection.close()
        entry = size_entry(planner, run)
        entries.append(entry)
        fit_ids[size] = planner.state.result.id
        log(text_report(dict(generated_at="", pool="", fit_id="", sizes=[entry])).strip())
    report = dict(
        generated_at=datetime.now(UTC).isoformat(),
        pool=str(pool_directory),
        game_version=GAME_VERSION,
        inference_version=INFERENCE_VERSION,
        anchor=ANCHOR,
        fit_id=short_hash(ANCHOR, fit_ids),
        fit_ids=fit_ids,
        dry_run=dry_run,
        sizes=entries,
    )
    if isinstance(objective, ArmTest):
        report["arm_agents"] = list(objective.arm)
        report["decision"] = list(objective.decision)
        report["control_agents"] = list(objective.control)
        report["target_elo"] = {entry["size"]: entry["target_elo"] for entry in entries}
        report["arm"] = arm_verdict(
            {entry["size"]: (entry["verdict"], entry["gap"]) for entry in entries}
        )
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m lean.eval rate",
        description="Per-size Elo on the shared planner: an arm test or agents' ratings.",
    )
    parser.add_argument("pool", type=Path, help="directory of the store-*.sqlite files")
    parser.add_argument("agents", nargs="*", help="agents to rate to the target error")
    parser.add_argument("--all", action="store_true", help="rate every member of the pool")
    parser.add_argument("--arm", nargs="+", default=None, help="the arm's agents")
    parser.add_argument("--control", nargs="+", default=None, help="the control's agents")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument(
        "--target-elo", type=float, default=None,
        help="the standard error to reach in Elo, every size (default: the arm test's by size, "
        + ", ".join(f"{size}v{size} {target:g}" for size, target in ARM_TARGET_ELO.items())
        + f"; the leaderboard's {TARGET_ELO:g})",
    )  # fmt: skip
    parser.add_argument(
        "--target-scale",
        type=float,
        default=1.0,
        help="the arm test's targets by size times this (2: a coarse round, refined later)",
    )
    parser.add_argument(
        "--budget", action="append", default=[], metavar="SIZE=GAMES",
        help="new games at a size at most (defaults 6000 at 1 and 4, 3000 at 16, 2500 at 64)",
    )  # fmt: skip
    parser.add_argument("--envs", type=int, default=None, help="default by size")
    parser.add_argument("--roster", type=int, default=ROSTER_LIMIT, help="networks per call")
    parser.add_argument("--lot", type=int, default=LOT)
    parser.add_argument("--out", type=Path, default=None, help="directory of the report")
    parser.add_argument("--leaderboard", type=Path, default=None, help="default POOL/leaderboard")
    parser.add_argument("--dry-run", action="store_true", help="plan the first call only")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args(argv)
    if (arguments.arm is None) != (arguments.control is None):
        parser.error("--arm and --control go together")
    if arguments.arm is not None and (arguments.agents or arguments.all):
        parser.error("an arm test takes no other agents")
    if arguments.arm is None and not (arguments.agents or arguments.all):
        parser.error("name agents, --all, or --arm and --control")
    budgets = {}
    for text in arguments.budget:
        size, _, games = text.partition("=")
        budgets[int(size)] = int(games)
    try:
        if arguments.arm is not None:
            arm, arm_objects = identities(arguments.arm)
            control, control_objects = identities(arguments.control)
            decision = (
                decision_agent(arm, arm_objects),
                decision_agent(control, control_objects),
            )
            objective = ArmTest(
                arm, control, arguments.target_elo, decision, target_scale=arguments.target_scale
            )
            extra = arm_objects + control_objects
        else:
            members, extra = identities(arguments.agents)
            objective = Leaderboard(
                None if arguments.all else members,
                TARGET_ELO if arguments.target_elo is None else arguments.target_elo,
            )
        started = time.perf_counter()
        report = rate(
            arguments.pool, objective, extra, arguments.sizes, budgets=budgets,
            envs=arguments.envs, roster_limit=arguments.roster, lot=arguments.lot,
            dry_run=arguments.dry_run, device=arguments.device, seed=arguments.seed,
        )  # fmt: skip
    except ValueError as error:
        parser.error(str(error))
    report["seconds"] = round(time.perf_counter() - started, 1)
    text = text_report(report)
    print(text, end="", flush=True)
    if arguments.out is not None:
        write_atomic(arguments.out / "report.json", json.dumps(report, indent=2) + "\n")
        write_atomic(arguments.out / "report.txt", text)
    if not arguments.dry_run:
        publish(
            arguments.pool,
            sorted(set(SIZES) | set(arguments.sizes)),
            arguments.leaderboard or arguments.pool / "leaderboard",
            ANCHOR,
        )
        from lean.eval.arms import refresh_after_rating

        refresh_after_rating(arguments.pool)
