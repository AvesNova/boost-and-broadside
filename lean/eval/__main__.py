"""Evaluation from the command line, every game kept in one SQLite store.

    python -m lean.eval play STORE AGENT AGENT [AGENT ...] [--sizes 4 4] [--against-first]
        (--games N | --target-error 0.02 [--budget N]) [--sobol NAME --count N]
    python -m lean.eval report STORE AGENT AGENT [...] [--sizes 4 4] [--against-first]
    python -m lean.eval elo STORE [--sizes 4 4] [--anchor AGENT]
    python -m lean.eval styles STORE [AGENT ...] [--sizes 4 4]
    python -m lean.eval crossover STORE DIR/rl.pt [--weights ema] [--sizes 4 8] [--games 64]
    python -m lean.eval ladder STORE AGENT [AGENT ...] [--sizes 1 4 16 64] [--target-elo 30]
        [--budget N] [--out DIR]
    python -m lean.eval ratio STORE AGENT AGENT
    python -m lean.eval sd-elo {fit,collect,validate} POOL_DIRECTORY
    python -m lean.eval leaderboard POOL_DIRECTORY [--sizes 1 4 16 64] [--out DIR]
    python -m lean.eval gap POOL_DIRECTORY AGENT AGENT --size N
    python -m lean.eval rate POOL_DIRECTORY --arm AGENT [...] --control AGENT [...] [--sizes ...]
    python -m lean.eval rate POOL_DIRECTORY (AGENT [AGENT ...] | --all) [--sizes ...] [--dry-run]
    python -m lean.eval arms [--pool POOL_DIRECTORY] [--out FILE]
    python -m lean.eval versions [--bump inference|game | --acknowledge] [--reason TEXT]
    python -m lean.eval migrate STORE [--alias HASH ... | --register CHECKPOINT ...] [--apply]
    python -m lean.eval identities STORE

AGENT: `yardstick` (the scripted agent's defaults), `scripted:FILE.json` (a JSON object of
parameter rows, the rest at their defaults), `net:CHECKPOINT[:live|ema|uniform]` (ema by
default; `:live,ema` gives both), `random` (a uniform action per ship and tick), or an agent
id already in the store. Pairings: every pair of the agents (round
robin), or each against the first (`--against-first`). `--sobol NAME --count N` adds the next
N points of the Sobol stream NAME (the persona box around the yardstick) as agents, each
against the first. Games are the core game (`GameConfig()`, the standard spawn), or with
`--settings FILE` (a lean.train --settings file) its game section with the standard spawn,
changed by the game options on top; the stored games of the same conditions are reused. `styles`
prints each agent's style over its stored games (lean.eval.style; the store's `styles` view).
`ladder` rates the agents on one ladder per team size (n against n for each of --sizes;
lean.eval.ladder): the anchor (--anchor; default the yardstick) at 1000, games chosen by
expected information until every standard error is within --target-elo Elo; prints each table
and writes DIR/ladder-NvN.csv.
`ratio` fits A's score against ln(B's ships / A's ships) over every stored size pairing of
A against B (the crossover's matches among them) and prints the break-even ratio (B's ships
per ship of A) with its 95% interval.
`versions` shows the version numbers that tell stored games apart (lean/eval/versions.py) or
records a change to them; `migrate` rewrites a store's ids from the earlier hash-derived ones
to them (dry run unless --apply; with --alias HASH, the network agents of that inference hash
become version 1 and their games are kept and re-pointed); `identities` lists each checkpoint's
identities in a store with their games. See lean/eval/VERSIONS.md.
`leaderboard` fits each size's equal-size games over the whole pool (every store-*.sqlite in
the directory; the yardstick at 1000) and writes per size a table with its fit stamp; `gap`
prints A's rating minus B's at one size from one such fit, with its standard error
(lean.eval.leaderboard). `rate` plays per-size Elo games on the shared planner (lean.eval.planner)
with opponents from the whole pool: an arm test (the gap arm - control per size, stopped when
decided or measured; the arm verdict) or the named agents' (or every member's) ratings to the
target error; it writes each size's games to POOL/store-NvN.sqlite and publishes the
leaderboards at the end (lean.eval.rate).
"""

import argparse
import dataclasses
import itertools
import json
import sys
import time

import torch

from lean import game
from lean.eval import (
    Evaluator,
    NetworkAgent,
    ScriptedAgent,
    Store,
    crossover,
    evaluator_round,
    games_for,
)
from lean.eval.ladder import Ladder, format_table, write_table
from lean.eval.rating import break_even
from lean.eval.store import RandomAgent
from lean.scripted import ScriptedConfig


def parse_agents(text: str, store: Store) -> list:
    """The agents of one argument: `net:CHECKPOINT:live,ema` gives one per weights."""
    if text.startswith("net:"):
        path, _, weights = text.removeprefix("net:").partition(":")
        return [NetworkAgent(path, name) for name in (weights or "ema").split(",")]
    return [parse_agent(text, store)]


def parse_agent(text: str, store: Store):
    if text == "yardstick":
        return ScriptedAgent.of()
    if text == "random":
        return RandomAgent()
    if text.startswith("scripted:"):
        with open(text.removeprefix("scripted:")) as file:
            return ScriptedAgent.of(ScriptedConfig().replace(**json.load(file)))
    if text.startswith("net:"):
        path, _, weights = text.removeprefix("net:").partition(":")
        return NetworkAgent(path, weights or "ema")
    agent = store.agent(text)
    if agent is None:
        raise SystemExit(f"unknown agent {text!r}")
    return agent


def settings_game(path) -> game.GameConfig:
    """The games' config: a --settings file's game section on the default GameConfig with the
    standard spawn (training_spawn off), or the default without a file."""
    if path is None:
        return game.GameConfig()
    from lean.train import read_settings, with_settings

    configured = with_settings(game.GameConfig(), read_settings(path)["game"])
    return dataclasses.replace(configured, training_spawn=False)


def name_of(agent) -> str:
    if isinstance(agent, NetworkAgent):
        return f"{agent.id} net {agent.checkpoint} ({agent.weights})"
    if isinstance(agent, RandomAgent):
        return f"{agent.id} random"
    return f"{agent.id} scripted{' (yardstick)' if agent == ScriptedAgent.of() else ''}"


def main() -> None:
    if sys.argv[1:2] == ["sd-elo"]:
        from lean.eval import sd_cli

        return sd_cli.main(sys.argv[2:])
    if sys.argv[1:2] == ["rate"]:
        from lean.eval import rate

        return rate.main(sys.argv[2:])
    if sys.argv[1:2] in (["leaderboard"], ["gap"]):
        from lean.eval import leaderboard

        return leaderboard.main(sys.argv[1:])
    if sys.argv[1:2] == ["arms"]:
        from lean.eval import arms

        return arms.main(sys.argv[2:])
    if sys.argv[1:2] == ["versions"]:
        from lean.eval import versions

        return versions.main(sys.argv[2:])
    if sys.argv[1:2] == ["migrate"]:
        from lean.eval import migrate

        return migrate.main(sys.argv[2:])
    if sys.argv[1:2] == ["identities"]:
        from lean.eval import migrate

        return migrate.identities_main(sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command", choices=("play", "report", "elo", "styles", "crossover", "ladder", "ratio")
    )
    parser.add_argument("store")
    parser.add_argument("agents", nargs="*")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "seat A's and seat B's ships (play, report, elo; default 4 4); "
            "network sizes (crossover; default 4)"
        ),
    )
    parser.add_argument("--against-first", action="store_true")
    parser.add_argument(
        "--games",
        type=int,
        default=None,
        help="games per pairing (crossover: per match, 0 for v1's)",
    )
    parser.add_argument("--target-error", type=float, default=None)
    parser.add_argument(
        "--target-elo", type=float, default=30.0, help="ladder: each member's standard error"
    )
    parser.add_argument("--lot", type=int, default=8, help="ladder: games per planned step")
    parser.add_argument("--out", default=None, help="ladder: directory of the CSV tables")
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--sobol", default=None)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--anchor", default=None)
    parser.add_argument("--weights", choices=("ema", "uniform", "live"), default="ema")
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument(
        "--minimum-envs",
        type=int,
        default=None,
        help="fewest environments a runner call takes (default Evaluator's)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="cutoff per runner call: no game starts after it",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--zone-shrink-speed", type=float, default=None)
    parser.add_argument("--arena-radius", type=float, default=None)
    parser.add_argument("--spawn", choices=("mixed", "sides"), default=None)
    parser.add_argument(
        "--fields",
        type=int,
        default=None,
        help="exactly this many fields in every game (default: the training game's range)",
    )
    parser.add_argument("--no-fog", action="store_true")
    parser.add_argument(
        "--settings",
        default=None,
        help=(
            "a lean.train --settings file: its game section is the games' config (with the "
            "standard spawn); the game flags apply on top"
        ),
    )
    arguments = parser.parse_args()

    changes = {
        name: value
        for name, value in (
            ("zone_shrink_speed", arguments.zone_shrink_speed),
            ("arena_radius", arguments.arena_radius),
            ("spawn", arguments.spawn),
            ("field_count", arguments.fields),
            ("field_count_minimum", arguments.fields),
        )
        if value is not None
    }
    if arguments.no_fog:
        changes["fog"] = False
    game_config = dataclasses.replace(settings_game(arguments.settings), **changes)
    store = Store(arguments.store)
    started = time.perf_counter()

    def progress(games, busy, seconds):
        print(
            f"  {games} games started, {busy} playing, {seconds:.0f} s", file=sys.stderr, flush=True
        )

    evaluator = Evaluator(
        store,
        game_config,
        device=arguments.device,
        envs=arguments.envs,
        **({} if arguments.minimum_envs is None else {"minimum_envs": arguments.minimum_envs}),
        seed=arguments.seed,
        seconds=arguments.seconds,
        progress=progress,
    )

    if arguments.command == "crossover":
        network = NetworkAgent(arguments.agents[0], arguments.weights)
        games = games_for if arguments.games == 0 else (arguments.games or 64)
        report = crossover(evaluator_round(evaluator, network), arguments.sizes or [4], games)
        for size, entry in report["sizes"].items():
            matches = " ".join(
                f"{scripted}:{match['score']:g}/{match['games']}"
                for scripted, match in entry["matches"].items()
            )
            print(
                f"crossover {size}: beats_up_to {entry['beats_up_to']} ratio {entry['ratio']:.2f} "
                f"(rounds {report['rounds']}; score by scripted size {matches})"
            )
        return

    if arguments.command == "ladder":
        members = [agent for text in arguments.agents for agent in parse_agents(text, store)]

        def log(line):
            print(f"  {line}", file=sys.stderr, flush=True)

        anchor = parse_agent(arguments.anchor, store) if arguments.anchor else None
        for size in arguments.sizes or [4]:
            ladder = Ladder(
                evaluator, members, size, anchor=anchor, target_elo=arguments.target_elo,
                lot=arguments.lot, log=log,
            )  # fmt: skip
            size_started = time.perf_counter()
            rows = ladder.run(budget=arguments.budget, seconds=arguments.seconds)
            print(format_table(size, rows))
            print(
                f"{size}v{size}: {ladder.played} games played ({ladder.stored} stored before), "
                f"{time.perf_counter() - size_started:.0f} s",
                flush=True,
            )
            if arguments.out:
                write_table(f"{arguments.out}/ladder-{size}v{size}.csv", size, rows)
        return

    if arguments.command == "ratio":
        agent_a, agent_b = (parse_agent(text, store) for text in arguments.agents[:2])
        rows = []
        for sizes in store.sizes_played(game_config):
            counts = evaluator.counts(agent_a, agent_b, sizes)
            if counts["games"]:
                score = counts["wins"] + 0.5 * counts["draws"]
                rows.append((sizes[0], sizes[1], counts["games"], score))
                print(f"{sizes[0]} against {sizes[1]}: {score:g}/{counts['games']}")
        if len({row[1] / row[0] for row in rows}) < 2:
            raise SystemExit("the break-even needs games at two ratios at least")
        fit = break_even(rows)
        if fit["ratio"] is None:
            print(f"no falling slope (slope {fit['slope']:.3f})")
        else:
            print(
                f"break-even {fit['ratio']:.3f} (95% {fit['low']:.3f} .. {fit['high']:.3f}) "
                f"ships of B per ship of A; slope {fit['slope']:.3f}, {fit['games']:.0f} games"
            )
        return

    sizes = tuple(arguments.sizes or (4, 4))
    if arguments.command == "elo":
        anchor = parse_agent(arguments.anchor, store) if arguments.anchor else None
        for identity, rating, error in evaluator.elo(sizes, anchor):
            print(f"{rating:8.1f} +- {error:5.1f}  {name_of(store.agent(identity))}")
        return

    agents = [agent for text in arguments.agents for agent in parse_agents(text, store)]
    if arguments.command == "styles":
        conditions, mirrored = evaluator.conditions(sizes)
        rows = store.styles(
            conditions, [agent.id for agent in agents] if agents else None, mirrored
        )
        print(
            "games  ship-min  turning  two-circle  store  speed  shots/min  hits  bullet/min  "
            "collision/min  tail  hit-range  climb  dive  agent"
        )
        for row in rows:

            def number(name, digits=3):
                return "-" if row[name] is None else f"{row[name]:.{digits}f}"

            print(
                f"{row['games']:5d}  {row['minutes']:8.0f}  {number('turning'):>7}  "
                f"{number('two_circle'):>10}  "
                f"{number('store'):>5}  {number('speed'):>5}  {number('shots', 2):>9}  "
                f"{row['hits'] or 0:4.0f}  "
                f"{(row['bullet_hits'] or 0) / row['minutes']:10.2f}  "
                f"{(row['collision_hits'] or 0) / row['minutes']:13.3f}  "
                f"{number('tail_share', 2):>4}  "
                f"{number('hit_range'):>9}  {number('climb'):>5}  {number('dive'):>5}  "
                f"{name_of(store.agent(row['agent']))}"
            )
        return
    pairs = (
        [(agents[0], agent) for agent in agents[1:]]
        if arguments.against_first
        else list(itertools.combinations(agents, 2))
    )
    if arguments.sobol:
        candidates = evaluator.sobol_candidates(
            arguments.sobol, arguments.count, seed=arguments.seed
        )
        pairs += [
            (agents[0] if agents else ScriptedAgent.of(), candidate) for candidate in candidates
        ]
    pairings = [(a, b, sizes) for a, b in pairs]
    if arguments.command == "play":
        if arguments.games is not None:
            evaluator.ensure([(a, b, sizes, arguments.games) for a, b, sizes in pairings])
        else:
            evaluator.adaptive(
                pairings, target_error=arguments.target_error, budget=arguments.budget
            )
    for (a, b, _), row in zip(pairings, evaluator.report(pairings), strict=True):
        print(
            f"{row['score']:.3f} +- {row['error']:.3f} "
            f"({row['wins']}-{row['draws']}-{row['losses']} of "
            f"{row['games']})  {name_of(a)}  vs  {name_of(b)}"
        )
    if arguments.command == "play":
        print(f"{time.perf_counter() - started:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
