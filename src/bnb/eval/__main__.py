"""Evaluation from the command line, every game kept in one SQLite store.

    python -m bnb.eval play STORE AGENT AGENT [AGENT ...] [--sizes 4 4] [--against-first]
        --games N [--sobol NAME --count N]
    python -m bnb.eval report STORE AGENT AGENT [...] [--sizes 4 4] [--against-first]
    python -m bnb.eval elo STORE [--sizes 4 4] [--anchor AGENT]
    python -m bnb.eval styles STORE [AGENT ...] [--sizes 4 4]
    python -m bnb.eval sd-elo POOL_DIRECTORY [--pair A B] [--output FILE]
    python -m bnb.eval leaderboard POOL_DIRECTORY [--sizes 1 4 16 64] [--out DIR]
    python -m bnb.eval gap POOL_DIRECTORY AGENT AGENT --size N
    python -m bnb.eval rate POOL_DIRECTORY --arm AGENT [...] --control AGENT [...] [--sizes ...]
    python -m bnb.eval rate POOL_DIRECTORY (AGENT [AGENT ...] | --all) [--sizes ...] [--dry-run]
    python -m bnb.eval arms [--pool POOL_DIRECTORY] [--out FILE]
    python -m bnb.eval versions [--bump inference|game | --acknowledge] [--reason TEXT]
    python -m bnb.eval migrate STORE [--alias HASH ... | --register CHECKPOINT ...] [--apply]
    python -m bnb.eval identities STORE

AGENT: `yardstick` (the scripted agent's defaults), `scripted:FILE.json` (a JSON object of
parameter rows, the rest at their defaults), `net:CHECKPOINT[:live|ema|uniform]` (ema by
default; `:live,ema` gives both), `random` (a uniform action per ship and tick), or an agent
id already in the store. Pairings: every pair of the agents (round
robin), or each against the first (`--against-first`). `--sobol NAME --count N` adds the next
N points of the Sobol stream NAME (the persona box around the yardstick) as agents, each
against the first. Games are the default game (`GameConfig()`, the standard spawn), or with
`--settings FILE` (a bnb.train --settings file) its game section with the standard spawn,
changed by the game options on top; the stored games of the same conditions are reused. `styles`
prints each agent's style over its stored games (bnb.eval.style; the store's `styles` view).
`sd-elo` fits scale-dependent Elo to every game of the pool, a pair's matchup and break-even
size among its options (bnb.eval.sd_report).
`versions` shows the version numbers that tell stored games apart (src/bnb/eval/versions.py) or
records a change to them; `migrate` rewrites a store's ids from the earlier hash-derived ones
to them (dry run unless --apply; with --alias HASH, the network agents of that inference hash
become version 1 and their games are kept and re-pointed); `identities` lists each checkpoint's
identities in a store with their games. See src/bnb/eval/VERSIONS.md.
`leaderboard` fits each size's equal-size games over the whole pool (every store-*.sqlite in
the directory; the yardstick at 1000) and writes per size a table with its fit stamp; `gap`
prints A's rating minus B's at one size from one such fit, with its standard error
(bnb.eval.leaderboard). `rate` plays per-size Elo games on the shared planner (bnb.eval.planner)
with opponents from the whole pool: an arm test (the gap arm - control per size, stopped when
decided or measured; the arm verdict) or the named agents' (or every member's) ratings to the
target error; it writes each size's games to POOL/store-NvN.sqlite and publishes the
leaderboards at the end (bnb.eval.rate).
"""

import argparse
import dataclasses
import itertools
import json
import sys
import time

import torch

from bnb import game
from bnb.eval import (
    Evaluator,
    NetworkAgent,
    ScriptedAgent,
    Store,
)
from bnb.eval.store import RandomAgent, network_agents
from bnb.scripted import ScriptedConfig


def parse_agents(text: str, store: Store) -> list:
    """The agents of one argument: `net:CHECKPOINT:live,ema` gives one per weights
    (bnb.eval.store.network_agents)."""
    if text.startswith("net:"):
        return network_agents(text)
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
        agents = network_agents(text)
        if len(agents) != 1:
            raise SystemExit(f"{text!r} names {len(agents)} agents; give one weights kind")
        return agents[0]
    agent = store.agent(text)
    if agent is None:
        raise SystemExit(f"unknown agent {text!r}")
    return agent


def settings_game(path) -> game.GameConfig:
    """The games' config: a --settings file's game section on the default GameConfig with the
    standard spawn (training_spawn off), or the default without a file."""
    if path is None:
        return game.GameConfig()
    from bnb.train import read_settings, with_settings

    configured = with_settings(game.GameConfig(), read_settings(path)["game"])
    return dataclasses.replace(configured, training_spawn=False)


def name_of(agent) -> str:
    if isinstance(agent, NetworkAgent):
        return f"{agent.id} net {agent.checkpoint} ({agent.label})"
    if isinstance(agent, RandomAgent):
        return f"{agent.id} random"
    return f"{agent.id} scripted{' (yardstick)' if agent == ScriptedAgent.of() else ''}"


def main() -> None:
    if sys.argv[1:2] == ["sd-elo"]:
        from bnb.eval import sd_report

        return sd_report.main(sys.argv[2:])
    if sys.argv[1:2] == ["rate"]:
        from bnb.eval import rate

        return rate.main(sys.argv[2:])
    if sys.argv[1:2] in (["leaderboard"], ["gap"]):
        from bnb.eval import leaderboard

        return leaderboard.main(sys.argv[1:])
    if sys.argv[1:2] == ["arms"]:
        from bnb.eval import arms

        return arms.main(sys.argv[2:])
    if sys.argv[1:2] == ["versions"]:
        from bnb.eval import versions

        return versions.main(sys.argv[2:])
    if sys.argv[1:2] == ["migrate"]:
        from bnb.eval import migrate

        return migrate.main(sys.argv[2:])
    if sys.argv[1:2] == ["identities"]:
        from bnb.eval import migrate

        return migrate.identities_main(sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("play", "report", "elo", "styles"))
    parser.add_argument("store")
    parser.add_argument("agents", nargs="*")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=None,
        help="seat A's and seat B's ships (default 4 4)",
    )
    parser.add_argument("--against-first", action="store_true")
    parser.add_argument("--games", type=int, default=None, help="play: games per pairing")
    parser.add_argument("--sobol", default=None)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--anchor", default=None)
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
            "a bnb.train --settings file: its game section is the games' config (with the "
            "standard spawn); the game flags apply on top"
        ),
    )
    arguments = parser.parse_args()
    if arguments.command == "play" and arguments.games is None:
        parser.error("play needs --games")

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
        evaluator.ensure([(a, b, sizes, arguments.games) for a, b, sizes in pairings])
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
