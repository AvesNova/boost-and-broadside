---
covers: [lean/eval/__main__.py, lean/eval/rate.py, lean/eval/leaderboard.py]
reviewed: 2026-12-21
---

# Rate agents

`python -m lean.eval` plays agents against each other and keeps every game in a SQLite
store, so a later command reuses the games already played. This page plays a few games into
one store, then rates agents over a pool of stores.

## Name an agent

An agent argument is one of:

- `yardstick`: the scripted agent at its defaults;
- `random`: a uniform action per ship and tick;
- `scripted:FILE.json`{.plain}: the scripted agent with the parameter rows of a JSON file;
- `net:CHECKPOINT`{.plain}, with an optional `:live`{.plain}, `:ema`{.plain} or
  `:uniform`{.plain} suffix: a checkpoint's weights (`lean.eval.store.network_agents`);
- an agent id already in the store.

## Play games into a store

<!-- runnable -->
```bash
games="$(mktemp -d)"
uv run --no-sync python -m lean.eval play "$games/store.sqlite" yardstick random \
    --games 2 --sizes 2 2 --envs 2 --device cpu
uv run --no-sync python -m lean.eval report "$games/store.sqlite" yardstick random \
    --sizes 2 2 --device cpu
uv run --no-sync python -m lean.eval elo "$games/store.sqlite" --sizes 2 2 --device cpu
```

- `play` plays every pair of the agents named (or each against the first with
  `--against-first`) until each pairing has `--games` games, then prints one line per
  pairing: the first agent's score, its error, wins, draws and losses, the game count and
  the two agents with their ids.
- `report` prints the same lines from the stored games and plays nothing.
- `elo` prints one line per agent in the store at those sizes: rating, error and agent.

`--sizes` is the ships of the first and the second side. A checkpoint against the yardstick
at the default sizes:

<!-- not-runnable: needs a trained checkpoint and a GPU; run here on the CPU with a smoke run's checkpoint -->
```bash
uv run --no-sync python -m lean.eval play STORE yardstick net:DIR/rl.pt:ema --games 512
uv run --no-sync python -m lean.eval report STORE yardstick net:DIR/rl.pt
```

The store commands share one set of flags:

<!-- generated: eval-flags -->

## Rate over a pool

A pool is a directory of files named `store-*.sqlite`{.plain}. `leaderboard` fits each
size's equal-size games over the whole pool and writes the tables; `rate` plays the games
a rating needs and publishes the leaderboards at the end; `gap` prints one agent's rating
minus another's at one size.

<!-- runnable -->
```bash
pool="$(mktemp -d)"
uv run --no-sync python -m lean.eval play "$pool/store-2v2.sqlite" yardstick random \
    --games 2 --sizes 2 2 --envs 2 --device cpu
uv run --no-sync python -m lean.eval leaderboard "$pool" --sizes 2
uv run --no-sync python -m lean.eval rate "$pool" random --sizes 2 --device cpu --dry-run
ls "$pool" "$pool/leaderboard"
```

What to check:

- `leaderboard` prints per size a line with the fit's id, its status and the game count,
  then the table. It writes, in `leaderboard/`{.plain} under the pool unless `--out` names
  another directory, a CSV and a JSON file per size and `stamp.json`{.plain}.
- A member without a finite estimate is listed as unratable with its game count. Two games
  are too few for a fit: when one side wins both, the status is `anchor_without_games` and
  both members are unratable.
- `rate --dry-run` prints the plan of the first call and plays nothing. Without
  `--dry-run`, each size's games go to the pool's store for that size, the leaderboards are
  written again at the end, and `--out` names a directory for `report.txt`{.plain} and
  `report.json`{.plain}.

The rating jobs on a real pool:

<!-- not-runnable: needs a GPU, a pool of rated agents and hours; run here with --dry-run and --help only -->
```bash
uv run --no-sync python -m lean.eval rate POOL net:DIR/rl.pt:live,ema --sizes 1 4 16 64
uv run --no-sync python -m lean.eval rate POOL --arm net:A.pt:ema,live --control net:B.pt:ema,live
uv run --no-sync python -m lean.eval gap POOL net:DIR/rl.pt:live net:OTHER/rl.pt --size 64
```

The first rates the named agents to the target error; the second is an arm test, which
stops a size when the gap between the arm and the control is decided or measured
(`lean.eval.rate`). `rate`'s flags:

<!-- generated: rate-flags -->

`leaderboard` and `gap`:

<!-- generated: leaderboard-flags -->

The store commands `styles`, `crossover`, `ladder` and `ratio`, and the commands
`sd-elo`{.plain}, `arms`, `versions`, `migrate` and `identities`, are described in the
docstring of `lean.eval.__main__`{.nolink}, which `python -m lean.eval --help` prints.
