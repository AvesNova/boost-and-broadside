---
covers: [src/bnb/eval/store.py, src/bnb/eval/versions.py, src/bnb/eval/runner.py, src/bnb/eval/evaluator.py, src/bnb/eval/rating.py, src/bnb/eval/sd_elo.py, src/bnb/eval/leaderboard.py, src/bnb/eval/planner.py]
reviewed: 2026-12-23 03:19
---

# Evaluation

Evaluation answers one question: how strong is an agent? It plays agents against each
other in the game, keeps every game, and fits a rating to all of them. The work is split
into parts, all in `src/bnb/eval/`: a store of games, a runner that plays them, a rating
model, and a planner that chooses which games to play next.

## The store

A store is one SQLite file (`bnb.eval.Store`). Its main tables are these.

- **Agents.** An agent's id is a short hash of what it is. For a scripted agent that is
  its full parameter vector (`bnb.eval.ScriptedAgent`). For a network it is the hash of
  the checkpoint file, which weights of it play, and the inference version
  (`bnb.eval.NetworkAgent`). The same checkpoint file is therefore the same agent in
  every store, whatever path it has.
- **Conditions.** A conditions id is a hash of the game's config, the two team sizes and
  the game version (`bnb.eval.store.conditions_of`). Any change to a game setting makes
  new conditions. Removing one does too, even one that nobody uses: the stores' records then
  have to lose it as well, or their games stop counting without an error.
- **Games.** One row per game: the two agents, which team the first played, the
  conditions, the result, the length, the margin in surviving ships, and each side's style
  measures (`bnb.eval.style.MEASURES`).

Because games are kept by agent and conditions, a job never repeats work.
`bnb.eval.Evaluator.ensure` reads what the store holds for each pairing and plays only
the games that are missing, with the sides alternated so each agent plays both teams
equally.

## Versions

The integers in `src/bnb/eval/versions.py` say which stored games may be compared.

<!-- generated: version-files -->

The inference version is part of every network agent's id. The game version is part of
every conditions id. So games stored under one number are never mixed with games under
another: after a rule change, old games stay in the file and stop counting.

The numbers are raised by hand, when the behaviour they name changes. A test makes sure
the question is asked. `bnb.eval.versions.source_hash` hashes the bytes of the files in
the table, the recorded hashes sit beside the numbers, and
`src/bnb/eval/tests/test_versions.py::test_recorded_hashes_match_the_source` fails when they
differ. The command `python -m bnb.eval versions --bump KIND --reason TEXT` records a
change of behaviour and raises the number. With `--acknowledge` in place of `--bump` it
records a change to the source that alters no behaviour, and the number stays.

## The runner

`bnb.eval.play` plays a queue of games on many environments at once
(`src/bnb/eval/runner.py`). Every environment is a slot. When a slot's game ends it takes the
next game of the queue at once. At the cutoff no new game starts and every started game
plays to its end, so the results are those of a prefix of the queue, each game whole.

One queue can mix pairings: scripted against scripted, networks against scripted agents,
networks against each other. The scripted agent runs once per tick for every ship, with
each ship's parameters as a row of a table, so a new parameter vector is new data and not
a new compile. Each network runs once per tick on its own seats only, routed as the
training league routes its environments. A seat acts through
`bnb.model.agent.network_step`, the same agent tick training uses, and the game half is
`bnb.game.tick`.

With a refill callback the queue grows while the call runs: after each segment the
callback gets the finished games and returns more. That is what lets a planner choose
games from the results so far without stopping the runner.

## The rating model

The model is Bradley-Terry. Each agent has one rating `r`, the probability that A beats B
is the logistic function of `r_A - r_B`, and a draw counts as half a win. Ratings are
reported in Elo (`bnb.eval.rating.ELO_PER_NAT` per unit of `r`). The scripted yardstick
is the anchor, fixed at `bnb.eval.sd_elo.ANCHOR_ELO`.

Ratings are fitted per team size from a pool: every store file in one directory, read
together (`bnb.eval.sd_elo.Pool.read`). A game enters the pool when its conditions carry
the current game version and the stock game config, and each side is a scripted or random
agent or a network whose id carries the current inference version. Equal-size self-play
is left out.

`bnb.eval.leaderboard.fit_size` fits the games of one team size by maximum likelihood
(`bnb.eval.sd_elo.Fit.solve`). Some agents have no finite estimate, and the fit names
them instead of guessing:

- an agent that won or lost every game that would pin it down (its results are separated);
- an agent with no chain of games to the anchor.

Both are left out and listed as unratable with their game counts, and the rest is
refitted. The fit's covariance gives the gap between any two agents and its standard
error, so the correlated part of two ratings' errors cancels in a gap.

The same fitter has a second setting, scale-dependent Elo, where an agent's strength
varies with its team's size as a quadratic in the log of the size. A game's two teams each
enter at their own size, so this setting also reads games between unequal teams.

`bnb.eval.Evaluator.elo` is a smaller fit for one store and one pair of sizes
(`bnb.eval.rating.bradley_terry_fit`): the same model with a Gaussian prior about the
anchor, which keeps an unbeaten or unconnected agent finite.

## The planner

A rating job is told an objective, not a list of games (`src/bnb/eval/planner.py`).
`bnb.eval.planner.Leaderboard` wants every member's standard error below a target.
`bnb.eval.planner.ArmTest` wants the variance of one decision gap, an arm against a
control, below a target.

The planner works one team size at a time and in runner calls.

1. It reads the whole pool and fits the size.
2. It picks a roster: the agents being rated, the anchor, and for each rated agent the
   pool opponents that carry the most information about it. Agents rated near each other
   are the most informative per game.
3. It schedules games in lots of `bnb.eval.planner.LOT`, sides alternating. Each lot goes
   to the pairing whose expected Fisher information reduces the objective most. Games
   scheduled but not finished count as expected information.
4. After every segment the finished games go to the size's store. When the waiting games
   run low, the size is refitted, the stop rule is checked and the next lots are planned.

An agent the fit has not placed yet is seeded first, against its partners in the objective
and then against placed agents at a spread of ratings.

<!-- generated: planner-settings -->

[Lessons: rating](../lessons/evaluation.md#rating) records what the planner and the
per-size fit replaced.
