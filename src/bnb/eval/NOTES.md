# src/bnb/eval

Evaluation: play agents against each other in the default game, keep every game in one SQLite
store, rate with Bradley-Terry Elo, and run v1's crossover (how many scripted ships a network
beats). Decisions: `docs/rewrite/core-decisions.md` ("Evaluation runner and scripted search");
judgement calls: `docs/rewrite/morning-notes.md` ("V"); history: `docs/rewrite/core-worklog.md`.

## Entry points

    python -m bnb.eval play STORE yardstick net:DIR/rl.pt:ema --games 512
    python -m bnb.eval play STORE yardstick --sobol screen --count 256 --games 64
    python -m bnb.eval play STORE A B C --target-error 0.02 --budget 100000
    python -m bnb.eval report STORE yardstick net:DIR/rl.pt
    python -m bnb.eval elo STORE --sizes 4 4
    python -m bnb.eval crossover STORE DIR/rl.pt --sizes 4 8 --games 64
    python -m bnb.eval ladder STORE random yardstick net:DIR/rl.pt:live,ema \
        net:DIR/checkpoints/rl_*.pt --sizes 1 4 16 64 --target-elo 30 --out DIR/ladder
    python -m bnb.eval ratio STORE net:DIR/rl.pt yardstick
    python -m bnb.eval leaderboard POOL_DIR [--sizes 1 4 16 64] [--out DIR]
    python -m bnb.eval gap POOL_DIR net:DIR/rl.pt:live net:OTHER/rl.pt --size 64
    python -m bnb.eval rate POOL_DIR --arm net:A.pt:ema,live --control net:B.pt:ema,live
    python -m bnb.eval arms [--pool POOL_DIR] [--out FILE]

Agents: `yardstick`, `scripted:FILE.json` (parameter rows over the defaults),
`net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES][:aggression=A][:levels=W1/W2/...]` (ema by default; `:live,ema` gives
both; `store.network_agents`), `random` (a uniform joint action per ship and tick), or an agent
id in the store. `nearest=3,4` runs the checkpoint with bnb.model's `ship_attention_nearest`
(3, 4) in place of its own config (each ship attends itself and its 3 nearest living allies and
4 nearest living enemies; src/bnb/model/NOTES.md "Nearest-ship attention"): a different agent with
its own id. Its policy is another architecture to the runner (its own `seat_moves` graph, once
for every masked checkpoint of one config). `aggression=A` (A > 0, 1 by default) plays a network
trained with the aggression dial (src/bnb/learn/NOTES.md "Five reward levels and the aggression
dial"; `ModelConfig.aggression_input`) with every ship of its team at the dial A: the policy's
`log_aggression` buffer holds ln A and fills every own-team row's input (evaluation observations carry
no dial column). A = 1 is the agent without the option (the same id, the same games); any
other A is a different agent with its own id. A network trained without the dial plays only at
1: another A raises ValueError when the evaluator loads it (the spec itself parses without
reading the checkpoint). `levels=W1/.../WK` (each W > 0) plays a network trained with weights
per level (`LearnConfig.aggression_mode` "levels", `ModelConfig.aggression_level_inputs` K) with
every ship of its team at those weights, in `aggression_varied_levels` order (damage_dealt,
damage_taken, kill, death, outcome by default; the training draws have geometric mean 1, the
spec is used as given): the buffer holds the K ln W. All 1 (or no option) is the agent without
it; a count other than K raises ValueError at load; `aggression=` and `levels=` exclude each
other. Game options
(`--zone-shrink-speed`, `--arena-radius`, `--spawn`, `--fields`, `--no-fog`) change the conditions
(`--fields N`: exactly N fields in every game; without it the training game's range of
counts); evaluation always uses the standard spawn. In Python: `Evaluator(Store(path), GameConfig())`,
then `ensure([(a, b, (4, 4), games)])`, `adaptive(pairings, target_error=0.02)`, `report`, `elo`.

## The pool and per-size Elo

The pool is every `store-*.sqlite` in one directory (`data/ratings`: the four size stores and
`store-sd-elo`), read together by `sd_elo.Pool.read`, the one reader every rating uses. A game
counts when its conditions carry the current `GAME_VERSION` and the stock game config, and
each side is a network whose id carries the current `INFERENCE_VERSION` or a scripted or
random agent (those carry no inference version and qualify by the conditions alone).
Equal-size self-play is left out. `Pool.kinds` gives every compatible agent's kind; the files
are opened read-only.

Per-size Elo at n uses the pool's n-vs-n games only (unequal sizes never enter it): one plain
Bradley-Terry fit on the SD-Elo fitter (`Fit.solve(counts, anchor, slopes=False)`: the same
sparse design, Newton solver, separation check and covariance, with one rating per member and
no size terms). The scripted yardstick (`ScriptedAgent.of()`, id `39c733a66dd0`) is 1000 Elo,
400 Elo per factor 10 in the odds, a draw half a win. A member with no finite estimate is left
out and listed as unratable with its game count: one the separation check finds (it swept or
lost every game that pins it), or one in a part of the game graph with no path to the anchor
(the fit drops them and refits). A size where the anchor has no games lists every member
unratable (`anchor_without_games`), as does one where every game of the anchor is left out
with a separated member (a new size's first games, all won or all lost against the anchor):
the planner keeps seeding until a fit exists. Any gap A - B and its standard error come from the one
fit's covariance, so correlated errors of the two ratings cancel.

`leaderboard POOL_DIR` fits each size (default 1, 4, 16, 64) over everything eligible and
writes `leaderboard-NvN.csv` (stamp lines starting with `#`, then size, agent id, name
(checkpoint path and weights, `scripted (yardstick)`, `scripted` or `random`), kind, rating,
error, games, unratable), `leaderboard-NvN.json` (stamp and rows) and `stamp.json` (default
`POOL_DIR/leaderboard`). The stamp: time, game and inference versions, anchor, the stores'
game counts and, per size, the fit id, status, eligible games, games fitted, rated and
unratable members. The fit id is a hash of the model, size, anchor and counts fitted, so the
same pool gives the same id. `gap POOL_DIR A B --size N` refits that size and prints A - B
with its standard error, 95% interval and the fit id, which matches the table's when no game
was added since. Agents: `net:CHECKPOINT[:live|ema|uniform]` (resolved to the store id from
the file's hash), `yardstick`, `random` or an id. On the 1.03M-game pool the four sizes fit
in about 3 s together.

## Rating jobs: the planner and `rate`

`python -m bnb.eval rate POOL_DIR ...` replaces `data/ratings/rate.sh` and its fixed rungs.
Every size's games come from one planner (`planner.py`) that reads the whole pool:

    python -m bnb.eval rate POOL_DIR --arm net:ARM.pt:ema,live --control net:CONTROL.pt:ema,live \
        [--sizes 1 4 16 64] [--target-elo SE | --target-scale 2] [--budget 64=2500 ...] [--envs N] [--roster 8] \
        [--out DIR] [--dry-run]
    python -m bnb.eval rate POOL_DIR net:DIR/rl.pt:live,ema [--sizes 1 4 16 64]
    python -m bnb.eval rate POOL_DIR --all --sizes 4

The planner, per size and runner call: the bucket is the size (n-vs-n games only); the roster
is the agents being rated, the anchor (the yardstick, always in) and each rated agent's most
informative pool opponents in turn, up to `--roster` networks (default 8; scripted and random
agents need no load); the games are lots of 8 (sides alternating), each to the pairing whose
expected Fisher information (lot x p (1 - p) at the fitted ratings) most reduces the objective,
the covariance updated after each lot (rank one, `rating.plan_contrasts`, of which the
ladder's `plan_pairings` is the one-contrast-per-member case) with the games scheduled but not
finished counted as expected information. Finished games go to the size's store after every
segment and into the in-memory pool; when the waiting games run low (a quarter of the
environments) the size is refitted from the whole pool (`leaderboard.fit_size`, the same fit
the leaderboards publish, about 0.01 s per size on the 1.03M-game pool), the stop rule is
checked and the next lots planned. A call stops scheduling and drains when the objective is
met, the cap is spent, or (after a call's width of games) the best pairing inside its roster
gains less than half the best in the pool; then the next call takes a fresh roster.

Opponents: for each agent being rated, every agent the size's fit rates (and that can be
played: a stored checkpoint path that exists and still hashes to its id, a stored scripted
agent, the random agent) is a candidate, ranked by the objective's gain from one lot against
it under the current fit. Near-rated agents carry the most information per game, so the top
of the list is in practice the 2-3 nearest-rated agents above and below. The anchor is always
in the roster, so every rating stays tied to it. An agent the fit has not placed (no games at
the size, or unratable) is seeded, two lots waiting per pairing at most, until a refit places
it: first against its partners in the objective (the arm test: its counterpart on the other
side), then by its record at the size so far: having won every game, against the
`SEEDING_LEVELS` (4) strongest placed agents above the strongest it has beaten (none above:
its partners only), never again the agents it swept; having lost every game, the weakest below
the weakest it lost to; with no games or a mixed record, the anchor and the agents nearest to
`SEEDING_LEVELS` ratings spread evenly over the rated range. The seeding opponents of the
agents the objective needs placed (the arm test: the decision pair) take roster places first,
before the other named agents (a roster of named agents alone could otherwise lock an unplaced
agent's upward opponents out for the whole size: job 044's two 1v1 agents stayed at 16 games):
each such agent joins only with room for one of its seeding opponents, their opponents join in
turn, and one left out waits for a later call. A call ends for a fresh roster as soon as their
seeding moves to an agent outside it or a waiting agent would join.
After `UNPLACED_GAMES` (512) new games of an agent at a size its seeding stops, and a size
whose objective needs it placed stops with `unplaced (AGENT after N new games, ...: won every
game | lost every game | ...)` instead of spending the cap. Games involving an unplaced agent
keep the larger side at most `SEEDING_RATIO` times the smaller (`planner.size_allowed`; always
true for the equal sizes played here).

Every call writes its roster's agents rows to the size's store before its games: the pool
reads only games whose agents have a row. (Until 2026-12-09 `rate` did not, so the games of
agents new to a store were dropped at the next read; `python -m bnb.eval migrate STORE
--register CHECKPOINT ... [--apply]` writes the missing rows from the checkpoints.)

Objectives (the only per-use piece): `ArmTest` (the variance of the decision gap above the
target, nothing else: games that only improve a rating's link to the yardstick are not part of
it; the yardstick stays in the roster by rule and seeding still uses it) and
`Leaderboard` (each named member's, or with `--all` every member's, variance above the target).
When the expected information already reaches the targets, free slots go by the reduction of
the objective's total variance. The objective's pairs (the arm test: arm[i] against
control[i] by position and the decision pair) get `PAIR_GAMES` (32) direct games per size at
least, stored games counted, placed or not. Caps (`--budget SIZE=GAMES`, new games scheduled; stored
games count towards the objective, not the cap): 6,000 at 1v1 and 4v4, 3,000 at 16v16, 2,500
at 64v64. Environments: 2,048 below 16v16, 1,024 below 32v32, 512 from there (`--envs`
sets all sizes). The live and averaged weights of one checkpoint are two agents.

The arm test: `--arm` and `--control` take one agent or several (both weights of a checkpoint
typically). The decision gap is ema(arm) - ema(control), as the averaged agent is the product
(one weights kind given for a side: that one), with its standard error from the fit's
covariance (correlated errors cancel). Live - live (arm[i] - control[i] by position) and the
mean of each side are reported alongside and do not decide; the live agents are loaded and
seeded, and the roster's opponents are ranked for the decision pair. After every refill a
size stops when the decision gap's 99% interval (2.58 standard errors) excludes 0
(`decisive`: |gap| > 2.58 SE) or its standard error is within the size's target
(`precision`), or the cap is spent (`cap`). The targets (`planner.ARM_TARGET_ELO`: 1v1 7,
4v4 12, 16v16 30, 64v64 50 Elo) are about the 25th percentile of the measured |gap| at each
size divided by 2.58, so a gap of that size is decided; a single target of 50 stopped 1v1 and
4v4 at +-45 after the opening (the controls' thousands of stored games), an interval of +-125
that measured nothing. `--target-elo` sets one target for every size; the leaderboard's
default stays 50. `--target-scale` multiplies the by-size targets: rating is coarse first
(scale 2, about a quarter of the games: 1v1 14, 4v4 24, 16v16 60, 64v64 100), then a run at
scale 1 or finer refines only the pairs whose result decides something; the stored games
carry over, so the rounds cost no more than going straight to the finer target. These are the author's and coordinator's clarifications of the
Decided rule (2026-12-09). Verdict per size: `win` (interval above 0),
`loss` (below) or `level` (covers 0). Arm verdict: a winner wins at 64v64 and loses at none
of 1v1, 4v4 and 16v16; it is flagged a close call when 64v64 is level or a winner is level
and behind at a guard size, to be settled by a second seed rather than more games.
The report (`--out DIR`: `report.json`, `report.txt`): per size the fit id and status, the
gap +- SE, the 99% interval, the verdict, games played, the stop reason, runner calls, and
each rated agent's rating; the arm verdict; the combined fit id (the leaderboard stamp's
formula). At the end the leaderboards of every size are published again
(`POOL_DIR/leaderboard`, or `--leaderboard DIR`).

Store rule: equal-size games go to `store-NvN.sqlite` in the pool directory (created when
missing), others to `store-sd-elo.sqlite` (`planner.store_name`); every file is read together
as the pool.

`--dry-run` reads the pool read-only, fits each size and prints, without playing or writing:
the gap and whether the stop rule is already met, each rated agent's ranked opponents (rating,
difference, expected score, gain in Elo squared per lot, whether in the roster), the roster
and the first call's planned games per pairing with their expected information, and the gap's
expected error after them.

The queue's replacement for `rate.sh OUT "1 4 16 64" net:ARM:ema,live net:CONTROL:ema,live`
(from the v2 checkout, under the GPU lock, in bnb.slice):

    mkdir -p ../data/ratings/OUT
    .venv/bin/python -m bnb.eval rate ../data/ratings \
        --arm net:$RUNS/ARM/checkpoints/rl_X.pt:ema,live \
        --control net:$RUNS/CONTROL/checkpoints/rl_X.pt:ema,live \
        --sizes 1 4 16 64 --out ../data/ratings/OUT > ../data/ratings/OUT/rate.log 2>&1

`TARGET` becomes `--target-elo`, `BUDGET_N` becomes `--budget N=GAMES`, `ENVS_LARGE` becomes
`--envs` (for all the sizes of the call). A single agent's ratings (rate.sh with one agent):
`rate ../data/ratings net:DIR/rl.pt:ema,live --sizes 1 4 16 64 --out ../data/ratings/OUT`.

## Full-store SD-Elo

Use the project's `tools` extra for SD-Elo. Run from the project root with
`OPENBLAS_NUM_THREADS=1` to keep the small matrix operations on one BLAS thread.

```bash
python -m bnb.eval sd-elo fit ../data/ratings --output /tmp/sd-elo-fit.json
python -m bnb.eval sd-elo fit ../data/ratings --pair A B --sizes 10 22 \
    --crossover-size 32 --surface --output /tmp/sd-elo-matchup.json
python -m bnb.eval sd-elo collect ../data/ratings --batches 8
python -m bnb.eval sd-elo collect ../data/ratings --strategy crossover --batches 8
python -m bnb.eval sd-elo validate ../data/ratings
```

`A` and `B` are policy IDs in the fit. The fit reads the pool (above): every game of learned
policies and scripted agents under the current versions, including self-play with different
ship counts. Reports include effective Elo, joint
model-based confidence intervals, and support flags. The crossover report holds the fitted
weaker policy's size fixed, and flags uncertain ordering, an unbounded interval
(`interval_unbounded`, the missing edge `null`) or a band in several pieces
(`interval_disjoint`). The surface arrays are indexed by A's ship count, then B's.

The model: with x = log2(ships / 8), policy A's strength is g_A + s_A x + q_A x², and A on n
ships beats B on m with log-odds strength_A(x(n)) − strength_B(x(m)). The anchor, the
scripted yardstick (as for per-size Elo), has g = 0: base Elo 1000 at 8 ships; its effective
Elo at other sizes follows its own fitted curve (it has equal-size games only, at 1, 4, 16 and
64, so its curve is tied to the networks' through them). Each policy is parameterised by its slopes per doubling at one ship
and at 64 ships (x = −3 and +3), both bounded below by `MIN_SLOPE`, so strength rises with
size across 1..64 ships: s is their mean and q is their difference over 12. Below one ship or
above 64 the strength continues at the end slope. The design stays linear in the parameters,
so the Wald covariance from the Fisher information gives every contrast's interval. A fit
with a slope at its bound reports `slope_at_boundary` and is not used. A policy with no finite
estimate (a linear program finds the cells that one side swept and that some parameter direction
pushes to certainty; the policies that direction moves are the ones whose parameters the other
cells leave unidentified) is left out of the fit with its games and listed under `unratable` with
its game count; the rest are refitted. The collector keeps steering crossover by the ratable
policies and gives every fourth batch to the coverage sampler while a playable policy is unratable.

Seeding: games involving a policy the fit has not pinned down (no games, unratable, or
unidentified in a rank-deficient fit) are drawn only at sizes with larger : smaller side at most
`SEEDING_RATIO` = 1.15, until it is fitted. Even sizes always qualify; the first unequal size
that does is 8v7, so totals below 15 seed at even sizes only. From the store on 2026-12-07
(about 850k games), pairs within 50 Elo at 8v8 under a fit of the well-played policies plus
mirror games, the larger side scored 0.61 at ratio up to 1.05, 0.71 up to 1.10, 0.79 up to 1.15,
0.84 up to 1.20, 0.89 up to 1.25, 0.94 up to 1.5 and over 0.97 beyond, much the same from 9-16
to 65-128 total ships (2v1 scores 0.975). The cap keeps the expected score near 0.8, where
p(1 - p) is still about two thirds of its maximum. `policies` reports, per
policy, the base Elo at 8 ships, `elo_per_doubling` at 1, 8 and 64 ships, `curvature` (the
change in Elo per doubling per doubling) and `effective_elo` per size. The crossover solves
strength_stronger(M) = strength_weaker(N) for M (unique because strengths rise); its interval
is the set of M where the contrast is within 1.96 standard errors of zero, with the edges
found by root finding on a grid of log M that reaches 60 doublings past the supported range.

Why quadratic: on 834k games, a 5-fold held-out log loss by cell was 0.3374 per game for the
earlier line in log size, 0.3179 for the quadratic, 0.3178 for the quadratic with a shared
scale temperature and 0.3180 for a 7-knot spline with the temperature. The fitted equal-size
gaps follow the raw head-to-heads far better: B4DR10D@100M against B4DR13D@600M at 1v1 is
−66 Elo raw, −230 under the line and −95 under the quadratic. The collector steers by the
latest fit (bucket information, crossover targets, follow-up probes and frozen forecasts), so
batches collected after a switch to this model sample under it.

The yardstick in the fit (pool of 2026-12-09, 1.03M eligible games, 71k of them the
yardstick's): a 5-fold held-out log loss by cell (4 folds usable; the fifth is
`insufficient_curvature` with and without the yardstick) gave, per game, 0.25361 without the
yardstick and 0.25383 with it on network cells away from the ladder sizes, 0.43592 and 0.43589
on network cells at 1v1, 4v4, 16v16 and 64v64 (0.43651 for the per-size fits), and 0.2274 on
the yardstick's cells against 0.2250 for the per-size fits. The SD-Elo gap from the yardstick
to its opponents differs from the per-size one by +23, −26, +129 and −69 Elo (games-weighted
means) at 1, 4, 16 and 64 ships; busy networks differ by as much (+115 and +154 at 64v64 for
`31058025154d` and `1fd093fbb816`), so the yardstick's curve fits about as well as a network's.
Its games move network gaps at 64v64 by 34 Elo on average (at most 170). The full fit was
already `slope_at_boundary` before the yardstick entered (low-end slopes of B15DR15D at 20M
and 80M and B14DR14D at 50M at the bound).

Collection writes to `store-sd-elo.sqlite`. The same store holds equal-size and unequal-size
games. Use immutable checkpoint snapshots. The collector discovers accessible checkpoint
paths from the pool and accepts additional checkpoints through repeated `--checkpoint PATH`
arguments (the EMA weights; `PATH:live` or `PATH:uniform` names other weights, so the live and
averaged weights of one checkpoint are two agents). It runs one total-ship bucket per batch. Seven of every eight completed batches cover
the seven ship buckets. The eighth compares expected information gain per second from observed
batch costs. Within each roster and bucket, the sampler draws games in small lots and updates
the expected information for scheduled games. The default coverage share is 25%.
`--coverage-share 0.5` gives underplayed regions half the sampling weight when validation
shows the model's forecasts need more coverage. Game conditions use each side's actual size.

`--strategy crossover` treats one doubling of the geometric mean fleet size as a band. It
selects a center near 50% and attainable flanks near 25% and 75% for each policy pair in each
band. The initial floors are 16 games at the center and eight at each flank. Existing repeats
at an exact target cell count toward its floor. The least covered scale gets first choice of
bucket and roster. An unused part of a crossover batch stays at nearby crossover targets.
The batch log gives the planned coverage and the purposes of games actually completed.
Every fourth crossover batch checks frozen pregame forecasts from the most recent 512 completed
collection batches. It considers comparable forecasts close to 50%, with at least 16 games,
a material signed error and agreement across at least two batches. The current forecast must
still agree with the old forecast within ten percentage points. The scheduler probes the
missing side of an observed bracket, or its midpoint if the bracket is wide. Each probe adds
at most eight games per selection and at most 32 games per exact cell in this follow-up mode.
A finite queue runs the probes and available coverage work in the same bucket. When the
checks find no actionable error, the batch goes to the coverage floor.

The worker commits outcomes and their per-batch IDs at segment boundaries, including during
the drain. A restart keeps committed games, marks the old batch interrupted, and starts a new
batch with a fresh seed. `--batches 0` collects continuously. SIGINT or SIGTERM tells collection
to stop after the current batch. Collection and validation share a worker lock in the pool.
Batch progress goes to stdout as JSON lines. The latest full-store fit goes to
`POOL/sd-elo/latest-fit.json` after each collection batch.
Each refit after a batch starts from the previous fit's parameters for the policies both
fits share. On the 835k-game pool (2026-12-06) a cold fit takes about 5 s and a warm one about
2.6 s, within 0.02 Elo of the cold optimum. The design matrix is built in one vectorised pass.

Validation saves frozen predictions and the eventual comparison in `POOL/sd-elo`. Its new
games also enter the master pool. The predictive interval check measures future empirical
scores under the fitted model. Read it alongside the held-out comparison with per-size Elo
and the signed residuals before using the SD-Elo intervals for decisions.

The live handoff on 2026-12-06 drained all 392 games in batch 1055. A row-by-row check
against a consistent SQLite backup verified that the handoff preserved every previously
saved game and its metadata. The crossover worker appended 655 games in batches 1056–1059
to the same store. All 655 entered the full-store refit, which reached 830,533 eligible games.

In the 128-ship bucket, 290 of the first 399 crossover games had frozen pregame scores
between 25% and 75%, compared with 1,254 of 4,048 in the preceding 24 batches in that bucket.
The first forecast-error batch, 1059, saved eight probe games and 248 coverage games in
the 32-ship bucket. These checks measure the sampling mix and confirm that both kinds of
games reach the pool.

## Files

- `runner.py`: `play(game_config, queue, scripted_table, policies, bf16=...)`. E environments
  are slots; a slot whose game ends takes the next game of the `Queue` at once. At the cutoff
  (the queue's end, or `seconds`) no game starts and every started game plays to its end (the
  drain), so the results are a prefix of the queue with each game whole. Each game's seat A
  and seat B is a scripted vector (`a`, `b`) or a network (`net_a`, `net_b`, an index into
  `policies`, of any architectures: each reads and writes its own part of the carry and
  scales its seats' unit position offsets by its own span; only networks of one config and
  precision are stacked), so one queue holds many pairings. Deals are drawn once
  per 32-tick segment (at most ceil(E / 8) games start in a segment); each seat draws its own
  position offset per game, as in training. A network acts through
  `bnb.model.agent.network_step` (the agent step training's live policy and the league
  share) and the game steps through `bnb.game.tick` (shared with the rollout and the
  sandbox). See "Routing".
- `store.py`: the store (agents, conditions, games, a `counts` view, a `styles` view, Sobol
  streams), `ScriptedAgent`, `NetworkAgent`; `versions.py` (the version numbers and their guard), `migrate.py`.
- `style.py`: style counters, summed per slot and seat inside the compiled tick (no host read),
  zeroed at each deal, written to the game's record. Per game and seat (columns `a_...`, `b_...`
  of `games`): ship-minutes; share of time in a turning fight (the ship and its nearest living
  enemy both turning at least 0.25 sustained rates, `style.TURNING_FLOOR`) and the share of
  that in two-circle flow (same turn sense; the rest one-circle); mean store fraction; mean speed in corner speeds; real shots per ship-minute; hits and
  mean range at hits (shooter to target at the hit tick's start, gun ranges); share of time
  climbing and diving (power applied).
  Hit counters (2026-11-28): the game's `StepOut.hit_damage` lumps real bullets and collisions
  (neither was missing: `hits` counted both together), so `StepOut` now also carries its parts,
  `bullet_damage` and `collision_damage` (E, N, N), both already computed in the step (no new
  work, one extra output). `hits` is unchanged (damaging hits on enemies, either cause);
  `bullet_hits` and `collision_hits` count each cause (shooter, target, tick; a collision hits
  both ships, each credited to the other; a pair with both in one tick counts once in each, so
  `hits` is at most their sum). `tail_hits` counts the bullet hits whose shooter is in the
  target's rear cone: the target's train angle to the shooter (`bnb.game.train_angle`,
  from the target's nose to the line to the shooter, geometry at the
  start of the hit's tick) beyond `style.TAIL_CHASE_ANGLE` (120 degrees, either side: the
  shooter inside the 120-degree cone behind the tail, the target's nose more than 120 degrees
  from the shooter). Tail-chase share = tail_hits / bullet_hits (the `styles` view's
  `tail_share`; collisions have no shooter and are not in it). The geometry is at the tick
  start, so a bullet in flight is judged by where its shooter is when it lands, not when it
  was fired. Stores from before: the missing columns are added as NULL and the `styles` view is
  made again. `python -m bnb.eval styles STORE [AGENT ...]` prints the
  view: per agent and conditions, means weighted by ship-minutes (two-circle by turning-fight
  time, hit range by hits). Games stored before the counters have NULL style.
- `rating.py`: `standard_error`, `allocate`, `bradley_terry` (Newton, a 1000-Elo Gaussian prior
  about the anchor). `evaluator.py`: `Evaluator` (`ensure` plays only the missing games with
  sides balanced; `adaptive` rounds to a target error or a budget; `sobol_candidates`).
- `matches.py`: v1's crossover walk (`walk`, `crossover`, `evaluator_round`), every network size
  at once in rounds; a draw is half a win (the walk compares the score, wins plus half the
  draws, with one half).
- `planner.py`: the shared planner (`SizePlanner`: roster, opponents, seeding, lots by
  expected information, refit and stop at each refill; `ArmTest`, `Leaderboard`; `run_size`,
  `play_call`; `store_name`). `rate.py`: the `rate` command, its report and the arm verdict.
  See "Rating jobs: the planner and `rate`".
- `leaderboard.py`: per-size Elo from the pool (`fit_size`, `SizeFit` with `rating` and `gap`),
  the published tables (`publish`, `stamp`) and the `leaderboard` and `gap` commands. See "The
  pool and per-size Elo".
- `ladder.py`: `Ladder(evaluator, members, size)`, one Bradley-Terry ladder per team size (n
  against n). The anchor (the yardstick) is 1000 Elo, 400 Elo per factor 10 in the odds, a
  draw half a win; ratings of different sizes are not compared. `run` plays one size in one
  runner call that grows as results come in (the runner's `refill`): after every segment the
  finished games go to the store (and the in-memory counts), and when fewer than
  `refill_below` scheduled games wait to start, the next E / 2 games are planned
  (`rating.plan_pairings`): lot by lot (8 games, sides alternating) to the pairing whose
  expected Fisher information (lot x p (1 - p) at the fitted ratings) most reduces the
  members' variances above the target, the covariance updated after each lot (rank one) and
  the scheduled-but-unfinished games counted as expected information. A game near p = 1/2
  carries about 0.25 nats^-2, one at 0.99 about 0.01, so the plan links near-rated members to
  each other rather than everything to the anchor. It stops scheduling when every standard
  error is within `target_elo` or the budget is spent, then drains. Stored games of the
  members under the same conditions count from the start. `write_table` writes the CSV
  (size, agent, name, rating, error, games).
- `rating.py` also: `bradley_terry_fit` (ratings and covariance in nats), `rank_one`,
  `plan_pairings`, `break_even` (a logistic fit of the score against ln(B's ships / A's
  ships); the break-even ratio exp(-a / b) with a delta-method 95% interval; the `ratio`
  command reads every stored size pairing of two agents).
- Margins: every game stores `margin`, seat A's surviving-ship fraction minus seat B's at the
  end (NULL for games stored before it), for a margin model later; the ladder does not use it.
- The random agent (`RandomAgent`, `random`; runner seat code `RANDOM`): a uniform joint action
  per ship and tick, a low rung of the ladder.

## Identity and reuse

- A scripted agent is its full parameter vector; a network is its checkpoint file's hash, the
  weights (live, ema, uniform) and `INFERENCE_VERSION`, plus `{"ship_attention_nearest":
  [allies, enemies]}` when set (`NetworkAgent.ship_attention_nearest`; also in the stored
  description) and `{"aggression": A}` when A is not 1 (`NetworkAgent.aggression`; also in
  the description), `{"levels": [W1, ...]}` when some W is not 1 (`NetworkAgent.levels`; also
  in the description). Without them the id is the one it always was, so stored games stay valid.
- Conditions: the whole `GameConfig`, the seats' ship counts and `GAME_VERSION`.
- The two versions are integers in `versions.py`, raised by hand (not hashes of the source, so a
  comment or refactor keeps the pool). `INFERENCE_VERSION`: how a network acts (src/bnb/model,
  src/bnb/eval/runner.py). `GAME_VERSION`: what decides a game (src/bnb/game, src/bnb/scripted,
  src/bnb/contract.py). Games under another number stay in the file and are not mixed in.
  `VERSIONS.md` is the changelog (kind, number, commit, reason); version 1 of both is the tree
  of origin/core at bbdb02f7.
- The guard: `versions.py` records the source hash next to each number, and
  `tests/test_versions.py` fails when the current hash differs. Then run
  `python -m bnb.eval versions --bump inference|game --reason TEXT` when behaviour changed
  (new number, hash recorded, line appended) or `versions --acknowledge --reason TEXT` when it
  did not (hash recorded, a "no behaviour change" line). `versions` alone shows the state.
- `python -m bnb.eval migrate STORE [--apply]` rewrites a store made under the earlier
  hash-derived ids (agents, conditions, the games that name them, the version column) to
  version 1, only for rows whose id equals the old formula at this tree's current hashes; other
  rows and scripted agents (whose ids held no version) are untouched. Dry run by default.
- `migrate STORE --alias HASH [--alias HASH ...] [--apply]`: the inference hashes given are
  acknowledged equivalent to version 1 (VERSIONS.md). Their network agents take the version-1
  id (from the description's file hash and weights; no checkpoint file needed), merge into an
  existing version-1 agent when there is one, and every game is kept and re-pointed (the games
  count is checked unchanged before the commit). Idempotent. `identities STORE` lists, per
  checkpoint file, its agent ids, inference_version and game counts (read-only).
- A pairing is read in both orientations; A's games as team 0 are kept at half of the total.
  With unequal sizes the other orientation is stored under the mirrored conditions (A on 4
  ships against B on 8 is B on 8 against A on 4): `counts`, `elo` (`pairing_totals`) and
  `styles` read both conditions ids.

## Shared game counts

Every command reads and writes the same rows: a game is (agent A, agent B, side, conditions),
the conditions being the game config, the seats' sizes and `GAME_VERSION`. `play` and
`adaptive` (through `ensure`) write; `report` and `crossover` (through `ensure`, which plays
only what is missing) read the `counts` view; `elo` reads every pairing under the conditions;
`styles` reads each agent's games from both seats. So a crossover match (network on 8 against
the yardstick on 6) is the `elo --sizes 8 6` pairing and the `report yardstick net:... --sizes
6 8` pairing turned round, and its games' styles are the agent's `styles --sizes 8 6`. A Sobol
screen against the yardstick and a ladder share their yardstick games likewise. A network's id
covers its inference code (src/bnb/model, src/bnb/eval/runner.py): a runner edit starts new network
ids, so network games from before it are not reused (scripted games are).

## Routing

The training league routes its games to its slots ("mixture-of-experts style",
`src/bnb/learn/NOTES.md`): `bnb.model.agent.route_rows` gives each network the rows it plays, in
order, padded to a width W; `routed_step` runs the network once
on its W rows and writes back with a `where` over all rows. The runner routes the 2E seats (seat A of every
environment, then seat B) the same way, with `route_rows` and `network_step`, but writes in
place: each network gathers its seats' view, carry and offset, runs on W rows, and scatters
its moves and carry back to its own seats only (`index_copy_`, padding rows to a spare row
2E); a seat's carry is zeroed when its game is at tick 0. W per network and segment is its
seats in play plus those of the games the segment may start, at most E per seat side it
plays (host arithmetic on the queue and one read per segment; nothing is read in a tick).
Per tick (compiled with `runner.BATCHED_FROM` (12) networks or more, the default `batched`):
one `batched_moves` call for every network of one
precision (their weights stacked once per call, `torch.func.vmap` over them through the
weightless template, each network on W rows, W the largest of the networks' widths; the
seats are ranked per network by a stable sort, so no host read), as the training league's
batched call; eagerly, or with `batched=False`, one `seat_moves` call per network with seats.
Then `advance_decide` (the game tick, the starts, and the next tick's scripted moves and
views in one graph). Without networks the
fused `tick` runs (scripted moves and the game in one graph).

`Evaluator.ensure` puts every game with a network into one shuffled queue (one runner call per
ship bucket, whatever the networks' architectures), and the scripted-only games into a call of their own: inside a network call
they would pay the network tick's per-environment costs (views, routing). `minimum_envs`
(default 2,048) lets a short job fill the GPU rather than keep 16 games per slot.

## What compiles

Without networks one graph (`tick`); with networks three (`decide` for a call's first tick,
`batched_moves` or `seat_moves`, `advance_decide`), whatever the pairings: any number of networks of one
architecture (each is new data for `seat_moves`; another architecture is another graph) and scripted vectors in one queue. Team
sizes are dynamic (bnb.contract.compile_dynamic, duck sizing off): 4v4, 8v8, 16v16, 32v32
and 4 against 8, one after another in one process and all five in one queue, compiled once
with no recompile (TORCH_LOGS=recompiles silent, Dynamo's graph count unchanged).
No new graph either for E, the queue length, W, a new arena radius, spawn rule or zone. Fog
off compiles a new graph. Another architecture compiles `seat_moves` again (not measured).
A queue's games are padded to its largest ship count, so `ensure` splits calls by ship
bucket (a power of two); the graph is the same.

Since the bullets' near-target test (GameConfig.near_targets, 8), a call whose games have
more ship slots than that (16v16 and up) compiles the game graphs (`decide`, `advance_decide`,
`tick`) a second time: the test is another graph, and a rating process pays it at its first
such size. Python floats are folded into the graphs (bnb.contract.compile_dynamic): left
dynamic, about 120 floats (the game config, the ship card's uniform constants, module
constants) were graph inputs and Dynamo traced each game frame twice (its float pass restarts
the analysis); on the CPU (backend aot_eager, the 4v4 graphs of a network call) the trace and
AOT took 188 s with them dynamic and 89 s folded. A one-row scripted table is padded to two
rows (`MINIMUM_SCRIPTED_ROWS`): Dynamo specialises a size of 1, so a call with one scripted
agent compiled other graphs than a call with two (two cache entries per game graph, and a
recompile in a process that met both). `toolbox/benchmarks/rate_startup.py` times a rating process's first segment per size.

## Numbers

Last measured 2026-11-25, tree a37d37a9 (core 9d8b2300; a 5,400-tick
clock): laptop RTX 4070 (8 GB), performance profile, an untrained network (initial weights) in
seat A against the yardstick, or the yardstick against itself. games/s over a call of 30 s of starts and its
drain; env ticks/s = E x ticks while starting; memory = peak while playing.
docs/rewrite/sections/eval-scale/sizes/.

| sizes | network, E 2,048: games/s | env ticks/s | peak GiB (alloc / reserved) | scripted, E 4,096: games/s | env ticks/s | peak GiB |
|---|---|---|---|---|---|---|
| 4v4 | 146.6 | 115,751 | 0.46 / 0.57 | 875.0 | 1,158,307 | 0.19 / 0.22 |
| 8v8 | 75.1 | 63,092 | 0.84 / 1.01 | 311.8 | 523,412 | 0.43 / 0.56 |
| 16v16 | 33.8 | 31,297 | 1.59 / 1.80 | 95.6 | 210,935 | 1.14 / 1.76 |
| 32v32 | 16.5 | 14,874 | 3.09 / 4.52 | 39.4 | 72,034 | 3.62 / 6.53 |
| 4 against 8 | 138.7 | 81,633 | 0.82 | 738.8 | 704,355 | 0.63 |
| all five in one queue | 16.8 | 14,880 | 3.11 | 31.9 | 72,087 | 3.67 |

Compile (first call, which also plays a 64-game warm-up): network 127.0 s cold, 57.2 s warm;
scripted 58.2 s cold. A later size's first call: 1.5 to 4.8 s (no compile).

Largest E at 32v32 (a 300-tick clock; memory does not depend on the clock): the network fits
at 4,096 (6.16 GiB allocated, 7.23 reserved) and not at 5,120; 3,072 took 4.54 allocated.
About 1.6 GiB per 1,024 environments, so roughly 14,000 environments on a 24 GB GPU and
50,000 on 80 GB (extrapolated, not measured). Speed does not grow past E 2,048 here (14,868
and 14,788 env ticks/s at 3,072 and 4,096): the laptop is saturated, so a rented GPU's gain is
its throughput, not E. Scripted 32v32 fits at 6,144 (5.2 allocated) and not at 8,192 (tried
after the 6,144 call in the same process). Per size, network cost grows about as the ships
(env ticks/s halve per doubling).

## Tests

`src/bnb/eval/tests`: the planner (the arm test's stop rule: decisive, precision, cap; nearest-rated
opponents and the anchor in the roster; seeding; the arm verdict; the store rule; a CPU run
into the size's store; the dry run writes nothing), the pool reader (versions, scripted agents), the per-size fit (anchor, a
known gap, draws, unratable members), the leaderboard stamp and the gap command; the rolling queue, the drain, store reuse and identity, Bradley-Terry and
allocation, the crossover walk; many networks and scripted agents in one queue, each seat
getting its own network's step (the routing), one call per job and ship bucket, unequal
sizes read in both orientations (counts, Elo, styles).

## Ladder cost

Games: a simulated ladder of 34 members (the anchor, the random agent, two scripted variants,
30 networks from 700 to 1,600 Elo) needs about 11,000 to 12,500 games to bring every member
to a standard error of 30 Elo with the information plan (lots planned E / 2 at a time,
E 512 to 2,048), against about 557,000 for a round robin and more than 1,000,000 without
reaching it for anchor-only games (the random agent is 1,200 Elo below the anchor and needs
near-rated opponents). `data/ladder40/simulate.py`. The random agent never scores, so its
rating is only a bound: after 64 games it is flagged `unbounded` and left out of the target
and the plan.

Speed: see `data/ladder40/progress.md` (laptop RTX 4070, shared machine; games/s at a mean
length of 1,800 ticks, 8 networks and the yardstick in a round robin).

## Open

- The upward crossover walk with a real network (needs a trained checkpoint; the downward walk
  ran with an untrained network on 2026-11-25, docs/rewrite/sections/eval-scale/crossover/).
- The speed numbers above predate the ghost-only bullets, the deflector, collisions at first
  touch and the look-ahead scripted agent.
- The batched crossover's GPU gain over v1's walk is not shown.
- A call pads to its largest game, at most twice a game's ships within a bucket; a finer
  split (more calls, more drains) is not measured.
- Network against network games run the scripted agent on every ship when the queue also has
  scripted seats (its moves unused there); not measured separately.
- The batched call compiles with static shapes, one graph per power-of-two width (at least
  E / 8); it runs the whole stack on that width, so a ladder that plays one member far more
  than the others pads every member to the busiest one's rows. Grouping networks by width
  recompiled per group size under dynamic shapes; a fixed set of group sizes is not tried.
- The margin is stored but no margin model uses it.
- `ratio` fits what the store holds; it does not schedule the sizes it needs (the crossover
  does).

## The arms results page

`python -m bnb.eval arms` (src/bnb/eval/arms.py) writes `docs/rewrite/arms-results.md`: every
configuration against its control, pooled over seeds, from the pool, the run manifest
(`docs/rewrite/runs.md`) and the state registry (`src/bnb/runcodes/states.json`). Pairs are the
arm tests' decision agents (`POOL/*/report.json`) or derived (same seeds and step, an earlier
state, the fewest settings different). The seed-to-seed sigma per size is pooled from the
configurations rated on two or more seeds at generation time; a configuration's gap is the
seed mean with a t interval. `rate` rewrites the page after rating into the default pool
(`data/ratings`); a failure there is logged and never fails the rating.

Per run (src/bnb/eval/arms_metrics.py), in the table's speed and FLOPs columns and a short section
per configuration below it:

- Speed: the median `steps_per_second` of the RL update lines up to the rated step in the
  run's train.log (else `DIR.log` beside it, a chain's parent train.log naming the directory,
  or `data/queue/box-logs/CODE.log`); a resumed update keeps its last line. Hours per 100M
  steps at that rate. Machine per log segment (process start): `DIR/machine.json` when the
  trainer recorded it (bnb.learn.machine, every stage start since 2026-12-10: host, GPU,
  driver, power profile, peak memory), else the run directory (data/remote/server4: the 4x RTX
  5060 Ti server; data/remote/gpu5090) or the log's paths (/workspace/: the 2x RTX 5070 box,
  /home/: the laptop). Power profile unknown before machine.json. Speeds compare only within
  one machine.
- Shared: another GPU job on the same machine and GPU overlapped the run's run.log intervals
  by more than 5 minutes: other runs' run.log intervals (box: per GPU, its own clock) and on
  the laptop the queue runner's jobs and filler (data/queue/runner.log). Rating lines in
  run.log are not training time. Unknown without a run.log (the rented servers' runs).
- Health: nan/inf in the update and detail lines, skipped steps, and the last update's
  kl_first (> 1e-3), outcome explained variance (< 0.9) and entropy (outside 0.1 to 2.5) mark a
  run suspect. Healthy runs end at kl_first 5e-5 to 1.6e-4, EV 0.96 to 0.99, entropy 0.5 to
  1.2; the invalid runs of 2026-12-10 (B16BR16B, B22BR22B) fail every test.
- FLOPs: `torch.utils.flop_counter` on the CPU with the rated checkpoint's ModelConfig at 4v4
  (8 ship slots, the game's field slots): parameters, inference per agent step (`Policy.step`
  of one team's view / 4 ships) and training per view and tick (`Policy.sequence` forward and
  backward); a run's training FLOPs multiply the latter by (BC + RL steps) x (1 +
  self_play_share) x epochs. Matrix work only (custom operators such as the scan are not
  counted). Cached by the model settings' hash in `data/cache/arms-flops.json` (a new
  configuration costs about half a second).
- Standing: Elo ± error per size, the rank among the size's rated members and the win rate
  against the scripted yardstick in the pool's games.
