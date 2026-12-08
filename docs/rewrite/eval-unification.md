# Evaluation unification: spec for review

Status: agreed with the author 2026-12-09 (answers at the end). Steps 1 and 2 done. Items marked **Decided**
come from the author's messages of 2026-12-08/09; **Proposed** are mine; **Open** need a call.

## Why

Today one engine (one game runner, SQLite stores, a Bradley-Terry fit) carries several
front-ends that grew separately: the per-size `ladder` (with `data/ratings/rate.sh` and its fixed
rungs), `play`/`report`/`Evaluator.adaptive`, `elo`, v1's `crossover` walk and `ratio`, and
SD-Elo (`sd_*.py`: its own store, sampler, model, anchor and collector). Results land in about
20 `out-*` folders, each a fit of a different subset of agents, so one agent's number moves with
who else was in the call (B16DR16D (cross token) at 64v64: 2380 in B21DR21D's rating, 2582 in
B22DR22D's), stored games of agents outside a call are ignored, and the ladder and SD-Elo even
use different anchors (the scripted yardstick vs the arm7b 60M checkpoint `31058025154d`).

## Use cases (Decided)

Three, all served by one pool, one scheduler and one fitting framework; they differ only in
the model's free terms, the scheduler's objective and parameters.

1. **Per-size Elo (NvN)**: one rating per agent per team size, from equal-size games.
2. **Crossover between two agents at a fixed scale**: the ship ratio at which they are even,
   at a fixed geometric-mean fleet size S = sqrt(N x M).
3. **Full SD-Elo**: each policy's strength as a function of its own ship count, from all
   games (equal and unequal sizes).

Out of scope: the in-training numbers (scripted win rate, league win rates). They stay as they
are, as quick live signals.

## Rules (Decided)

- **One pool.** Every eligible game in every store counts: today `store-1v1/4v4/16v16/64v64`
  and `store-sd-elo` under `data/ratings`. Physically merging the files is optional (Proposed:
  keep the files, read them as one pool, as `sd_elo.Pool.read` already does).
- **Eligibility by version, not by name.** A game counts when its conditions carry the current
  `GAME_VERSION` and the stock game config, and each network's id carries the current
  `INFERENCE_VERSION` (both already stamped on every stored row). Run codes (B..R..) are a
  cross-check only; uncoded post-bump agents (the arm7b rungs, `ns010-s2`) and the scripted
  yardstick qualify by their stamps.
- **Every published number comes from a fit over all currently eligible data**, and any
  comparison of two agents is read from one such fit, never across fits. Each published table
  carries its fit stamp: time, game count per size, versions, the fit's id.
- **Arm decisions use per-size Elo at 1v1, 4v4, 16v16 and 64v64** (x4 spacing), each to a
  standard error of 50 Elo (the current target), with the early stop below.
- **Crossover holds sqrt(N x M) fixed** (Decided), sampled with small padding and dithering
  (below).

## The pool and the fit

**One fitter, three model settings (Proposed).** The SD-Elo design (`sd_elo.Design`/`Fit`:
sparse design, projected Newton, unratable members dropped by the separation check, Wald
covariance for any contrast) becomes the only fitter. The settings:

| Use | Games used | Free terms per agent |
|---|---|---|
| Per-size Elo at size n | n-vs-n games | one rating at n (plain Bradley-Terry; the design with only a per-size intercept) |
| Crossover A vs B at scale S | all games (full SD-Elo fit) | as SD-Elo; the crossover is a contrast of A's and B's curves |
| Full SD-Elo | all games | g, s, q (strength quadratic in log2 size, slopes bounded below) |

- **Open 1: per-size Elo from equal-size games only, or SD-Elo's effective Elo at n?** I
  recommend equal-size games only for arm decisions: it assumes nothing about how strength
  changes with size, so a model misfit cannot move a verdict. SD-Elo's effective Elo at n is
  then a cross-check that should agree within error; a persistent disagreement is a finding
  about the model.
- **Open 2: one anchor.** Today the ladder pins the yardstick at 1000 and SD-Elo pins arm7b
  60M (`31058025154d`, base Elo 1000 at 8 ships) and leaves scripted agents out of the fit.
  Proposed: the yardstick at 1000 at every size for per-size Elo (it is fixed by the game
  version, never retires, and is what "1000" has meant), and include the yardstick in SD-Elo
  with the same anchor if its curve fits (check on the held-out loss); else SD-Elo keeps its
  own anchor and says so on every table.
- The unratable rule (an agent with no finite estimate, e.g. it swept every game) applies to
  all three, as now; such an agent is listed with its game count, not rated.
- Fit cost: a cold full SD-Elo fit of 835k games takes about 5 s, a warm one 2.6 s; per-size
  fits are smaller. So the scheduler refits between every refill, and publishing refits
  everything first.

## One scheduler

One planner replaces the ladder's `plan_pairings` and SD-Elo's bucket/roster sampler, with the
same steps for every use; only the objective differs.

**Per batch (one runner call):**

1. **Bucket**: the ship-count bucket for this call (games in one call pad to its largest
   game; see Padding).
2. **Roster**: which networks to load, at most a limit set by GPU memory and the batched
   call's width (as `sd_batch` does now). Chosen by the objective's expected information per
   second over the candidate games that roster opens.
3. **Games**: lots of 8 (sides alternating) to the cell (agent pair, sizes) whose expected
   Fisher information most reduces the objective, the covariance updated after each lot (rank
   one) and scheduled-but-unfinished games counted as expected information (as both planners
   already do).
4. **Refill and refit**: after every segment the finished games go to the store; when the
   waiting games run low the fit is refreshed and the next lots planned; the call stops
   scheduling when the objective is met or its cap is spent, then drains.

**Objectives (the only per-use difference):**

| Use | Objective | Stop |
|---|---|---|
| Arm test | variance of the decision gap ema(arm) - ema(control) at each test size (only) | the sequential rule below, or the cap |
| Per-size leaderboard | every member's standard error above the target | all within 50, or the cap |
| Crossover | variance of the crossover log-ratio at scale S | its interval within the target, or the cap |
| SD-Elo collection | the current collector's objectives (coverage share, crossover bands, forecast follow-ups) | continuous (filler) |

**Opponents come from the pool (Proposed).** Fixed rungs go. For each agent being rated, the
candidates are every eligible agent in the pool; before each refill the planner ranks them by
expected information against that agent under the current fit, which in practice brings in
the 2-3 nearest-rated agents above and below it. The anchor stays a member so every rating
stays tied to it. This is what you described: opponents chosen between batches from what is
relevant now.

**Shared rules**: the seeding cap for agents the fit has not placed yet (ratio of the larger
side to the smaller at most `SEEDING_RATIO` = 1.15 until fitted); per-size game caps
(currently 6,000 at 1v1 and 4v4, 3,000 at 16v16, 2,500 at 64v64, new games); live and averaged
weights of one checkpoint are two agents.

## Arm decisions

Per test size (1, 4, 16, 64), from one full fit after every refill:

- **Gap** = arm - control at that size, with its standard error from the fit's covariance
  (correlated errors of the two ratings cancel). Clarified 2026-12-09 (author/coordinator):
  the decision gap is ema(arm) - ema(control), the averaged agent being the product (one
  weights kind given: that one); live - live is reported alongside and does not decide. The
  arm objective is the decision gap's variance only; the yardstick stays in the roster by
  rule and seeding uses it.
- **Early stop (Decided)**: stop playing a size when the gap's 99% interval (about 2.6
  standard errors) is clear of 0 (a decisive win or loss: "lost by a lot" is enough), i.e.
  |gap| > 2.58 SE with no further margin (clarified 2026-12-09), or when the gap's standard
  error reaches 50. The gap is checked after every
  refill, so a 95% bound would call false wins and losses well over 5% of the time; 99% keeps
  the overall rate near 5%. A sequential probability ratio test was considered: it answers a
  two-way question (gap 0 or delta), where this needs win, loss or level plus an estimate.
- **Verdict per size**: win, loss, or level (interval covers 0).
- **Arm verdict (Decided)**: a winner wins at 64v64 and does not lose at 1v1, 4v4 or 16v16. A close call is settled by a second seed, not by more games: seed
  to seed differences reached about 90 Elo at one size (B16DR16D vs B16CR16C at 16v16 live:
  +188 vs +58), larger than the game noise at the target.

## Crossover

- **Definition (Decided)**: for agents A and B at scale S, the ratio r = N / M at which A on N
  ships and B on M ships are even, with sqrt(N x M) = S. In SD-Elo terms: solve
  strength_A(log2(S sqrt(r) / 8)) = strength_B(log2(S / sqrt(r) / 8)) for r, with its interval
  from the fit's covariance (as `sd_crossover` does now with the weaker side fixed). This is
  SD-Elo's size curves read along the log-ratio axis at fixed scale, so the game's size and
  the ratio are not mixed.
- **Scales (Decided)**: S = 4, 16, 64 (S = 1 is only 1v1, so no ratio exists there), plus
  whatever SD-Elo collection already covers.
- **Model-free check (Proposed)**: the existing `ratio` logistic fit (score against the log
  ratio, games of the pair near scale S only) as a check on the model's crossover.
- **Dithering (Decided)**: a target (S, r) that is not an integer pair is played as a
  probability mix of nearby integer pairs whose expected log2 N and log2 M equal the targets
  (two or three pairs per target). The fit always uses each game's actual sizes, so dithering
  changes only where games are spent, never the fitted model: it carries no bias.
- **Padding (Decided)**: a runner call pads every game to its largest. Today `sd_batch`
  buckets by total ships in powers of two (pads up to 2x). Proposed: finer buckets by total
  ships with at most about 12.5% padding (e.g. totals 15-16, 17-18, 19-21, ...), so a
  crossover's dithered pairs at one scale share a call; equal-size ladders are unaffected.
  The trade (more calls and drains vs less padding) is measured once before choosing the
  bucket width.

## What changes in the code (Proposed map)

| Today | After |
|---|---|
| `store.py`, `versions.py`, `runner.py`, `migrate.py` | kept as they are (runner: finer buckets) |
| `rating.py` (BT, `plan_pairings`), `sd_elo.py` (fit), `sd_sample.py` (sampler) | one fitter (`sd_elo` design with model settings) and one planner |
| `ladder.py` + `data/ratings/rate.sh` + rungs | `lean.eval rate` (arm test and leaderboard) on the shared planner |
| `sd_batch.py`, `sd_cli.py`, `sd_followup.py`, `sd_validate.py` | the SD-Elo collector and validation on the shared planner and pool |
| `sd_crossover.py` | crossover at fixed sqrt(N x M), on the shared fit |
| `matches.py` (v1 walk), `crossover` and `ratio` commands, `play`/`report`/`Evaluator.adaptive` | retired, or `ratio` kept as the model-free check |
| `out-*` folders, `rate-*.sh` one-offs | one leaderboard per size and one SD-Elo table per fit, stamped; job logs only |
| `store-sd-elo` and the four size stores | one pool (read together; merging the files optional) |

## Order (Proposed)

1. **Done** (branch `eval-pool-leaderboard`): pool reader shared by all (version eligibility,
   both anchors' games), the per-size fit on the SD-Elo fitter, published leaderboards with
   fit stamps (`python -m lean.eval leaderboard` / `gap`; lean/eval/NOTES.md, "The pool and
   per-size Elo"). The yardstick anchors SD-Elo too. Re-state the current arm results from one
   full fit.
2. **Done** (branch `eval-arm-planner`): the shared planner with pool opponents and the arm
   test (early stop, verdicts): `lean/eval/planner.py` and `python -m lean.eval rate`
   (`--arm`/`--control`, or agents' ratings; `--dry-run`); games to `store-NvN.sqlite`;
   leaderboards published at the end (lean/eval/NOTES.md, "Rating jobs: the planner and
   `rate`"). `rate.sh` and the rungs stay until the queue is switched to `rate`.
3. Move the SD-Elo collector onto the planner and pool.
4. Crossover at fixed sqrt(N x M) with dithering; the padding bucket measurement.
5. Retire the unused front-ends and the `out-*`/`rate-*.sh` leftovers; update `lean/eval/NOTES.md`.

Each step keeps the queue's ratings working: until step 2 lands, arm ratings run on `rate.sh`
as now.

## Step 1 result: the arm results from one fit

Per-size Elo (equal-size games only, yardstick = 1000), every eligible game in
`data/ratings/store-*.sqlite` read at 2026-12-09 01:10 KST; published in `data/ratings/leaderboard/`
(fit `a331087de851`; per size `cff70beeb0ea`, `2f8d1ff22085`, `5cf6270f7dc1`, `43e4c9e06168`;
175,565 / 88,856 / 49,241 / 69,685 games; 49 rated per size, none unratable). Gap = arm - control
in Elo +- one standard error from the fit's covariance, averaged (ema) / live weights.

| Arm vs control | weights | 1v1 | 4v4 | 16v16 | 64v64 |
|---|---|---|---|---|---|
| B16DR16D vs B4DR10D, 100M | ema | -13 +- 9 | +1 +- 14 | +110 +- 16 | +308 +- 19 |
| | live | -10 +- 11 | +35 +- 17 | +190 +- 20 | +333 +- 19 |
| B16CR16C vs ns010-s2, 100M | ema | +13 +- 16 | -34 +- 17 | +45 +- 28 | +316 +- 31 |
| | live | -19 +- 16 | -24 +- 16 | +58 +- 27 | +382 +- 29 |
| B15DR15D vs B4DR10D, 100M | ema | -95 +- 11 | -36 +- 15 | -62 +- 38 | -155 +- 27 |
| | live | -93 +- 12 | -24 +- 15 | -30 +- 45 | -219 +- 28 |
| B14DR14D vs B4DR10D, 100M | ema | -83 +- 11 | -117 +- 14 | -241 +- 42 | -334 +- 30 |
| | live | -84 +- 12 | -87 +- 15 | -146 +- 37 | -415 +- 28 |
| B21DR21D vs B16DR16D, 100M | ema | -64 +- 15 | -223 +- 15 | -525 +- 22 | -1171 +- 28 |
| | live | -70 +- 15 | -235 +- 17 | -573 +- 26 | -1173 +- 28 |
| B22DR22D vs B16DR16D, 100M | ema | -5 +- 16 | -2 +- 34 | +142 +- 124 | -13 +- 27 |
| | live | -20 +- 15 | +2 +- 39 | +100 +- 129 | -138 +- 33 |
| B16DR16D vs B4DR10D, 200M | ema | -25 +- 14 | -99 +- 52 | +149 +- 94 | +150 +- 181 |
| B4DR13D 500M vs B16DR16D 200M | ema | +64 +- 14 | +419 +- 54 | +311 +- 115 | +290 +- 182 |
| B4DR13D 600.8M vs B16DR16D 200M | ema | +106 +- 14 | +528 +- 55 | +439 +- 115 | +356 +- 183 |
| B16DR24D vs B16DR16D, 200M | ema | +21 +- 16 | +59 +- 21 | +158 +- 33 | +104 +- 48 |
| | live | +6 +- 16 | +52 +- 20 | +178 +- 34 | +269 +- 54 |

Not in the pool: the live weights of B4DR10D at 200M and of B4DR13D (never rated). The 200M
B16DR16D (both weights) and B16DR24D were still being rated at 64v64 (200-410 games each); the
200M comparisons with B4DR10D and B4DR13D are weakly linked (errors 50-180 at 4v4 and above).
B22DR22D at 16v16 has errors over 120 Elo despite 400-700 games.

## Answers (author, 2026-12-09)

1. **Decided**: per-size Elo from equal-size games only; SD-Elo's effective Elo is a cross-check.
2. **Decided**: the scripted yardstick at 1000 is the anchor for everything (per-size Elo and
   SD-Elo; scripted agents enter the SD-Elo fit).
3. **Decided**: early stop when the gap's 99% interval (about 2.6 standard errors) is clear of
   0, checked after every refill, or when the gap's standard error reaches 50 (clarified
   2026-12-09: no margin beyond clearing 0; the gap is ema(arm) - ema(control)).
4. **Decided**: winner = wins at 64v64 and does not lose at 1v1, 4v4 or 16v16; a second seed
   settles close calls.
5. **Decided**: crossover at S = 4, 16 and 64 (S = 1 cannot hold a ratio: N, M >= 1 and
   N x M = 1 force 1v1).
