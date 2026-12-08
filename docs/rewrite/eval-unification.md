# Evaluation unification: spec for review

Status: draft for the author's review (2026-12-09). No code written. Items marked **Decided**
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
| Arm test | variance of the gap arm - control at each test size, plus the arm's link to the anchor | the sequential rule below, or the cap |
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
  (correlated errors of the two ratings cancel).
- **Early stop (Proposed)**: stop playing a size when the gap's 95% interval is clear of 0 by
  more than the target (a decisive win or loss: "lost by a lot" is enough, Decided) or when
  the gap's standard error reaches 50. Because the gap is checked after every refill, a fixed
  95% bound is optimistic; I propose a 99% bound for the early stop (about 2.6 standard
  errors), or a sequential probability ratio test as chess-engine testing uses, if you prefer
  that framing.
- **Verdict per size**: win, loss, or level (interval covers 0).
- **Arm verdict (Decided)**: a winner wins at 64v64 and does not lose at 1v1, 4v4 or 16v16; 16v16
  shows the shape between. A close call is settled by a second seed, not by more games: seed
  to seed differences reached about 90 Elo at one size (B16DR16D vs B16CR16C at 16v16 live:
  +188 vs +58), larger than the game noise at the target.

## Crossover

- **Definition (Decided)**: for agents A and B at scale S, the ratio r = N / M at which A on N
  ships and B on M ships are even, with sqrt(N x M) = S. In SD-Elo terms: solve
  strength_A(log2(S sqrt(r) / 8)) = strength_B(log2(S / sqrt(r) / 8)) for r, with its interval
  from the fit's covariance (as `sd_crossover` does now with the weaker side fixed). This is
  SD-Elo's size curves read along the log-ratio axis at fixed scale, so the game's size and
  the ratio are not mixed.
- **Scales**: S = 4, 16, 64 to match the per-size ladder (Proposed; S = 1 is only 1v1, so no ratio exists there; S = 2 gives 1v4, 2v2, 1v3 dithered, coarse), plus whatever SD-Elo
  collection already covers.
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

1. Pool reader shared by all (version eligibility, both anchors' games), the per-size fit on
   the SD-Elo fitter, published leaderboards with fit stamps. Re-state the current arm results
   from one full fit.
2. The shared planner with pool opponents and the arm test (early stop, verdicts); retire
   `rate.sh` and the rungs.
3. Move the SD-Elo collector onto the planner and pool.
4. Crossover at fixed sqrt(N x M) with dithering; the padding bucket measurement.
5. Retire the unused front-ends and the `out-*`/`rate-*.sh` leftovers; update `lean/eval/NOTES.md`.

Each step keeps the queue's ratings working: until step 2 lands, arm ratings run on `rate.sh`
as now.

## Answers (author, 2026-12-09)

1. **Decided**: per-size Elo from equal-size games only; SD-Elo's effective Elo is a cross-check.
2. **Decided**: the scripted yardstick at 1000 is the anchor for everything (per-size Elo and
   SD-Elo; scripted agents enter the SD-Elo fit).
3. Asked for a recommendation; recommended the 99% interval checked after every refill
   (awaiting the author).
4. **Decided**: winner = wins at 64v64 and does not lose at 1v1, 4v4 or 16v16; a second seed
   settles close calls.
5. **Decided**: the same scales as the Elo ladder, 1, 4, 16 and 64, with the caveat that S = 1
   cannot hold a ratio (N, M >= 1 and N x M = 1 force 1v1); proposed reading: the smallest
   crossover is at S = 2 (dithered 1v3, 1v4, 2v2, ...), awaiting the author.
6. Asked for an explanation (given in chat); recommended keeping the files and reading them as
   one pool (awaiting the author).
