---
covers: [docs/rewrite/]
reviewed: 2026-12-21
---

# Performance and compilation

Sources and conventions: see the [index](index.md), which also holds the lessons on counting
operations and on static against dynamic shapes.

## Compilation

**Treat compile time as a budget, and trip on operation counts, which are stable where wall
time is not.** v2's cold compiles took 5 to 10 minutes per stage on the laptop and about an
hour on rented machines, where tracing runs on one slow core; every new shape paid again.
Cost was roughly proportional to traced operations. The tripwire once failed its time
budget at 278.4 s on a busy machine and passed on a quiet one with identical operation
counts.
*Source: simplification.md, "Why this audit" and "Compile time" (2026-11-21);
core-decisions.md, "Sight ellipse", checks (2026-11-25).*

**Compile the training graphs static and make a second compile an error.** Static here
means a recipe that never changes during a run, not identical calls: the league's table has
a fixed capacity and empty slots are skipped. A recompile then fails the run at once in
place of silently costing minutes (`StaticGraph` in `lean/contract.py`).
*Source: core-decisions.md, "Static training graphs and the hot-path fixes" and "The
training-path fixes" (2026-11-27).*

**Do not pay for a heavier compiler mode without measuring it.** The mode that autotunes
kernels gained 1.2 to 1.5% on the update for 6 to 10 times the cold compile on the laptop.
v2 had the same experience with split compilation, measured as not paying, and with a
diagnostic whose compile was the largest of a cold start.
*Source: sections/training-review-2.md, "Summary" (2026-11-28); simplification.md, "R2".*

## The hot path

**Write tiny fixed-size linear algebra out entry by entry.** The flight model's 2x2 matrix
exponential, written as batched matrix products, was four library calls and 43% of the game
step's GPU time. Written out elementwise (`_matrix_exponential` in `lean/game/core.py`) the
step went from 1.76 ms to 1.07 ms.
*Source: core-decisions.md, "Bullet deflector and the runtime hit model", "Found on the way"
(2026-11-27).*

**Prefer one linear scan to a doubling scan for the recurrence and the returns.** The
doubling scan had itself replaced a Python loop over time. A single linear scan as a kernel
(`linear_scan` in `lean/model/scan.py`) cut the update's micro-batch step by 13.6% and
lowered peak memory, with gradients equal within rounding.
*Source: core-decisions.md, "The training-path fixes" (2026-11-27).*

**Measure the micro-batch curve on each GPU; larger is not always faster.** On the laptop
the update was 10.4% faster per view at micro-batches of 16 views than at 64, with a
quarter of the memory, probably a cache effect. The review called it a per-GPU setting to
measure again on other hardware.
*Source: sections/training-review-2.md, "Summary" and section 2 (2026-11-28).*

**Drop an optimisation when the measurement says it gains nothing, and keep the number.**
A cap on resets per tick, a pool of pre-dealt games and a rewrite of powers were measured and
dropped: the whole re-deal cost 0.076 ms per tick. A bf16 residual stream gained 5.3% of the
step but moved the gradients six times as far as the scan change did, and was not adopted.
*Source: core-decisions.md, "Static training graphs and the hot-path fixes" (dropped with
numbers) and "The training-path fixes" (not adopted).*

**Measure the league's cost as the pool fills, not at its start.** With one network call per
league slot, collection time grew from 11 s at update 8 to 32 s at update 40 as snapshots
joined.
The estimate had been 1 to 3% of an update; the measurement was 15 to 20%. The slots are now
run together over stacked weights.
*Source: queue.md, "Log", entry "arm 3 RL at update 43" (about 2026-11-29);
`lean/learn/NOTES.md`.*

**Know which part of the step grows with team size.** At equal ship slots per step the hit
test was 9.7% of a game step at 4v4 and 34% at 64v64, and sight grew likewise, while flight
integration dominated small games. The existing pruning to near targets already saved more
than half at 64v64.
*Source: queue.md, "Log", 2026-12-18 00:40.*

## CUDA graphs

**Outputs of one CUDA-graph capture must not live in memory another capture can rewrite.**
The collection tick was replayed as two chained captures that shared one memory pool
(commit abb32fd). The second capture's outputs could sit in blocks the first used as
scratch, and the store's asynchronous copy read them after the next replay had rewritten
them: the heading was wrong on every other tick. Training ran on corrupted records while
play was fine. The symptom looked like a recipe problem, a first-epoch KL of 0.40 against
the usual 7.8e-5. The fix copies later captures' outputs into buffers outside the pool
(commit e511eb5; `test_a_replays_outputs_survive_the_other_captures_replay`).
*Source: core-worklog.md, "fix-collect-regression" (2026-12-10); queue.md, "Log", 2026-12-10
04:05 and 04:40.*

**Use CUDA graphs only where the loop is bound by the host.** In the first codebase they
were measured as a wash. In v2 their capture rules spread through the rollout code. A review
of the rewrite put them at 2 to 3% at most on the laptop, where both loops were bound by the
GPU, and advised building them only if a faster GPU proved host-bound. They were built on
2026-12-09 and are on by default (`collect_cuda_graphs`).
*Source: decisions.md, "Evidence that motivated the rewrite"; simplification.md, "R1";
sections/training-review-2.md, "Summary".*

## Benchmarks and machines

**Make a benchmark fair before reading it, and say what its stand-in leaves out.** The
framework comparison first gave PyTorch a Python loop over 128 ticks where JAX had a scan:
102.8 ms per update. With a scan in both it was 35.0 ms against JAX's 23.3 ms. The toy game
of that benchmark had 102 operations per step against 1,312 in the real one, so it could not
speak for operation-bound code. PyTorch was chosen both times the question was put
(2026-10-31 and 2026-11-22).
*Source: sections/framework-spike/README.md, "Laptop GPU results (2026-11-22)";
decisions.md, status note.*

**Compare speeds like for like.** v2's speed was first set against v1's from records that
were not comparable: whole runs against steady updates, different games and models. The
rewrite fixed the update size at v2's before any comparison.
*Source: simplification.md, "Steady speed"; core-decisions.md, "Sizes" (2026-11-23).*

**Cap the host memory of long jobs.** In v2, pinning about 11 GB of host memory for the
rollout store made two rented machines stop answering, and pruning the compile cache once
corrupted it. Long jobs since run as systemd user units with a memory cap and write each
batch to disk.
*Source: simplification.md, "R9" and "R2"; core-brief.md, "Process".*
