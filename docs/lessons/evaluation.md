---
covers: [docs/rewrite/]
reviewed: 2026-12-21
---

# Evaluation and experiments

Sources and conventions: see the [index](index.md). The results page cited here,
arms-results.md, is generated from the rating pool by the arms command of `lean/eval`;
row numbers are those of its table "Configurations against their controls" as generated on
2026-12-19.

## Rating

**Read every comparison from one fit over one pool of games.** Ratings had grown into about
20 output folders, each a fit of a different subset of agents, so an agent's number moved
with who else was in the call: one agent at 64v64 was 2380 in one rating and 2582 in another.
Since 2026-12-09 every published number comes from a fit over all eligible games, and two
agents are compared within one fit, never across fits.
*Source: eval-unification.md, "Why" and "Rules".*

**Make games eligible by version stamp, not by name.** A game counts when its conditions
carry the current `GAME_VERSION` and each network's id the current `INFERENCE_VERSION`
(`lean/eval/versions.py`). A change to the game, or to the yardstick that anchors the scale
at 1000 Elo, starts a new scale; ratings do not carry across it.
*Source: eval-unification.md, "Rules"; core-decisions.md, "The scripted trigger"
(2026-11-29).*

**Rate offline from stored games; keep rating out of the training loop.** In the first
codebase, Elo evaluation inside the loop cost 27 to 35% of wall clock. v2 replaced it with
rating environments, half again the training ones, for a live rating that their own analysis
said could not reach its target error. An in-training fit also saturates once nearly every
game is won.
*Source: decisions.md, "Evidence that motivated the rewrite" and "Round four" (2026-11-06);
simplification.md, finding 6.*

**Use every game already played.** In v2, fitting ratings from all training games and not
only the dedicated rating games cut the live rating's standard error from 95 to 112 Elo down
to 59 to 66. The store today keeps results per pair of agents and per set of conditions, so
games gathered for one question serve the next.
*Source: decisions.md, "Rating from every game" (2026-11-06); core-decisions.md,
"Evaluation runner and scripted search".*

**Keep hopeless agents out of a ladder.** One ladder spent 16,920 of its 18,744 games at
16v16 on a pairing that one side won 99.5% of the time, because a random agent was a rung.
Ratings since use fixed rungs between the yardstick and the trained agents and allocate
games to a target error.
*Source: queue.md, "Log", 2026-12-01 22:00.*

**Set the target error per team size from the gaps that must be resolved.** One target of
50 Elo for every size stopped the 1v1 and 4v4 comparisons right after their opening games,
and seven jobs reported results as level that had not been measured. The targets today are
in `ARM_TARGET_ELO`, from 7 Elo at 1v1 to 50 at 64v64.
*Source: queue.md, "Log", 2026-12-18 10:40.*

**Rate coarse first, then refine only what decides something.** Stored games carry over
between rounds, so a coarse first round costs nothing extra and gives the whole picture
hours sooner. Seeds of one configuration were 483 Elo apart at 64v64, far above the rating
error, so a further seed can tell more than further games (commit e106bfb).
*Source: queue.md, "Log", 2026-12-18 20:50.*

**Compare speeds only within one machine, and count agent steps.** An agent step is a tick
times the ships in the game, so runs at different team sizes compare. The results page
states the machine beside every speed and gives a ratio only when both runs used the same
one.
*Source: handoff-2026-12-02.md, "Author decisions in force"; arms-results.md, "How to read
it".*

**Mark a run whose training log is unhealthy before rating it.** Two runs trained on corrupted
records (see the [performance page](performance.md)) were rated before their logs were read,
and lost every game at 4v4 and above. The results page now marks a run as suspect from its
log, and those two runs fail every check while no rated run does
(`lean/eval/arms_metrics.py`).
*Source: core-worklog.md, "arms-metrics" (2026-12-10); queue.md, "Log", 2026-12-10 04:05.*

## Experiments

**Estimate the seed-to-seed spread before reading any gap.** Pooled over the rated
configurations, the spread of one seed's gap is 62 Elo at 1v1 and 316 Elo at 64v64. With one
to three seeds, most rows of the results page therefore read "not a winner (close)".
*Source: arms-results.md, "Seed noise".*

**Check whether seeds shift every configuration alike before pairing runs by seed.** In v2's
behaviour cloning, seed 0 beat seed 1 by 110 to 115 Elo in three configurations, so like
seeds were compared. In the RL experiments of December the opposite held: the seed's share
of the variance was at most 0.06, the swings were specific to each configuration, and
pairing a run with its same-seed control added noise. The tools today still report paired
differences, with the unpaired error beside them.
*Source: model-audit.md, "Lessons to carry into the rewrite", 10; queue.md, "Log",
2026-12-20 11:20.*

**A win on one seed is a hypothesis.** The extra prediction heads won on their first seed
(+191 Elo at 4v4). With two more seeds the mean was about +34, inside the noise, and the
model was 19% slower. The heads stay off.
*Source: queue.md, "Log", 2026-12-14 23:40; arms-results.md, row 35.*

**Evaluate at the sizes the claim is about.** v2 aimed at play far above its training size,
yet its training never varied the size, and its record showed only partial transfer. The
experiment rule today rates at 1v1, 4v4, 16v16 and 64v64, and a winner must win at 64v64 and
lose at none of the smaller sizes.
*Source: model-audit.md, "Main findings", 1 and 2 (2026-11-21); arms-results.md, "How to
read it".*

**Try an idea for size transfer at evaluation before training for it.** Limiting each
ship's attention to its nearest ships, at evaluation only and with no retraining, was level
at 1v1 and 4v4 and won at 16v16 and 64v64 on every seed (by 256 Elo or more at 64v64). The
option is `ship_attention_nearest`, off by default. Training on mixed or unequal team sizes,
in contrast, lost at 64v64 on the one seed each was run.
*Source: queue.md, "Log", 2026-12-19 04:59; arms-results.md, rows 8 and 28.*

**Do not assume a component earns its place.** Over three seeds a model with no temporal block
(one block of six spatial layers) was level with the default at every size. A feed-forward
baseline with no attention, in contrast, lost by more than 1,000 Elo at 1v1.
*Source: arms-results.md, rows 26 and 50.*
