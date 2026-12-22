---
covers: []
---

# Model and training

Sources and conventions: see the [index](index.md). Results of the rated experiments are on
the [evaluation page](evaluation.md).

## The model

**Check an initialisation against both the paper's text and its released code.** v2's
recurrent block was initialised with neither: its decay gave memory half-lives of 0.1 to 4.8
ticks, against 6.6 to 693 in the Griffin paper. The paper's text and the official code also
disagree with each other, by a factor of 8 in the exponent. Today the range is set by
`retention_low` and `retention_high`.
*Source: core-decisions.md, "Deliberate changes to v2", Model (2026-11-22);
provenance-check.md, section 4.*

**Keep the set of tokens the same in training and in evaluation.** A trained v2 model used
its unmasked placeholder tokens (absent zone slots) as a place to put attention, and masking
them at evaluation cost over 300 Elo. The note that measured it adds that this shows
dependence, not that an explicit sink would do better. A related trap: a token given no
position is not absent, it sits at the origin.
*Source: model-audit.md, "Lessons to carry into the rewrite", 3 and 4 (2026-11-21);
sections/model-audit/history-model.md, L4.*

**Do not build a rotary ladder on powers of two along the world axes.** v2's ladder aliased
exactly at its coarsest period, 8,192 m. Today successive bands are turned by the golden
section of 90 degrees, so no band's axes repeat another's, and the reach is a fixed multiple
of the arena radius (a test in `src/bnb/model/tests/test_model.py`).
*Source: model-audit.md, the same list, 5; sections/model-audit/history-model.md;
core-decisions.md, "Landed 2026-11-25".*

**Size the inputs for the game that is played.** v2 coded positions in a 236 km frame with
a random offset, for a 7.8 km arena: the codes were sized for 62 km maps that were no longer
played. That needed an 8-level position code, rotary bands up to 340 km and a set of float32
precision fixes.
*Source: simplification.md, finding 3 and "R7"; model-audit.md, "Main findings", 5.*

**A diagnostic that improves is not play that improves.** A correction to the attention
logits restored the game token's share of attention at 64v64 (0.07 to 0.32), as intended,
and the corrected model played worse there. It was dropped.
*Source: queue.md, "Log", 2026-12-01 22:50.*

## Training

**Put every loss term in one unit and fix the coefficients; do not tune them in a loop.**
Every term is a cross-entropy in nats or uses normalised advantages, so v2's loop that
retuned weights from measured gradient shares went, and the shares stayed as a diagnostic.
Two findings from v2 argue for this: short CPU runs gave the wrong ordering of gradient
shares, and a large critic share of the trunk gradient hurt play (run 756: live Elo 530
against 913).
*Source: core-decisions.md, item 7.5 (2026-11-23); model-audit.md, "Lessons to carry into
the rewrite", 6 and 12; decisions.md, "Findings from feat/resim-shot-labels".*

**Chain returns across the consecutive segments of one environment.** A literature review
of the recipe found a bug on the way: returns were cut and bootstrapped at every 128-tick
segment although an update's four segments per environment are consecutive. v2 had a
related failure, a long-horizon outcome that drifted when bootstrapped every 128 ticks at
discount 1 (run 737). Today `join_segments` in `src/bnb/learn/returns.py` lays the segments end
to end.
*Source: core-decisions.md, "Answers from the author review, follow-ups and sections 7 to 8"
(2026-11-23); model-audit.md, the same list, 8.*

**Decide what a dead ship's value is.** In an elimination game a dead ship's outcome target
decayed with every tick after its death, so dying early on a losing team avoided most of the
loss. For a ship that died 100 ticks before a win worth 10, the target at its last living
tick was 0.462. Today the ship takes the mean value of its living team-mates
(`fallen_team_values`) and that target is 9.704.
*Source: sections/correctness-review-2026-11-28.md, finding 1; core-decisions.md, "Author
decisions 2026-11-28".*

**Gate a schedule on a count of games as well as a rate.** In one RL run the teacher term
was never on. In the first update the win rate against the teacher read 1.000 from the few
games short enough to finish, and that tripped the gate for good. The gate now also
needs `teacher_gate_games` decided games.
*Source: queue.md, "Log", entry "arm 3 RL at update 43" (the entry carries only a time;
about 2026-11-29).*

**A floor or clamp that binds silently rescales the signal; log how often it binds.** In a
v1 run a floor of 1.0 in the return scaler bound 8 of 12 components on every update and
suppressed one critic's gradient by four orders of magnitude. The learner's notes today
describe range monitoring of each value level (the share of targets clamped at the outer
bins).
*Source: model-audit.md, the same list, 7; sections/model-audit/history-learner.md.*

**In self-play, train on both teams' views.** The original code computed the second team's
view every step so that it could act, and trained on neither its actions nor its values:
the forward was paid for in the rollout and the learning was not had. Today the self-play
share of the environments (`self_play_share`) trains both sides.
*Source: yemong-review.md, "Deep dive 4a: rollout loop and ego_pass", finding 1 (2026-10);
core-decisions.md, "Learner and league" under "Deliberate changes to v2".*

**Recompute nothing per epoch that does not change within an update.** Recomputing
advantages and value targets every epoch cost about 25% of loop throughput, for evidence the
literature review called weak; v2 also rebuilt its label codes for every micro-batch of
every epoch. They are computed once per update.
*Source: core-decisions.md, "Learner" (2026-11-23); simplification.md, "L3".*

**Rate the averaged weights, and know how far they lag.** Before v2, both weight averages
beat the live policy about 3 games in 4 by 34M steps. But an average lags: in behaviour
cloning the average trailed the live weights by 1,262 Elo at 10M steps and by nothing from
70M, which first looked like a bug. A later test of eight averaging choices found none that
stood out.
*Source: decisions.md, "Findings from feat/resim-shot-labels"; queue.md, "Log", 2026-12-01
22:50 and 2026-12-16 16:05.*

**Sweep the learning rate early.** RL ran at 3e-4 from the first runs until mid-December.
A sweep then ordered the rates 1e-4, 2e-4, 3e-4, 6e-4 from best to worst on both seeds, and
5e-5 was worse than 1e-4; the log's reading was that 3e-4 had been too high from the start.
At 100M steps the pooled gaps are still inside seed noise by the experiment rule. The code
default (`learning_rate` in `src/bnb/learn/config.py`) is 3e-4.
*Source: queue.md, "Log", 2026-12-15 19:05 and 2026-12-16 10:35; arms-results.md, rows 37,
40, 41 and 44.*

**Compare a schedule change at equal steps.** A branch with a learning-rate cool-down beat
its starting checkpoint by 114 Elo at 4v4 and was logged as a big win. Against a control
trained for the same number of steps the gain was 25 Elo: most of the gap was the extra
training.
*Source: queue.md, "Log", 2026-12-16 00:35 and 03:00.*

**Check that a new control changes behaviour before spending seeds on it.** The aggression
dial scales each ship's rewards and tells the network the setting. Trained at 0.5 to 2, and
then at 0.25 to 4, it changed shooting and win rates by little more than the checks' own
repeat spread, and rating fixed settings over the whole pool found none reliably stronger
than neutral. Critics that learn the scaled rewards, and a weight per reward level, did no
better.
*Source: queue.md, "Log", 2026-12-19 23:55, 2026-12-22 01:30, 02:30 and 12:25 (the last three
at commit 4977e1d5).*

**A large loss is not always a bug: audit the code, then question the design.** The
experiment that gave the critic the full state lost by 334 to 1,025 Elo. An audit traced the
records, the geometry and the gradients and found no implementation bug. It did find design
reasons, one being that each ship's critic saw the world from its own frame, so team-mates'
values of one outcome disagreed.
*Source: queue.md, "Log", 2026-12-18 10:55; arms-results.md, row 7.*

## The league

**Check that fixed capacities let the sampler reach the shares it asks for.** With a fixed
row capacity per network member and none for the scripted agent, 852 of 1,024 league games
were scripted while the pool held one snapshot, and no network member could pass 8.4%
whatever the sampler asked. The two-level league replaced it on 2026-11-28. A later gap
between asked and dealt shares was not a bug: capacity comes in whole slots, and games
against hard opponents last two to three times longer.
*Source: core-decisions.md, "The two-level league"; queue.md, "Log", entry "item 32 done"
(about 2026-11-30).*
