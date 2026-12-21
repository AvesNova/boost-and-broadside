---
covers: [docs/rewrite/]
reviewed: 2026-12-21
---

# Game and scripted opponent

Sources and conventions: see the [index](index.md).

## The game and its physics

**Check that the physics offers a choice before building tactics on it.** The scripted
agent was to choose between a radius fight and a rate fight. Turn measurements of the flight
model ported from v2 showed that one speed, the corner speed, won nearly every kind of turn,
so there was nothing to choose. The flight model was redesigned on 2026-11-23, and the order
it must give (tightest sustained turn, then best sustained rate, then corner speed, slowest
to fastest) is held as a test in `lean/game/tests/test_flight.py`.
*Source: turn-performance.md, "Answer" (2026-11-22); core-decisions.md, "Flight physics:
agreed direction".*

**Fly a rough version before polishing it; several flight features were removed the day
they were built.** Automatic flaps, a second set of design inputs and a thrust lapse were all
built and removed on 2026-11-24; the flaps went after the aircraft flew well with them off.
The first set of design inputs was also ill-conditioned (the notes give 335), because speeds
and sustained turns depend only on ratios of power to drag, so nothing set the level until a
climb rate became an input.
*Source: core-decisions.md, "Design profiles" and "Simpler flight and design".*

**Score a swept contact on the tick of first touch, not on the tick of closest approach.**
With both ships turning, the closest approach of the per-tick straight moves could fall in
two ticks or in none: per 256 games of 4v4, fast passes were scored twice 1 to 4 times and
missed 1 or 2 times. The first-touch rule needs no state and scores every pass once
(`lean/game/tests/test_collisions.py`).
*Source: core-decisions.md, "Nose cone and collisions" (resolved note) and "Collisions at
first touch" (2026-11-26).*

**Test that swapping the teams mirrors the result.** In v2, identical controllers on both
sides gave team 1 a score of 0.536 over 8,192 games, about five standard errors. The cause
was a tie rule: simultaneous hits went to the lowest ship index. The test today is
`test_swapping_teams_mirrors_the_outcome` in `lean/game/tests/test_invariants.py`.
*Source: sections/seat-symmetry-notes.md (2026-11-02).*

**Let the game label its own shots.** v2 trained its shot head by flying hypothetical shots
again in the learner, about 26,700 compiled calls per update. Today every ship writes one
bullet per tick, real or ghost, and each reports its first contact. The prototype had one
trap: the parked ghosts of a fresh deal labelled ships that flew past in the first 12 ticks,
so fresh slots now start as `CONTACTED` and never label.
*Source: simplification.md, "L2" and "R8"; core-decisions.md, "Ghost-only bullets"
(2026-11-27).*

**Keep tunable game numbers as rows of a constants table, not as floats traced into the
compiled graph.** Hit radius, hit damage, spread and the deflector's numbers are rows of
`HIT_MODEL` and change between calls through `with_hit_model`, with no recompile. v2 made live
tuning possible by computing every branch on 0-d tensors, in the play shell only.
*Source: core-decisions.md, "Bullet deflector and the runtime hit model" (2026-11-27);
simplification.md, "R2".*

**Watch replays; aggregate statistics did not show how games were being won.** Replays
showed duels ending in nose-to-nose fire and collisions. Nose armour against bullets
followed on 2026-11-28. The tail-chase share of bullet hits at 1v1 was 4.9% under the old
rules and 75.7% for the yardstick under the new ones.
*Source: core-decisions.md, "Game rules 2026-11-28" (table in sections/rules-12/tables.md).*

**When two mechanisms measure the same, keep the one with fewer numbers.** The bullet
deflector went through three forms in two days: a push at closest approach, an egg around
the ship, then a circle. The circle cost the same as the egg within noise (0.735 ms against
0.738 ms per tick) and replaced a 17-point table of hit widths with one number.
*Source: core-decisions.md, "The egg deflector" (2026-11-27) and "Game rules 2026-11-28".*

## The scripted opponent

**Before tuning a mechanism, measure whether it is ever reached and whether it changes the
action.** A screening found most sampled parameters had no effect on skill, and one rule
acted on 5 of 98,014 stored ship states. Deleting the unreached mechanisms cut about a
quarter of the call's operations with skill unchanged.
*Source: author-review-2.md, S4 to S6 (2026-11-24, status 2026-11-25); scripted-reach.md,
"Trim".*

**A manoeuvre that lowers skill at every setting may be built wrong: fix it, measure again,
and delete it if it still gains nothing.** The lead turn and the yo-yo both took the nose off
the gun inside gun range. Once fixed, neither scored above the yardstick at any setting, and
both were deleted on 2026-11-25. The review also found the yo-yo's control signal saturated
(mean -0.97), with other parameters tuned around the saturated value.
*Source: lead-turn-yo-yo-review.md, "Verdict" (2026-11-24); author-review-2.md, S2 and S3.*

**Make every scripted parameter a multiple of the ship's own performance.** Speeds are in
corner or stall speeds, distances in gun ranges or turn radii, times in the time to turn 90
degrees. A parameter set then carries across aircraft and time scales, and varied opponents
are drawn around 1. The header of `lean/scripted/parameters.py` states the rule.
*Source: core-decisions.md, "Scripted BFM (2026-11-23 night)".*

**Give the scripted agent the game's numbers; do not let it infer them.** v2's agent
inferred its mode and ship set from the observation (map size in gun ranges, gravity, type
count). The first scripted agent of the rewrite had the arena radius fixed at 4,200 m in its
own settings, so it steered wrongly at any other size. Today it reads the game's constants.
*Source: simplification.md, "R3"; lean-review-2026-11-23.md, finding 4.*

**A teacher's label should be a function of what the student observes, and its only
randomness the sampling of its own action distribution.** That distribution over the 42 joint
actions is the behaviour-cloning target. Random switches, keyed draws and the agent's private
memory were dropped; its stickiness reads the pending action, which the observation carries.
*Source: core-decisions.md, "Scripted opponent" under "Deliberate changes to v2"
(2026-11-22) and "Scripted look-ahead" (2026-11-26).*

**A teacher that never uses a resource gives the clone no prior for the states that need
it.** The author won a two-circle fight against the scripted agent by banking speed in a
climb and spending it later, so the agent was rebuilt to use the energy store. A parameter
search then moved the other way, toward less store and less climb; the author's review
accepted that spending early wins as the game's character.
*Source: core-decisions.md, "Scripted BFM (2026-11-23 night)"; author-review-2.md, S1 and
S7.*

**Measure the cost of a design before relying on the estimate.** The look-ahead agent that
replaced the rule-based one was estimated at about 13% of the policy's forward time and
measured at 72%. A per-type table of steady flight brought it to 25%.
*Source: core-decisions.md, "Scripted look-ahead" (2026-11-26) and "Round 3".*

**Choose the teacher for what a student can copy, not for peak skill.** After the first
behaviour-cloning run the student flew like the teacher but hit about half as often. Skill
rose with the width of the firing window, so the teacher became the widest window within about
20 Elo of the best (`fire_tolerance` 10). That change moved the 1000 Elo anchor: ratings
against the earlier yardstick do not carry over.
*Source: sections/dry-run-2026-11-28.md, "BC (item 16)"; core-decisions.md, "The scripted
trigger" (2026-11-29).*
