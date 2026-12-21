---
covers: [lean/scripted/opponent.py, lean/scripted/paths.py, lean/scripted/parameters.py, lean/scripted/chaser.py]
reviewed: 2026-12-21
---

# The scripted opponent

The scripted opponent is a hand-written agent with no learned part. It has three jobs. It
is the yardstick that anchors every rating ([Evaluation](evaluation.md)). It is the teacher
of the behaviour-cloning stage ([Learning](learning.md)). And it and its personas are
members of the league the policy trains against ([The league](league.md)). The code is in
`lean/scripted/opponent.py`; `lean.scripted.explain` is one decision from top to bottom.

## What it decides from

It makes one decision per living ship per call, for both teams in one call when asked.
Three limits define it.

- **It sees what its team's observation carries.** It reads its own ships from the state
  and every enemy through `lean.game.core.enemy_view`, the last-seen record. A hidden enemy
  is carried forward from its last sighting by `lean.scripted.opponent.dead_reckon`: it
  keeps its last speed and nose rate for a short time, then flies straight.
- **It has no memory.** Its only link to the past is the pending action in the state,
  which the observation also carries. A decision is therefore a function of the
  observation, so the teacher's label is a function of what its student sees.
- **It holds no ship numbers.** Speeds, ranges and turn rates come from the game's
  constants (`lean.scripted.parameters.ScriptedConfig` has none), and the hit worth of a
  shot comes from the game's own `lean.game.core.hit_damage`. A change to the ship or the
  rules reaches the opponent without an edit.

## One decision

The opponent looks a short time ahead, scores what each candidate turn leads to, and turns
the scores into probabilities.

<!-- generated: scripted-look-ahead -->

1. **Start one tick on.** An action chosen now is applied after the pending one. So the
   own ships are first flown one tick under their pending action by the game's own
   `lean.game.core.flight_tick` (`lean.scripted.opponent.after_pending`). Enemies start
   from where they are seen, since their pending action is not observed.
2. **Pick the enemies.** Each ship scores against its nearest known enemies
   (`lean.scripted.opponent.nearest_enemies`). A hidden enemy counts as farther away the
   longer it has been unseen, weighs less, and is dropped past a cutoff.
3. **Fly the candidates.** `lean.scripted.paths.predict` gives every ship's position, nose,
   speed and store at each look-ahead point for each of the stick candidates. It reads the
   game's tabulated steady flight (`lean.game.core.steady_lookup`) and follows the nose's
   lag, so the turn levels differ in onset and a hard turn shows its speed loss.
   Enemies are flown the same way, as their own candidates.
4. **Score every pairing.** For each scored enemy, every pair of my candidate and his
   candidate gets two scores at each point, mine and his
   (`lean.scripted.opponent.pair_tables`). The terms are my gun on him, his gun on me,
   angular advantage, energy advantage, a predicted collision, and the engagement range.
5. **Collapse his reply.** His candidates are weighted by a softmax of his own scores, and
   my candidate's score is a soft mean of my scores over them
   (`lean.scripted.opponent.collapse`). The `reply_temperature` row says how sensible a
   reply to expect, and `caution` leans the mean toward his replies that hurt me most or
   that suit me.
6. **Add what concerns only me.** Speed away from a preferred speed, the zone's edge, a
   slow medium, cover behind a field's core, and contacts with the nearest team-mates
   flying their pending actions. With no enemy known, a preference for energy and a gentle
   turn toward the freshest last-seen position take over. The pending stick gets a bonus
   (the `stickiness` row).
7. **Choose.** The stick is a softmax over the candidates' scores. Power is chosen apart
   from it, by a softmax over the ship's own speed, energy and store on a longer look
   (`lean.scripted.opponent.power_scores`). The flight distribution is their product.
8. **Fire.** The trigger's probability comes from the shot that would leave on the next
   tick: the aim against the lead point, the range, whether the expected hit is worth
   firing, and whether a team-mate is in the line. The gun must be ready on that tick.

The result is a `lean.scripted.Choice`. Its `joint` is the full distribution over the
joint actions, flight times fire. `lean.scripted.sample` draws an action from it with one
uniform number for the flight and one for the trigger. That draw and the persona are the
agent's only randomness.

Returning the whole distribution matters for training: the behaviour-cloning target is the
teacher's distribution, not one sampled action.

## The score second

Every term is in one unit, the score second: one second of a full gun solution, with my
nose on his lead point, in range, the hit at full worth. A weight says what one unit of
its term is worth against that. The gun's own weight is one by definition. The terms are
summed over the look-ahead points with weights that discount later points
(`lean.scripted.opponent.time_weights`).

## Parameters and personas

Every parameter is a named row of `lean.scripted.parameters.PARAMETERS`: its default, the
game constant it is a multiple of, and the law its personas are drawn by. The yardstick
reads the defaults as Python numbers.

A persona is one ship's own set of rows. `lean.scripted.personas` draws every sampled row
of every ship independently around the config's value, inside a box whose size is the
row's width times a spread between zero and one. At spread zero it returns nothing and the
ships are the yardstick. Rows with the law `fixed` are never drawn.

<!-- generated: scripted-parameters -->

## Two forms of the pair stage

On a CUDA device the pair scores and their collapse run as one Triton kernel
(`lean.scripted.kernels.pair_scores`, behind `lean.scripted.kernels.USE_KERNEL`).
Elsewhere `pair_tables` and `collapse` compute the same scores in plain PyTorch.

## The chaser

`lean.scripted.chaser_act` is a much weaker baseline. It points at its nearest known
living enemy and fires when the nose is on it and it is in gun range. It has no lead, no
power management and no randomness.

[Lessons: the scripted opponent](../lessons/game-and-scripted.md#the-scripted-opponent)
records what the look-ahead agent replaced and what was dropped on the way.
