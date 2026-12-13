# Bases mode: specification (PROPOSAL, 2026-12-13)

A second game mode beside elimination: each team defends a main base and two satellite
bases, ships respawn in waves, and a team wins by destroying the enemy's main base. Written
against core 5f6ea05. Nothing here is built. Status of every item is one of:

- **Author**: decided by the author in the design conversation of 2026-12-13 (a first
  round, then answers to this document's first draft the same day).
- **Proposed**: this document's suggestion, awaiting the author.
- **Open**: needs a decision or a measurement (section 11).

Every number marked PROVISIONAL is a starting value with the measurement that sets it.

## 1. Goals

- A mode with objectives, so the two objective reward levels (`objective_progress`,
  `objective`; off today, `LearnConfig.objective_levels`) have something to pay.
- The feel of fighters attacking bombers: defended, armed targets with escorts.
- Attacking the main base first is possible but risky and rare (Author).
- Elimination is unchanged: with the mode off, the step, the observation and every trained
  checkpoint behave bitwise as on core.

Not goals for the first version: more than two teams, base movement, more ship types,
per-base auxiliary predictions.

## 2. The rules

### 2.1 Map and clock

| Rule | Value | Status |
|---|---|---|
| Arena | fixed circle, `arena_radius` 4,200 m, `zone_shrink_speed` 0; boundary damage as today | Proposed |
| Clock | 180 s (5,400 ticks), `clock_ticks` | Proposed, PROVISIONAL |
| Sides | a random axis per game; the two teams' layouts are point reflections through the centre | Proposed |
| Fields | drawn for one half and reflected through the centre (Author, to start), none overlapping a base's bubble (Proposed) | Author |

A fixed side with random fields would favour one team in any single game. Reflection makes
every game fair by construction, so a side's win rate in mirror self-play is a test (50%).

### 2.2 Bases

Each team has one main base and two satellites (Author). Bases never move.

| Property | Main | Satellite | Status |
|---|---|---|---|
| Position (along the axis from the centre, across) | 3,000 m, 0 | 2,000 m, +-1,500 m | Proposed, PROVISIONAL |
| Health per ship of the team's size | 1,920 | 1,440 | Proposed, PROVISIONAL |
| Health recharge | none | none | Proposed |
| Hit radius, core radius | 60 m, 50 m (large, Author) | 30 m, 25 m | Proposed, PROVISIONAL |
| Bubble (section 2.3) | yes, radius 400 m (large, Author) | none (Author) | Author; sizes PROVISIONAL |
| Turret (section 2.4) | yes | yes, weaker (Author) | Author |
| Collision | a ship touching the hit circle dies; the base takes no damage | same | Author (death); Proposed (no damage) |
| Visible | always, to both teams | always | Proposed |

Health scales with the team's size (Author), because with respawns a team's damage over a
game scales with its ship count. The unit: one ship firing on target every tick deals at most
8 x 30 = 240 points a second, so 1,920 per ship is 8 s of the whole team's unopposed fire on
an unprotected main base and 1,440 is 6 s on a satellite. These are closers, not fights: the
fight is getting there.

### 2.3 The bubble

The main base carries the ships' bullet deflector (Author): `core._deflect`, a circle that
turns a bullet entering it away from the centre. Its strength falls with each satellite
lost (Author). Two facts from the game as built shape this rule.

**A bullet fired from inside the circle is not turned** (lean/game/NOTES.md "Deflector",
tested in `test_deflector.py`). On a ship the circle is 24 m and this never matters. On a
base with a 400 m bubble it becomes the mechanic the author described as diving under the
bubble: a ship inside it hits freely, for about two seconds at 150 m/s before it must break
off or collide, and for all of that time it is deep inside the turret's range. This is the
risky main-first attack, and it needs no new rule.

**The ships' turn profile does not protect a still target.** The profile (`core.hump`) is
zero for a line through the centre and grows smoothly, so there is always a window of aim
that hits, and a base cannot dodge. Computed with the game's own `core.hit_widths` on core
(perfect aim at the centre, bullet spread 5 mrad per axis):

| Hit radius | Bubble | Largest turn | Hit width | Share of bullets hitting from 300 / 500 / 697 m |
|---|---|---|---|---|
| 12 m (a ship) | 24 m | 45 deg | 4.75 m | (the ships' rule, for reference) |
| 60 m | 400 m | 0 | 120.0 m | - / 1.00 / 1.00 |
| 60 m | 400 m | 22.5 deg | 35.2 m | - / 1.00 / 1.00 |
| 60 m | 400 m | 45 deg | 20.0 m | - / 1.00 / 1.00 |
| 60 m | 400 m | 90 deg | 10.7 m | - / 0.97 / 0.87 |
| 25 m | 200 m | 45 deg | 8.3 m | 0.99 / 0.90 / 0.76 |
| 25 m | 200 m | 90 deg | 4.5 m | 0.86 / 0.63 / 0.48 |
| 12 m | 200 m | 90 deg | 2.1 m | 0.51 / 0.32 / 0.23 |

(300 m is inside a 400 m bubble.) So under the ships' profile a large base is not protected
at all, and even 90 degrees on a ship-sized core still lets a quarter to a half through. The table assumes perfect aim, so
real shares are lower, but the bubble would not make standoff fire a bad plan.

**Proposed rule: a flat profile for bases.** The turn is one angle for every entering
bullet, away from the centre (a centre line turns to a fixed side). By geometry (not yet
run in the game), a bullet entering at offset b then passes R sin(turn + asin(b / R)) from
the centre, so the hit width is

    width = 2 R sin(asin(hit radius / R) - turn),   0 once turn >= asin(hit radius / R)

With R 400 m and hit radius 60 m the width is 120 m at no turn, 60 m at 4.3 degrees and 0
from 8.6 degrees. The window closes smoothly to nothing, so the strength is one number with
a full range:

| Living satellites | Turn | Hit width from outside | Status |
|---|---|---|---|
| 2 | 8.6 deg | 0 (only fire from inside hits) | Proposed, PROVISIONAL |
| 1 | 4.3 deg | 60 m (half) | Proposed, PROVISIONAL |
| 0 | 0 | 120 m (open) | Proposed |

The alternative keeps the ships' profile, under which a base this large has no protection
from outside (Open 1).

### 2.4 Turrets

Every base has a turret; a satellite's is weaker (Author). Each is scripted, aims at where its target is, and with
lead when fire control is up (Author); a ship sees a turret's aim and whether it is firing
(Author).

| Rule | Value | Status |
|---|---|---|
| Count | main: max(1, team size / 4); satellite: max(1, team size / 8) | Proposed, PROVISIONAL |
| Weaker (satellite) | never leads, and turns at half the main turret's rate | Proposed, PROVISIONAL |
| Gun | a ship's gun and bullets (`_fire`, one bullet a tick, hit damage 8); range read from `bullet_reach` at a still launch | Proposed |
| Target | the nearest living enemy ship its team sees, inside range; turrets of one base take different targets when there are several | Proposed |
| Aim | the turret's heading turns toward the aim point at no more than 90 deg/s; it fires when within 2 deg | Proposed, PROVISIONAL |
| Lead | main only: linear lead while at least one of its satellites lives; none after | Proposed; Open 3 |
| Destroyed | with its base | Proposed; Open 2 |

What the ships' own rules imply for turret fire (from the rules as written, to be confirmed
by the stage 4 tests):

- The nose armour blocks bullets within 30 degrees of the target's nose. A ship flying
  straight at a turret takes no damage from it.
- Without lead, a crossing ship is missed: its own deflector leaves a 4.75 m window and a
  bullet takes up to 0.4 s to arrive.
- So a turret without lead hurts only a ship flying straight away from it, and a turret
  with lead also hurts a ship crossing or turning away.

That gives the attack its shape. The run in is safe from the turret, the two seconds inside the
bubble are the damage, and the escape is the danger: deadly with fire control up, survivable
by turning once the satellites are gone.

### 2.5 Respawns

Dead ships return in waves (Author), in a zone of their own (Author).

| Rule | Value | Status |
|---|---|---|
| Wave | every 20 s (600 ticks), the same tick for both teams | Proposed, PROVISIONAL |
| Zone | a disc of radius 400 m centred 600 m behind the main base (away from the centre) | Proposed, PROVISIONAL |
| State | the standard spawn (full shield, half store, 145.3 m/s), nose toward the centre | Proposed |
| A wiped team | waits for its wave; a wipe does not end the game | Proposed |
| Limit | none | Proposed |

The mean wait is half the period. A longer period makes a death cost more and a wipe a real
opening; the period is the main lever on how decisive fights are.

### 2.6 The end

| Order | Rule | Status |
|---|---|---|
| 1 | A main base destroyed: the other team wins at once. Both on one tick: a draw | Author |
| 2 | At the clock: the team that destroyed more satellites wins | Author |
| 3 | Else: the team with the larger base-damage fraction wins | Author |
| 4 | Else: a draw | Proposed |

Base-damage fraction (Proposed): damage dealt to the enemy's three bases over their total
starting health, each base's damage capped at its health. It is the same number at every
team size.

## 3. The simulator

### 3.1 Bases as rows

Proposed: bases are rows of the ship arrays with new card types (`main_base`, `satellite`,
`turret`), placed after the ship slots. A base's row is also its first turret: its heading
is the aim and it fires from its own bullet ring. Only a base with more than one turret
(larger team sizes) has extra `turret` rows, at its position. This reuses the bullet ring, the hit
test, the deflector, the damage matrix and the rewards' ledger. A separate set of arrays
would need its own copy of each.

| Stage of `step` | Structure rows |
|---|---|
| `_fire` | each base and turret row fires by its turret's rule, a ghost when it does not (the ring is the clock) |
| `_fly` | skipped: position fixed, speed 0; the heading turns by the turret's aim rule |
| `_hit_test`, `_damage` | as ships: targets, with their own hit and core radius; no nose armour |
| `_deflect` | the main base's bubble, radius and turn per row, the turn from its satellites |
| `_boundary_damage` | none |
| `collisions` | ship against structure: the ship dies, the structure is unharmed; structure pairs skipped |
| `_shields` | health only falls; a structure is destroyed when it reaches 0 |
| `_end_check` | section 2.6 |
| new `_respawn` | at a wave tick, dead ship rows take a fresh standard spawn |
| `perceive` | structures always visible; they see enemies inside turret range (Open 4) |

What must change in the constants: `hit_radius` is already a per-type row; the deflector's
radius and turn are one value for every ship today (`HIT_MODEL`, `with_hit_model`) and
become per row, the main base's turn a function of the state. The profile (hump or flat) is
per type.

### 3.2 Settings and outputs

- `GameConfig.mode`: `"elimination"` (default) or `"bases"`. A Python setting, so each mode
  compiles its own static graph and elimination's graph is the one on core.
- `GameConfig` gains the mode's numbers (wave period, respawn zone, base layout, health per
  ship, bubble radius and turns, turret rate and tolerance), all read only under `"bases"`.
- `StepOut` gains `respawned` (E, N) bool. Base damage needs nothing new: it is in
  `hit_damage[attacker, base row]`.

### 3.3 Cost

At 4v4 the rows go from 8 to 14 (8 ships, 6 bases, each its own turret), and the
bullet-ship pairs of the hit test about threefold; at 64v64 from 128 to 192 (6 bases, 30
extra main turrets, 28 extra satellite turrets). The 4v4 tick is 0.735 ms for 4,096 games
today, so this is to be measured in stage 2 before any optimising.

## 4. The observation

Bases reach the model as map memory rows, like fields and the game token in its default
"cross" mode: keys and values in every spatial sublayer, never queries, no memory (Author).

- New `Obs.base` (E, B, BASE_FEATURES), `Obs.base_pos`, `Obs.base_heading`, `Obs.base_mask`.
  A row's heading is its turret's aim. The rotary code then shows a ship the aim in the
  ship's own frame.
- `BASE_FEATURES` (Proposed): kind (main, satellite, turret, one-hot), own or enemy, health
  fraction, bubble strength (turn over the full turn), lead on, firing on the last tick,
  hit radius and bubble radius over 1,000 m.
- Global columns added (Proposed): time left on the clock and time to the next wave (each
  over 60 s), own and enemy satellites alive (fractions), own and enemy base-damage
  fractions, own and enemy ships awaiting respawn (fractions). The zone columns stay and
  are constant in this mode.
- A dead ship's row is masked as today until its respawn.

Checkpoints: the game encoder's first Linear widens with `GLOBAL_FEATURES`, and a base
encoder is new. Proposed: a loader that widens the Linear with zero columns and starts the
base encoder's output at zero, so an elimination checkpoint plays the new mode exactly as it
would play with no bases in view. Tested by equal outputs on an elimination observation.

## 5. Learning

### 5.1 Rewards

Turn on `LearnConfig.objective_levels`. Every level stays zero-sum between the teams.

| Level | In this mode | Status |
|---|---|---|
| damage | ship against ship, as today. Turret damage to a ship is charged to that ship and credited to the turret's team, shared among its living ships | Proposed |
| kill_death | as today. A turret kill is credited the same shared way; a death on a base is a death with no attacker, the rule boundary deaths use | Proposed |
| objective_progress | the change in own base-damage fraction dealt minus the change in the enemy's, team-wide | Proposed |
| objective | +1/2 to the team for each enemy satellite destroyed, -1/2 for each of its own | Proposed |
| outcome | the result of section 2.6, as today | Author |

The win rule's order (main base, satellites, base damage) is the order of the three
team-wide levels (outcome, objective, objective_progress), so the weights between them
(`reward_weights`) are the one place the priorities are set (Open 5).

### 5.2 Returns across a death

Today a fallen ship's value on the team-wide levels is its living team-mates' mean and on
its own levels (damage, kill_death) is 0 (`returns.fallen_team_values`). Proposed:

- **Own levels:** unchanged. A death ends the life on these levels and the respawned ship
  starts a new one. The death penalty stays the cost of dying.
- **Team-wide levels:** unchanged while a team-mate lives. New case: the whole team is
  waiting. Then no row has a value, and the return passes through those ticks on rewards
  alone, V(t) = r(t) + discount x V(t + 1), up to the first tick after the wave.
- **Memory** (Author): a ship keeps its memory across a death. Its recurrent carry is held
  while it is dead and continues at its respawn. Resets stay per game.

### 5.3 Other pieces

- The critic's value supports for the two objective levels need ranges, measured as the
  others were.
- A game is up to 5,400 ticks against elimination's 3,934; at discount 0.9997 the outcome
  seen from the first tick is weighted 0.20. No change proposed; the objective levels carry
  the early signal.
- Auxiliary heads are unchanged. A bullet hitting a base is a hit for the hit head; a
  turret's bullet is an incoming bullet.
- The privileged record (`privileged_record`) gains every base's health and every turret's
  aim.
- Packed games: base rows are per game, laid out as the game rows are in "cross".
- Training start (Proposed): no scripted teacher knows bases. Start from an elimination RL
  checkpoint through the loader of section 4 and train by self-play with the league.

## 6. Scripted yardsticks

Two simple agents, for measurement, not as teachers (Proposed):

- **Rusher:** every ship flies at the enemy main base and fires. It measures whether
  main-first is too strong.
- **Dogfighter:** the current scripted agent, which ignores bases. It measures whether
  objectives matter.

## 7. Balance targets

Measured on trained agents in mirror self-play unless stated. All Proposed, PROVISIONAL.

| Measure | Target |
|---|---|
| Team 0's win rate | 50% within noise (fairness of the layout) |
| Games ended by a main base's destruction | 40% to 70% |
| Draws | under 5% |
| Winners that destroyed the main base with both satellites alive | 5% to 15% of wins |
| Rusher against a trained team | under 20% wins |
| Dogfighter against a trained team | under 20% wins |
| Share of ship deaths from turrets and base collisions | 10% to 30% |

## 8. What is recorded

Per game, for the evaluation and the panels: the end's rule (1 to 4), satellites destroyed
per team, base-damage fractions, the tick the main base fell, whether it fell with 2, 1 or 0
satellites alive, deaths per ship, deaths by cause (ship, turret, base collision, boundary),
ships waiting per tick. Ratings are per mode.

## 9. Build order

Each stage is a playable, trainable game with its own tests, and after each one elimination
is checked bitwise against core and the compile check is run.

| Stage | Adds | Wins by |
|---|---|---|
| 1 | `mode`, fixed arena, clock, sides, respawn waves, returns across a death | more kills at the clock |
| 2 | bases as rows with health and collision death, the base rows of the observation, the objective levels, the end rule | section 2.6 |
| 3 | the bubble and its link to the satellites | same |
| 4 | turrets, their aim and lead | same |

Stage 1 alone is a deathmatch and the cheapest test of respawns in the learner. Stage 2 is
where the tick's cost and the health numbers are measured; stage 3 the bubble's turns;
stage 4 the turret's rate.

## 10. Tests

- Elimination unchanged: states, observations, rewards and a short training run equal to
  core's with the mode off.
- Fair layout: reflecting a state through the centre and swapping teams gives the reflected
  step.
- Respawn: only at wave ticks, only dead ships, inside the zone, the standard spawn; a wiped
  team returns and the game goes on.
- Bases: never move; destroyed exactly at health 0; a ship touching one dies and the base is
  unharmed; no boundary damage; no recharge.
- Bubble: a bullet fired from inside is not turned; the hit width at 2, 1 and 0 satellites
  equals the formula; the turn changes on the tick a satellite falls.
- Turrets (main and satellite): nearest seen target; the turn-rate limit; no fire outside the tolerance; lead on
  and off with the satellites; no damage inside the nose armour.
- End: each of the four rules; both main bases on one tick.
- Rewards: every level sums to zero over the two teams on every tick; the objective levels
  match the damage matrix.
- Returns: the whole-team-waiting case against a hand calculation.
- Checkpoint loader: an elimination checkpoint gives equal outputs before and after
  widening.

## 11. Open questions

1. **Bubble profile:** the flat profile of section 2.3, or the ships' hump, which leaves a
   large base unprotected from outside?
2. **Turrets destroyed apart from their base?** Proposed no.
3. **Lead:** on while one satellite lives (proposed), or only while both do?
4. **Base sight:** do bases see for their team (proposed: inside turret range), which a
   turret needs to choose a target no ship has seen?
5. **Reward weights** between objective_progress, objective and outcome.
6. **Clock and wave period:** 180 s and 20 s are guesses; both set how long training takes
   to see an outcome.
7. **Mid-game comeback:** nothing in these rules helps the team that is behind. Wanted?

Answered 2026-12-13 (Author): fields mirrored to start; a respawned ship keeps its memory;
satellites have a weaker turret and no bubble; the main base and its bubble are large.
