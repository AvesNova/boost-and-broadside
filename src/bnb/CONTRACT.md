# Interfaces between the packages

The shared types and the calls between the packages, as the code has them. The types live in
`src/bnb/contract.py`; each package's notes (`NOTES.md`) say what is behind its calls. PyTorch 2.15,
plain code that also compiles. A change to a name or a shape here is a change to every package.

Sizes: `E` environments, `N` ship slots (both teams together, the largest total dealt), `K = 12`
bullet slots per ship, `F` fields, `T` ticks. Layout: batch first, features last, contiguous.
Units: metres, radians, seconds, ticks where stated.

## `src/bnb/contract.py`

```python
STICKS, POWERS, FIRES = 7, 3, 2  # joint action = stick * 6 + power * 2 + fire; JOINT = 42


def split_joint(joint): ...  # (...,) long -> (..., 3) long [stick, power, fire]
def join_action(action): ...  # (..., 3) long -> (...,) long


NO_PENDING = JOINT  # Obs.pending of a row whose pending action is not observed
LEVEL_NAMES = (
    "damage_dealt",
    "damage_taken",
    "kill",
    "death",
    "objective_progress",
    "objective",
    "outcome",
)
# each ship's own; the rest team-wide
OWN_LEVEL_NAMES = ("damage_dealt", "damage_taken", "kill", "death")
GAIN_LEVEL_NAMES, PAYMENT_LEVEL_NAMES  # the halves the aggression dial scales up, down
OBJECTIVE_LEVEL_NAMES = ("objective_progress", "objective")
level_names(objective_levels)  # -> the levels that train: all seven, or without the objectives
SHIP_FEATURES, GLOBAL_FEATURES, FIELD_FEATURES  # 25 scalars + 4 flags + type one-hot; 10; 2
GLOBAL_COLUMNS  # the game token's row: zone x, y, radius; next zone x, y, radius; stage time left; own, enemy alive
BULLET_SLOTS = 12  # also every bullet's life in ticks: the ring (slot tick mod 12) is its clock
GHOST, REAL, CONTACTED = 0, 1, 2  # State.bullet_state
```

Also here: `symlog`, `map_fields`, `whole_state`, `compile_graph` (shapes "static": a training
run's graphs, specialised to its sizes, a recompile an error; "dynamic": `compile_dynamic`, the one
place duck sizing is turned off and Python floats are folded as constants, for evaluation across sizes), `random_keywords` (a factory's generator keywords; compiled graphs draw from torch's
default generator).

Stick: 0 straight, then (1, 2) Sustain, (3, 4) Max, (5, 6) Snap (`bnb.game.card.LEVEL_NAMES`),
odd right and even left. Power: 0 coast, 1 dive, 2 climb. Fire: 0 or 1.

**`Constants`**: per-ship constants of one run, read by name (`constants["lift"]` or
`constants.lift`). A value equal for the whole lineup is a Python number; one that differs by
ship type is a row of the card's table `(C, T)` (one column per ship type), read through each
slot's type (`Constants.ship_type`, the state's `type`): `(E, N)`, an action table `(E, width,
N)`. The table is shared, never copied per slot. `bnb.game.core.ship_constants` builds it. Rule
constants other packages read by name (2026-11-28): `hit_width` (one per ship: the deflector
circle's band of hitting aim offsets, the same from every aspect), the aspect curve's
`nose_inner_sin` / `inverse_nose_width` (bullet armour) and `blame_inner_sin` /
`inverse_blame_width` (collision blame) for `core.aspect_factor(hit_cos, hit_sin, ...)`, and
the sight egg's `vision_ahead` / `vision_side` / `vision_behind` with `tracking_range`.

**`State`**: the whole game state, packed by block so per-field work is one operation per block.
Every quantity named in the `*_COLUMNS` tuples reads by name as a view, `state.x` being `(E, N)`
and `state.bullet_x` `(E, N, K)`; `state.replace(name=...)` replaces one.

| Block | Shape | Holds |
|---|---|---|
| `ships` | `(E, columns, N)` float32 | x, y, heading cos and sin, speed, angle of attack (and cos, sin), nose rate, energy (the store), shield, shield wait, cooldown, the cached medium (log index, gradient), velocity |
| `flags` | `(E, 3, N)` bool | alive, exists (fixed for an episode), fired (a real bullet last tick) |
| `identity` | `(E, 2, N)` long | team (0 or 1), type (index into the ship card) |
| `bullets` | `(E, columns, N, K)` float32 | position, direction, speed, the medium |
| `bullet_state` | `(E, N, K)` uint8 | GHOST (no damage; labels the hit head), REAL, or CONTACTED (touched a ship: no further contact, damage or label; flies on to the end of its 12 ticks) |

Beside the blocks: `constants`, `tick (E,)`, `fields (E, 5, F)` (x, y, radius, band width, target
ln n), `pending (E, N, 3)` long (the action the next tick applies), and with fog on `seen
(E, SEEN_COLUMNS, N)` (each ship as its enemy team last saw it) and `ticks_since_seen (E, N)`.

**`StepOut`** (one tick): `damage_taken (E, N)`, `died (E, N)`, `done (E,)` (a wipe; no clock),
`result (E,)` (0 or 1 the winning team, 2 both wiped, -1 not done), `shot_outcome (E, N, K)` (each bullet once: 1 hit an enemy
or 2 a team-mate at its first contact, 0 missed on its last tick; -1 otherwise) and `shot_tick`, `hit_damage (E, N, N)` [attacker, target]
(real bullets' damage and collisions', each ship's collision damage credited to the other ship of
the pair), `boundary_damage (E, N)`, `shield_restored (E, N)`.

**`Obs`**: one team's view; under fog an enemy row is its last-seen values.

| Field | Shape | |
|---|---|---|
| `ship` | `(E, N, SHIP_FEATURES)` | scaled scalars and flags (no position) |
| `pos`, `heading` | `(E, N, 2)`, `(E, N)` | metres, arena centre at 0; radians |
| `key_mask`, `own` | `(E, N)` bool | row may be attended (exists, alive); rows this view controls |
| `globals` | `(E, GLOBAL_FEATURES)` | `GLOBAL_COLUMNS` (2026-11-28): the zone now and at its stage's end (centre x, y, radius over 1,000 m), seconds to the stage's end over 60 s, the own and enemy alive counts (enemies not seen dead) as fractions of their teams' sizes (`GameConfig.count_encoding` "fractions"; ln of the counts under "logs") and ln of their ratio |
| `field`, `field_pos` | `(E, F, FIELD_FEATURES)`, `(E, F, 2)` | F may be 0; zero on a slot not in use |
| `visible`, `since_seen` | `(E, N)` | seen this tick; symlog seconds since seen |
| `pending` | `(E, N)` long | own living ships' joint pending action, else `NO_PENDING` |
| `field_mask` | `(E, F)` bool | the field slot is in use this episode (the model attends only these) |

## `src/bnb/game`

```python
GameConfig(...)                          # the default game (see src/bnb/game/NOTES.md)
reset(config, envs, team_sizes, generator, device) -> State   # team_sizes (E, 2) long, each >= 1
# The zone (2026-11-28): a function of the game's tick, no state; a game ends by a wipe only.
zone_circle(constants, seconds) -> (centre_x, centre_y, radius)   # any shape; the scripted agent's too
zone_at_tick(constants, tick) -> (centre_x, centre_y, radius)     # tick (E,) -> each (E, 1)
zone_stage_end(config) -> float          # seconds to the radius at minus the ramp (128.57 s)
longest_game_ticks(config) -> int        # the derived bound on a game's length (3,934 ticks)
boundary_distance(constants, tick, x, y) -> Tensor   # beyond the zone's edge, negative inside
deal(config, envs, slots, team_sizes, generator, device) -> State   # fresh states at a given N
take_deal(state, done, fresh, index=None) -> State   # re-deal the finished environments
draw_noise(config, envs, slots, generator, device) -> dict[str, Tensor]
step(config, state, action, noise) -> tuple[State, StepOut]
    # action (E, N, 3) long chosen this tick; the tick applies state.pending and stores action
    # as the new pending one (the one-tick delay, for every agent)
tick(config, state, action, generator) -> tuple[State, StepOut]   # draw_noise, then step
observe(config, state, team) -> Obs
visible_rows(config, state, team) -> Tensor   # (E, N) bool, Obs.visible
tracked_by_enemy(state) -> Tensor             # (E, N) bool, held by the tracking circle
sighted_by_enemy(state, tracked=None) -> Tensor   # (E, N) bool, in a living enemy's sight
field_edge_distance(centre_x, centre_y, radius, x, y) -> Tensor   # negative inside
```

## `src/bnb/scripted`

```python
ScriptedConfig()                         # the yardstick's values; .replace(name=value)
personas(config, envs, slots, generator, device, spread) -> dict | None   # None at spread 0
draw_uniforms(envs, slots, generator, device) -> Tensor              # (E, N, 2): flight, fire
act(config, state, team, persona, uniforms) -> Tensor
    # (E, N, 3) long, rows of other teams 0 (team None: both teams in one call); no memory
decide(...) -> tuple[Tensor, Choice]     # act, plus the Choice (Choice.joint: the BC teacher)
explain(config, state, team, persona) -> Choice
chaser_act(state, team, chaser=None) -> Tensor   # the memoryless floor
```

## `src/bnb/model`

```python
ModelConfig(); Policy(config)
Policy.initial_carry(envs, slots, device) -> Tensor        # (blocks, E, 1 + N, 4, state_width)
Policy.step(obs, carry, position_offset=None, reset=None) -> (logits, value_logits, carry)
    # logits (E, N, 42), value_logits (E, N, value_levels, BINS)
Policy.sequence(obs, carry, reset, position_offset=None) -> Sequence
    # obs fields have a leading T, reset (T, E) bool; a Sequence (NamedTuple): logits,
    # value_logits, next-state logits (T, E, N, 5, BINS), hit logits (T, E, N, 3), the final
    # carry, incoming-hit logits (T, E, N, 3), damage logits (T, E, N, 31), seen logits
    # (T, E, N, 2), the ships' trunk tokens (T, E, N, width)
next_state_target(config, state, next_state, step_out, tick_length, sighted) -> Tensor
    # (E, N, 8): 5 next-state columns, 2 incoming damage columns, the seen label
    # (ModelConfig.next_state_horizons beyond one tick: the head has 5 columns per horizon and
    # the learner's record 5 more per longer horizon, src/bnb/model/NOTES.md)
```

How a network acts (shared by the learner and the evaluator), `src/bnb/model/agent.py`:
`agent_step(forward, bf16, view, carry, offset, generator) -> AgentStep` (joint, logits,
value_logits, carry: the one agent tick of training's live policy, the league's networks and the
evaluation runner), `network(policy) -> Network` (a weightless template plus weights),
`network_step(network, view, carry, offset, generator) -> AgentStep` (agent_step with its
weights), `seat_view`, `sample_joint`, `reset_carry`, `precision`. The model reads these `Obs` fields: `bnb.model.policy.OBS_FIELDS`.

## `src/bnb/learn`, `src/bnb/train.py`, `src/bnb/eval`

```python
collect(config, game_config, policy, opponent, state, carry, ticks, generator, *, compiled, store, segment) -> Rollout
update(config, policy, optimiser, data, *, teacher_weight, cloning, step_index, generator, compiled, gradients, diagnose_heads) -> dict[str, float]
Evaluator(Store(path), GameConfig())     # ensure / adaptive / report / elo (src/bnb/eval/NOTES.md)
```

The reward levels are `bnb.contract.LEVEL_NAMES`; those that train are
`LearnConfig.level_names` (`level_names(LearnConfig.objective_levels)`, the objective levels off by
default), and `ModelConfig.value_levels` is their count (bnb.train sets it); hit classes 0 missed, 1 enemy, 2 team-mate. The
BC teacher is `bnb.scripted.decide`'s `Choice.joint`, its distribution over the 42 joint actions
(flight x fire), recorded as it is.

## Rules

Full-word names; docstrings that state the contract; comments only for a non-obvious reason. No
Python loops over ships, bullets or components. Tests name the failure they catch and run on the
CPU in seconds. Each package keeps a short `NOTES.md`: what it is, its entry points, its key
numbers, what is open.
