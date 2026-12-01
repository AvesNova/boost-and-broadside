# lean/model

The policy network: v2's model maths with the decided changes (author review, 2026-11-23).
Reasons: `docs/rewrite/model-audit.md`, `docs/rewrite/literature-model-choices.md`; decisions:
`docs/rewrite/core-decisions.md`; history: `docs/rewrite/core-worklog.md`.

## Entry points

- `Policy(ModelConfig())` (`policy.py`): `initial_carry`, `step(obs, carry, position_offset, reset)`
  (one tick, rollout) and `sequence(obs, carry, reset, ...)` (T ticks, the learner). One code
  path; `step` is T = 1. Inputs are `lean.contract`'s feature counts. Outputs are per ship:
  42 policy logits, `value_levels` value levels x 63 bins (3: the learner's, lean.learn; 5 with
  the objective levels); `sequence` returns a `Sequence` (NamedTuple)
  that also holds the next-state logits (5 x 63), the hit logits (3), the incoming-hit logits
  (3), the damage logits (31) and the seen logits (2).
- `priors.py` + `priors.json`: the categorical heads' measured marginals, their initial
  biases (queue item 25).
- `agent.py`: how a network acts, shared by `lean.learn`'s rollout and `lean.eval`'s runner:
  `Network` (a weightless `Stepper` template per architecture plus weights; new weights are new
  data, so no recompile), `agent_step` (the one agent tick: precision, forward, the joint
  action's sample; returns an `AgentStep`) for training's live policy (`Policy.step`) and every
  `Network` (`network_step`), `sample_joint`, `seat_view`, `precision`, `reset_carry` (the
  evaluation runner's; training passes the step `reset`), `routed_step` and `merge_routed`
  (capacity routing: each network on its own W rows, then one merge).
- `temporal.py` (`Temporal`), `scan.py` (`linear_scan`: the recurrence in one pass, a custom
  operator with Triton kernels forward and backward on the GPU, a loop on the CPU, float32),
  `gru.py` (`gru`: the GRU alternative, a custom operator with a loop over the ticks forward
  and backward, plain operations at one tick), `position.py` (position codes, `Rotary`, `BodyFrame`),
  `value.py` (`symlog`, `symexp`, `buffered_centres`, `hl_gauss_targets`, `decode_value`,
  `value_bin_centres`).
- `next_state_target(config, state, next_state, step_out, tick_length, sighted)` makes the
  next-state record of one game step (collect records it: the next-state columns, the incoming
  damage by kind, the seen label); `next_state_cross_entropy` is the loss.
- `geometry.py`: categorical supports (`GeometryColumn`, the circular supports, `SupportTable`
  and their HL-Gauss targets).

## Shape

Width 128, 2 blocks (each one temporal sublayer, then two spatial), 2 heads of 64, MLPs 4 x
width, heads hidden 256, map memory width 64. Trunk tokens `[game, ship 0 .. N-1]`; fields are
keys and values only. Carry `(blocks, E, 1 + N, 4, state_width)` float32: per token the
recurrent state and the convolution's last three inputs (`state_width` = `recurrent_width`,
default `width`). **2,215,305 parameters** (queue item 27; 2,378,687
before, with the pair head's 148,217 and the map edge's 49,471, and 3 ship and -1 field input
columns since); until queue item 25 2,301,906. The speed of the whole loop is in
`lean/learn/NOTES.md`.

## The pieces

- **Encoder:** per kind (ship, game, field) `gelu(norm(Linear))`, then a shared Linear and norm.
  The game token = `Obs.globals` (`contract.GLOBAL_COLUMNS`, 10: the zone now and at its
  stage's end, the time to the stage's end, the own and enemy alive counts as fractions of
  their teams' sizes and ln of their ratio; `GameConfig.count_encoding`) + the position code
  of the map centre (the origin, offset like any token). A checkpoint from before 2026-11-28
  (3 globals) does not load: the game encoder's first Linear changed width.
  A ship = `Obs.ship` + fog pair (`visible`, `since_seen`) + position code of `pos + offset` +
  the pending action as an embedding (row 42 = none, a zero row). `Obs.ship` has 25 scalars:
  the last four the local counts of allies and enemies near the ship (lean.game.core
  `local_counts`); the medium at the ship (ln n and its world-frame gradient) added in item 27, so the model sees the field it is in directly (until then only through
  attention to the field rows and its own speed), and the zone distance unclipped (symlog);
  a field row is its radius and ln n (the band width, the same on every field, dropped).
  lean/game/NOTES.md "Feature scales" has the scales.
- **Spatial:** pre-norm attention of the trunk tokens over trunk tokens and fields in one
  softmax, an element-wise sigmoid gate after the values are rotated back, a gated MLP. No
  biases, no null key. A field slot with `Obs.field_mask` False and a ship row with key_mask
  False are -inf keys; the game token is always a key, so a query has one with no field in use.
- **Temporal:** Griffin's recurrent block (4-tap causal convolution, RG-LRU) by
  `linear_scan` (core-decisions "The training-path fixes"), then a gated MLP. Resets and masks are folded into decay and update. A state
  starting from zero takes its first input at scale 1 (recurrentgemma's rule), which makes
  `step` and `sequence` agree without a flag in the carry.
- **GRU alternative** (`ModelConfig.recurrence = "gru"`, train.py `--recurrence gru`): the
  RG-LRU's gates and decay replaced by a GRU cell (torch.nn.GRU's equations and
  initialisation) on the convolved input; the convolution, gate branch, output projection,
  MLP, attention and heads unchanged. The carry is zeroed before a reset tick and after a
  masked one, as the RG-LRU's. `sequence` runs `lean.model.gru`'s operator (one opaque node
  in a compiled graph: a Python loop over the ticks, forward and a hand-written backward);
  `step` is plain operations (vmapped by the league, fused when compiled). Parameters
  (`parameter_counts`): RG-LRU 2,215,305 (recurrent cells 66,304), GRU at state width 128
  2,347,145 (198,144); GRU at `--recurrent-width 89` 2,214,779, the RG-LRU's count.
- **Initialisation:** recurrentgemma's rule for all six residual blocks (input projections
  N(0, 1/fan_in), outputs N(0, s/fan_in) with s = 2/6, RG-LRU decay a^8 uniform in
  [0.9, 0.999]); heads' last layers orthogonal 0.01 (per column block); the policy head's
  bias 0, every categorical head on an observed target at the log of its measured marginal
  (queue item 25, Lin et al. 2017's prior bias: `priors.py`, `priors.json`), the hit and
  incoming-hit heads' at their measured class shares. The critic's levels start uniform
  (bias 0, author 2026-11-29): their targets are bootstrapped lambda-returns, whose marginal
  is not the measured finished-game one; the outcome level's measured marginal started arm
  3's BC at 8.6 nats against uniform's 4.14 (`Policy.initialise_priors`).
- **Rotary** (`position.Rotary`): ten bands, periods 64 m x 2^k (the coarsest, 32.8 km, is the
  first above twice the 8.4 km map diameter, so it alone tells apart every separation), band k
  turned k x 55.62 degrees (an irrational share of 90), heading harmonics 1 and 2; 22 of each
  head's 32 pairs (68.75%). Rotary uses true positions. The finest band clears one tick's
  motion (two ships closing at 335 m/s move 22.4 m a tick; a 64 m band aliases below 44.7 m).
  Fields carry their centre and a heading toward the arena centre.
- **Body frame** (`ModelConfig.body_frame`, off by default; branch `se2-47`): in place of
  the rotary angles, a representation of the planar rigid motions on each head, in GTA's
  style (Miyato et al. 2024): a token's pose acts on its query, key and value, the inverse
  of the query's pose on the attended sum, so a score reads only the key's pose in the
  query's body frame and a message arrives in the receiver's body frame. Headings snap to a
  ring of 12 directions; 4 bands (64, 512, 4,096, 32,768 m: the rotary ladder's ends, ratio
  8). Per band a head holds one plane (2 dimensions) per antipodal pair of directions,
  rotated by the position's phase along that direction; the heading turns the ring
  cyclically (one gather per token). 24 pairs, 48 of a head's 64 dimensions (75%). Cost per
  token O(head width); no per-pair matrix. The game token has a position (the origin) and
  no heading: its ring is averaged. Fields head towards the origin, as before. No
  parameters of its own (2,215,305 either way); a checkpoint loads under either setting
  but was trained for one. Section "Body frame: measurements" below.
- **Position codes** (`ModelConfig.position_code`): "fourier" (default, 3 directions x 6 periods
  64 m to 20 km), "grid_cells" (an experiment arm), "v2_codes". The random position offset's range
  is the code's coarsest period (`draw_position_offset`).
- **Heads:** `last(gelu(norm(first x)))`. Group 1 (every tick): policy and value. Group 2
  (`sequence` only): next state, hit (the shooter's: missed, hit an enemy, hit a team-mate),
  incoming hit (the target's: none, a bullet, a collision on the step), damage (of a step
  with a hit) and seen (in an enemy's sight after the step).

## Next-state head

63 bins per column, HL-Gauss cross-entropy (sigma 0.75 bin widths in bin space), nats per
column: ln 63 = 4.143 at a uniform prediction (a fresh head starts at its measured
marginal, below that). Bin counts per head since queue item 25 (one count per head from
15 / 31 / 63 / 127, 2^n - 1; docs/rewrite/sections/heads-25.md): the critic and the
next-state columns 63, the damage 31.
Every categorical support is uniform in its bin space s(x) = sign(x) knee
ln(1 + |x| / knee) (`lean.model.value.symlog`; knee 0 = linear): 57 across the measured range,
the outermost centres at the measured ends, then `BUFFER_COLUMNS` = 3 more of the same width
beyond each end (`buffered_centres`). A symmetric range has 0 on the middle centre; there is no
zero class. HL-Gauss targets are the Gaussian over the bins in bin space; the decode is the
expectation over the centres mapped back to target units (`decode_value`). Ranges measured
2026-11-28 (queue item 15, the core rules with the shrinking zone; the default scripted agent
against itself, training game: spawn, fields, fog, no clock; 4v4 1,024 environments x 8,000
ticks, 1v1 2,048 x 8,000, 16v16 256 x 8,000; `docs/rewrite/sections/calibrate-15/`): each
symmetric range is +-the largest |0.1st| or |99.9th| percentile over the three team sizes,
rounded out (until then +-the measured extreme, which left a quarter to a third of the bins
empty); knees from the flat-core data rule (`docs/rewrite/sections/scoreboard/symlog-preview.md`)
where it improves the occupancy (energy only). The shield column (99.3% of its rows
exactly 0) is gone since queue item 25: the incoming-hit and damage heads replace it.

Bin widths in target units: innermost (the narrowest) and outermost (the widest, a buffer column).
Occupancy at 4v4 (nearest centre): bins holding 99% of the rows, the largest bin's share.

| Column | Target | Range (until 2026-11-28) | Knee | Innermost, outermost bin | Outermost centres | 99% in, largest |
|---|---|---|---|---|---|---|
| along (m) | move minus world velocity x tick, in the nose frame | +-0.53 (+-1.89) | 2.4e-3 | 4.9e-4, 0.18 | +-0.95 | 43, 10.4% |
| across (m) | the same, across the nose | +-0.60 (+-1.82) | 0.0244 | 2.9e-3, 0.10 | +-0.86 | 44, 5.7% |
| heading (rad) | wrapped heading change minus nose rate x tick | +-0.039 (+-0.100) | 7.7e-5 | 1.8e-5, 0.017 | +-0.076 | 51, 3.2% |
| speed (m/s) | change of proper speed | +-3.6 (+-5.39) | 0.156 | 0.018, 0.60 | +-5.13 | 44, 5.8% |
| energy (store) | change | +-460 (+-976) | 0.18 (21.8) | 0.054, 300 | +-1,066 | 47, 58.4% (56% exactly 0) |

The hit head's shares (`hit_class_frequencies`), re-measured 2026-11-28 (item 15: nose armour,
the circle deflector, the shrinking zone), the default scripted agent against itself, 4v4,
training game, 1,024 environments x 8,000 ticks on the GPU (finished games re-dealt), 65.0M
bullets that ended (ghosts included): 98.63% missed, 1.09% an enemy, 0.28% a team-mate (was
98.65 / 1.10 / 0.25 from 1.6M bullets under the egg deflector; 1v1 99.58 / 0.42 / 0, 16v16
97.92 / 1.41 / 0.67). The enemy class is rare: watch whether the hit head learns beyond the
prior.

## Incoming-hit and damage heads (queue item 25, author 2026-11-29)

The target's view of the step (the hit head is the shooter's): `incoming` P(none / a bullet /
a collision hits the ship on this tick's step) and `damage` (the step's damage given a hit,
31 bins, 0 to 60 shield points, knee 8). Bullets and collisions are separate classes: the
bullets are invisible, so the bullet class needs memory of who fired and when, while the
geometry of two seen ships predicts a collision; a step with both is a collision. The labels
come from the next-state record's last two columns (`INCOMING_COLUMNS`, the step's bullet and
collision damage before the shield's clamp, the attackers summed; `incoming_targets`); the
boundary damage is left out. One tick needs no later tick (no row lost at a segment's end);
longer horizons (4, 16, 32 ticks) are planned. Measured shares (the initial biases; 4v4,
scripted, 6.17M ship steps, `docs/rewrite/sections/heads-25/collect_damage.py`): none
99.254%, bullet 0.703%, collision 0.043%; damage on the hit steps median 7.1, 99th
percentile 27, 99.9th 51 points. Details: `docs/rewrite/sections/heads-25.md` section 5.

## Seen head (queue item 27, author 2026-11-29)

P(this ship is inside at least one living enemy's sight), the game's own sight test after the
tick's step (`lean.game.sighted_by_enemy`: the sight egg, the tracking circle for a ship its
enemies held on the tick before, the fields' cores blocking), as the step's perceive tests it
(one tick ahead, as the incoming-hit head; the label of the observation's own tick would need
the previous tick's sightings, which the rollout does not keep). A Bernoulli (2 classes) on
the auxiliary group, trained only on the viewer's own living ships (an enemy's "seen by us" is
already in the observation, `Obs.visible`), its bias at the log of the measured base rate:
**0.588** of 4.56M ship steps (the default scripted agent against itself, 4v4, the training
game, 128 environments x 6,000 ticks on the CPU, `docs/rewrite/sections/heads-27/collect_seen.py`;
0.35 in a game's first 10 s, 0.89 after 67 s as the zone closes in). The label is the
next-state record's last column (`seen_targets`): one float16 column more in the stored record,
no new rollout field.

## Privileged critic (branch critic-48, 2026-11-30; off by default)

`ModelConfig.privileged_critic`: the value head also reads the true state of the seat's living
enemies, which the fogged observation hides. `privileged.py`: `privileged_record(state,
seat_environment, seat_team)` gives (S, N, 9) float32 per seat (`PRIVILEGED_COLUMNS`: true x, y,
heading cos and sin, world velocity x and y, energy and shield fractions, then `enemy`, 1 on a
living enemy; every other row zero). `PrivilegedEncoder` is separate from the trunk: for each
ship slot i and enemy j, 11 features in i's own frame (the offset's two components and length,
symlog over 1,000 m; its unit direction; the enemy's heading and world velocity in that frame;
its energy and shield), a two-layer MLP (`privileged_hidden` 64), mean and maximum over the
living enemies, one Linear to the trunk's width (21,440 parameters, 1% of the model's). The
result is added to the ship tokens the value head reads; the policy head and the auxiliary heads
read the tokens alone (`HeadGroup.head` runs one head). The last Linear starts at zero, so a
fresh encoder leaves the critic's outputs as they were.

`privileged_stop_gradient` (default False): the value head reads the tokens detached, so the
value loss trains the value head and the encoder and no longer the trunk.

`step` and `sequence` take the record as `privileged`; without it they raise ValueError
(review 2026-11-30: a value without the term it was trained with is miscalibrated) unless
`acting_only=True`, when the encoder does not run and the value logits are the trunk's alone,
not a value (`agent.Stepper`, the league's networks and the evaluation runner, call it that
way). With the option off the policy has no encoder and its state dict is unchanged, so
earlier checkpoints load.

## State critic (branch state-critic; off by default)

`ModelConfig.state_critic`: the value logits come from a separate small feed-forward network on
the true game state (`state_critic.py`, `StateCritic`) instead of the trunk's value head, so
the value loss trains that network alone and no value gradient reaches the trunk (the trunk's
value head stays in the model, unused and untrained, so checkpoints keep their layout). An
alternative to `privileged_critic` (both on raises ValueError).

- **Inputs, per seat and tick:** `state_critic_record(state, seat_environment, seat_team)` gives
  (S, N, 11) float32 (`STATE_COLUMNS`): every ship slot's true x, y, heading cos and sin, world
  velocity x and y, energy and shield fractions (zero on a ship not alive), then `alive`,
  `enemy` (an existing ship of the other team: the seat's frame is its team against the
  other) and `clock` (the game's seconds since the deal, the same on every row). Unfogged. The
  fields (`Obs.field`, `field_pos`, `field_mask`) and the zone (the first 7 `Obs.globals`: the
  zone now and at its stage's end, the time to its end) come from the seat's observation,
  which the fog does not touch; the observation's alive counts (fogged) are not read. Bullets
  are left out. No recurrence.
- **Network** (width `state_critic_width`, 128): one two-layer gelu MLP per ship (11 inputs:
  position and its distance from the centre over 1,000 m, the margin inside the zone, heading,
  velocity over 200 m/s, energy, shield, the enemy flag), pooled by mean and maximum over the
  living ships of each team separately; one per field (its row, centre and the centre's
  distance), pooled over the fields in use (zeros with none: 0 fields is fine); the 11 global
  features (the 7 zone globals, the clock over 60 s, each team's living ships as a share of
  half the slots, ln of the ratio of the counts plus one); a Linear and gelu to the context;
  per ship slot i, every other living ship j in i's own frame (`pair_features`, 12: the
  offset along and across i's nose and its length, symlog over 1,000 m; its unit direction;
  j's heading and world velocity in that frame, symlog over 200 m/s; j's energy and shield;
  whether j is i's enemy) through a two-layer gelu MLP of width / 2, pooled by mean and maximum
  over i's living enemies and separately over its living allies (the privileged encoder's
  pairs, on both teams; always on); then per ship slot a two-layer gelu MLP on its own
  encoding, its pairs' pools and the context (and, with
  `state_critic_trunk_features`, the trunk's ship token, 128 wide, **detached**: state plus
  history, the unbiased baseline under partial observability, Baisero & Amato 2022) to the
  `value_levels x value_bins` logits: the same per-ship, per-level HL-Gauss outputs on the same
  supports as the trunk's head, so the losses, GAE and the decode are unchanged. The output
  Linear starts orthogonal with gain 0.01, bias 0 (the trunk value head's start). Dead and
  absent ships and masked fields are never read (masks; the maximum in float32, as the
  privileged encoder's). Every hidden layer is `Layer`, gelu(RMSNorm(Linear)) with the Linear
  orthogonal at gain sqrt 2 (the trunk heads' hidden layer): unnormalised MLPs at PyTorch's
  default init shrank the activations to RMS 0.06 at the last layer, so a fresh critic's
  per-state logits differed by about 5e-5 and under bf16 it learned a state-dependent value
  about twice as slowly (`test_a_fresh_critic_learns_a_state_dependent_value_quickly_under_bf16`:
  explained variance 0.004 against 0.4 after 60 steps). **247,741 parameters** (264,125 with
  the trunk features), 11.2% of the 2,216,585 trunk model's. About 1.50M multiply-adds per seat and tick at 4v4 (8 slots, 6
  fields; the pairs 0.31M of it). CPU timing (10 threads, eager, float32, fresh weights, median
  of 7; 2,048 seats x 8 slots, one tick; measured before the norms): the critic's forward 131 ms against the acting
  step's 749 ms (the step with the critic 851 ms, +14%). Not timed on a GPU.
- **Plumbing:** the record rides the privileged critic's channel (`ModelConfig.critic_record`
  "state"; Policy.step's and sequence's `privileged`), so the rollout, the store (float32, 44
  bytes per ship slot and tick), the update, the fresh-target pass, the gradient
  decomposition and the diagnostics read it as they read the privileged record. Without it a
  value raises ValueError unless `acting_only` (the league's and evaluation's Stepper: the
  policy logits never read the critic). Its parameters are in the policy, so they share the
  model's optimiser (one parameter group), its averages and its checkpoints; the league's
  networks carry them unused.
- **Checkpoints:** off, the policy has no `state_critic` module and core's checkpoints load
  unchanged. From `--start`, the three fields may change (lean/train.py START_MODEL_FIELDS):
  a checkpoint without the critic (or with one of another width) gets a fresh one
  (`fresh_optional_modules`); `--resume` keeps the checkpoint's model.
- Tests: `tests/test_state_critic.py` (no trunk gradient from the value logits, with and
  without the trunk features; the policy logits independent of the record and the critic's
  weights; step equals sequence; a pair in the ship's own frame; a moved living enemy moves
  a ship's value, a moved dead one does not; dead ships and masked or absent fields not read; the ships an
  unordered set; the record against the game, fog on); test_model's masked-field test with the
  option; `lean/learn/tests/test_state_critic.py`.

## Next-state horizons (llm-options-46, off by default)

`ModelConfig.next_state_horizons` (default `(1,)`; e.g. `(1, 4, 16, 32)`): the next-state head
has every column once per horizon (`next_state_head_columns`, horizon by horizon; a column
`<name>_<h>` beyond one tick), 5 x 63 outputs more per extra horizon on the same hidden
layer. The target at horizon h is the same change against dead reckoning over h ticks
(`next_state_change`: the move minus the world velocity x h ticks in the nose frame at the
start, the heading change minus the nose rate x h ticks wrapped into (-pi, pi], the plain
change of speed and store). The horizons must rise from at least 1; 1 need not be among them. How the learner
makes the targets and splits the loss: lean/learn/NOTES.md "Options".

Supports: each column's range and knee at horizon h are its one-tick ones times
range(h) / range(1) (`NextStateColumn.at`), range(h) interpolated on log-log axes between the
measured horizons (`NextStateColumn.spread`); a horizon beyond 64 ticks is refused. Measured
2026-11-30 on the CPU (`docs/rewrite/sections/horizons-46/measure.py`, the default scripted
agent against itself, the training game; ships alive at both ends in one episode; 4v4 1.1M
rows per horizon, 1v1 1.0M, 16v16 0.55M; the largest |0.1st| or |99.9th| percentile over the
three sizes, rounded out):

| Column | 1 tick (in use) | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| along (m) | 0.53 | 2.3 | 9.1 | 35 | 120 | 310 | 900 |
| across (m) | 0.60 | 2.3 | 9.1 | 34 | 110 | 310 | 720 |
| heading (rad) | 0.039 | 0.12 | 0.31 | 0.77 | 1.7 | 3.3 | 6.9 |
| speed (m/s) | 3.6 | 6.9 | 14 | 26 | 45 | 70 | 100 |
| energy (store) | 460 | 920 | 1,800 | 3,500 | 6,300 | 12,000 | 18,000 |

The same run at one tick gives 0.56 / 0.58 / 0.037 / 3.5 / 470, so the small sample agrees
with queue item 15's ranges. Position grows about as h^2 to 8 ticks, speed and energy a
little under h. The longer horizons have no recorded prior (`priors.json`): each column
starts at its one-tick column's prior (review 2026-11-30, C9), since its support is the
one-tick support scaled by range(h) / range(1), so the one-tick marginal in bin space is its
marginal when the change scales with its range (not measured; a recorded `next_state/<name>_<h>`
record takes precedence). The heading target is wrapped into (-pi, pi] (review 2026-11-30;
the table's 32- and 64-tick heading ranges were measured unwrapped, so at 64 ticks part of the
support lies beyond pi and stays unused). Not done: the knees are scaled, not re-fitted per
horizon.

## Attention scaled by the key count (llm-options-46, off by default)

`ModelConfig.attention_scales_with_keys`: each spatial sublayer's attention logits are
multiplied by `key_scale[head]` x ln(n), n the keys the query may attend in its environment
(the game token, the live ships, the fields; masked slots are not counted) and `key_scale` a
learned number per head starting at 1 (the scalable softmax of Nakanishi 2025; the start at 1
is this code's choice). The plain softmax flattens as keys are added; this keeps the
largest logit's share from falling with n, the motive being the 16v16 generalisation. It is
applied by scaling the query, so the fused attention call is unchanged. At 4v4 (9 tokens,
ln 9 = 2.2, more with the fields) a fresh model's logits start that many times the
default's. Off, the model has no such parameter and core's checkpoints load; on, 2
numbers per spatial sublayer (8 in all).

## Body frame: measurements (branch `se2-47`, 2026-11-30)

`bench/body_frame_cost.py`, this branch's cloud container (4 CPU threads, torch 2.15.0, float32,
no GPU: not measured on one), freshly initialised weights.

- **Invariance at the ring angles:** turning the whole scene (centre, ships, fields, headings)
  by any multiple of 30 degrees about any point changes a spatial sublayer's output by at most
  3.5e-6 on outputs of about 4 (float64 sublayer; the ring's directions are float32 buffers;
  1e-14 at multiples of 90 degrees). The policy's logits with the position code silenced:
  within 5e-3 in float32.
- **Between the ring angles** there is no approximate invariance. Change of a sublayer's
  output over the size of its update, the scene turned by a fraction of one 30 degree step
  (20 scenes of a game token, 8 ships, 10 fields in a square of the given side):

  | Side | Attention | 2.5 deg | 7.5 | 15 | 22.5 | 27.5 | 30 |
  |---|---|---|---|---|---|---|---|
  | 8,000 m | body frame | 0.28 | 0.33 | 0.34 | 0.32 | 0.30 | 0 |
  | 8,000 m | rotary | 0.26 | 0.29 | 0.31 | 0.32 | 0.33 | 0.33 |
  | 500 m | body frame | 0.17 | 0.27 | 0.30 | 0.28 | 0.19 | 0 |
  | 500 m | rotary | 0.08 | 0.17 | 0.22 | 0.24 | 0.25 | 0.25 |
  | 125 m | body frame | 0.12 | 0.23 | 0.28 | 0.23 | 0.15 | 0 |
  | 125 m | rotary | 0.02 | 0.07 | 0.12 | 0.16 | 0.17 | 0.18 |

  Two causes: a ship whose heading crosses a snap boundary has its ring turned a whole
  slot (a jump, at any range), and a frame up to 15 degrees off the true heading displaces
  a key at range d by up to 0.26 d against a finest band of 64 m. At close range the body
  frame changes more under a small turn than the rotary attention does.
- **Time** (median of 15; body frame over rotary; the container's timings vary by about 10%
  between runs): rollout step on 256 environments, compiled 1.30 (4v4: 37.5 to 48.8 ms) and
  1.40 (16v16: 113 to 159 ms), eager 1.07 and 1.32; learner forward and backward on 16 ticks x
  32 environments, compiled 0.98 (4v4: 295 to 288 ms) and 1.10 (16v16: 1,220 to 1,336 ms),
  eager 1.22 and 1.21.
- **Not in the model's symmetry:** the token inputs still hold world-frame quantities (the
  position code, `Obs.ship`'s world velocity, zone direction, heading and medium gradient), so the whole policy is not
  invariant; only attention's geometry is. The heading's remainder after the snap (up to 15
  degrees) does not reach attention.

## Removed (queue item 27, author 2026-11-29)

- **The pairwise head** (ship pairs and ship-field pairs, `PairHead`, `PairQuery`, the
  `geometry_heads`, `pair_*`, `field_column` and `edge_column` settings, their priors). The
  field side could not work: it was the raw map memory in the offset frame, and the trunk
  keeps no offset-frame position for the ship (docs/rewrite/sections/fields-26.md). The ship
  pairs stopped being a loss term; the detached probe that replaced them was removed too.
- **The map-edge head:** its target (the zone distance) is an input; predicting an input
  taught nothing.

`tests/test_model.py`: `sequence` equals repeated steps (resets, masks, fields, rotated
values on and off); a reset forgets state; padding and permutation leave real ships unchanged;
fields are an unordered memory; attention reads only relative positions; the rotary band ladder
and the coarsest band's recovery of separations to 0.1 m; one set of weights at any N and F;
initialisation and the heads at their starting values (the policy head small, the others at their recorded priors; test_priors.py: every default support has one); a state from zero takes its first input
unscaled; next-state targets, bins and loss; the incoming-hit class and damage from the record; the position codes; HL-Gauss targets; every support's 63-bin layout (0 a centre of a
symmetric range), the symlog round trip and HL-Gauss decoding within a bin on every support; backward
reaches every parameter and no masked row; Adam fits a tiny batch; bf16 is close to float32;
compiled `step` matches eager; the body frame (orthogonal and invertible poses, invariance at the ring angles, the change between them, the snap, the bands, no parameters, backward, bf16, compiled, vmap over stacked weights); the model reads fog; the circular bins wrap with no seam
(both knees), the gun-error circle is finest near zero, every support's size; the seen head
starts at its base rate and reads its own record column.

## Open

- The value supports, next-state ranges, geometry ranges and hit shares are the game's of
  2026-11-28 (item 15, after items 12 and 13); measure again when the flight numbers, the
  lineup, the zone or the scripted agent change (`docs/rewrite/sections/calibrate-15/calibrate.py`
  and `analyse.py`, about 20 minutes on the laptop GPU for 1v1, 4v4 and 16v16).
- Grid cells (gain, phases, spacings) and the `v2_codes` period are builder picks.
- No parity test against v2's modules; no compiled or bf16 `sequence` test here (the learner's
  compiled tests cover the loss graph).
- The map centre is the origin in three places: the game token's position code (`code(offset)`)
  and its rotary (identity: position 0, heading 0), and the fields' rotary heading (toward the
  origin). The zone's centre is the origin today (item 13); a moving centre (staged zones)
  would move the game token's code and rotary to the zone's centre (from Obs, not from the
  scaled globals) or add the zone as its own key. The position codes themselves (Fourier, 64
  m to 20 km, random offset over the coarsest period) and the rotary reach (twice the arena's
  diameter, `ModelConfig.for_arena` on the radius at the deal) read no zone and need no change.
- A checkpoint saved before queue item 27 (2026-11-29) does not load: the ship and field
  encoders' first Linears changed width (21 ship scalars, 2 field features), the pair head
  and the map-edge head are gone and the seen head is new. Expected; no shim kept.
- A checkpoint saved before queue item 25 (2026-11-29) does not load: the next-state head
  lost the shield column, the auxiliary group gained the incoming-hit and damage heads,
  the pair head's Linears and bin counts changed (and the map edge's), and the
  ModelConfig field `value_levels` became `value_level_names`. Expected; no shim kept.
- The priors were measured on the scripted agent's 4v4 games; a run that changes a
  support or the lineup re-measures (`docs/rewrite/sections/heads-25/review.py`,
  `collect_damage.py`, `make_priors.py`; test_priors.py fails on a support without one).
- Not here: zones, nearest-k attention, an enemy-action head, a game-token outcome head (an
  ablation arm only).
