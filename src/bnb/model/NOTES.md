# src/bnb/model

The policy network: v2's model maths with the decided changes (author review, 2026-11-23).
Reasons: `docs/rewrite/model-audit.md`, `docs/rewrite/literature-model-choices.md`; decisions:
`docs/rewrite/core-decisions.md`; history: `docs/rewrite/core-worklog.md`.

## Entry points

- `Policy(ModelConfig())` (`policy.py`): `initial_carry`, `step(obs, carry, position_offset, reset)`
  (one tick, rollout) and `sequence(obs, carry, reset, ...)` (T ticks, the learner). One code
  path; `step` is T = 1. Inputs are `bnb.contract`'s feature counts. Outputs are per ship:
  42 policy logits, `value_levels` value levels x 63 bins (5: the learner's, bnb.learn; 7 with
  the objective levels); `sequence` returns a `Sequence` (NamedTuple)
  that also holds the next-state logits (5 x 63), the hit logits (3), the incoming-hit logits
  (3), the damage logits (31) and the seen logits (2).
- `priors.py` + `priors.json`: the categorical heads' measured marginals, their initial
  biases (queue item 25).
- `agent.py`: how a network acts, shared by `bnb.learn`'s rollout and `bnb.eval`'s runner:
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
width, heads hidden 256, map memory width 64. Trunk tokens `[ship 0 .. N-1]`; the fields
and the game token (`game_token` "cross") are keys and values only, rows of the map memory. Carry `(blocks, E, 1 + N, 4, state_width)` float32: per token the
recurrent state and the convolution's last three inputs (`state_width` = `recurrent_width`,
default `width`). **2,248,967 parameters** with the five value levels (2,216,585 with three;
2,215,305 at queue item 27, before the game
token's 10 globals; 2,378,687
before, with the pair head's 148,217 and the map edge's 49,471, and 3 ship and -1 field input
columns since); until queue item 25 2,301,906. The speed of the whole loop is in
`src/bnb/learn/NOTES.md`.

## The pieces

- **Encoder:** per kind (ship, game, field) `gelu(norm(Linear))`, then a shared Linear and norm.
  The game token = `Obs.globals` (`contract.GLOBAL_COLUMNS`, 10: the zone now and at its
  stage's end, the time to the stage's end, the own and enemy alive counts as fractions of
  their teams' sizes and ln of their ratio; `GameConfig.count_encoding`) + the position code
  of the map centre (the origin, offset like any token). A checkpoint from before 2026-11-28
  (3 globals) does not load: the game encoder's first Linear changed width.
  A ship = `Obs.ship` + fog pair (`visible`, `since_seen`) + position code of `pos + offset` +
  the pending action as an embedding (row 42 = none, a zero row). `Obs.ship` has 25 scalars:
  the last four the local counts of allies and enemies near the ship (bnb.game.core
  `local_counts`); the medium at the ship (ln n and its world-frame gradient) added in item 27, so the model sees the field it is in directly (until then only through
  attention to the field rows and its own speed), and the zone distance unclipped (symlog);
  a field row is its radius and ln n (the band width, the same on every field, dropped).
  src/bnb/game/NOTES.md "Feature scales" has the scales.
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
  masked one, as the RG-LRU's. `sequence` runs `bnb.model.gru`'s operator (one opaque node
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

## Feed-forward baselines (`ModelConfig.kind`, 2026-12-16; "attention" by default)

`kind` "ffn" (RLlib's default net: `blocks` tanh layers of `width`) or "simba" (input
projection, `blocks` pre-LayerNorm residual blocks of hidden `mlp_ratio` x `width`, final
LayerNorm): one network per ship row on its ego-centric input (`src/bnb/model/feedforward.py`:
own row, nearest `slot_enemies` 4 enemies and `slot_friends` 3 friends, nearest `slot_fields` 5
fields, the globals; 445 wide), no carry blocks, the same heads. The attention trunk's
settings are not read. Parameters (five value levels): FFN 2x256 825,031; SimBa 296 x 2 2,255,351. Paper notes:
`docs/rewrite/paper-experiments.md` section D; progress: `docs/rewrite/ffn-baseline-progress.md`.

## Next-state head

63 bins per column, HL-Gauss cross-entropy (sigma 0.75 bin widths in bin space), nats per
column: ln 63 = 4.143 at a uniform prediction (a fresh head starts at its measured
marginal, below that). Bin counts per head since queue item 25 (one count per head from
15 / 31 / 63 / 127, 2^n - 1; docs/rewrite/sections/heads-25.md): the critic and the
next-state columns 63, the damage 31.
Every categorical support is uniform in its bin space s(x) = sign(x) knee
ln(1 + |x| / knee) (`bnb.model.value.symlog`; knee 0 = linear): 57 across the measured range,
the outermost centres at the measured ends, then `BUFFER_COLUMNS` = 3 more of the same width
beyond each end (`buffered_centres`). A symmetric range has 0 on the middle centre; there is no
zero class. HL-Gauss targets are the Gaussian over the bins in bin space; the decode is the
expectation over the centres mapped back to target units (`decode_value`). Ranges measured
2026-11-28 (queue item 15, the rules with the shrinking zone; the default scripted agent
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
longer horizons are an option (`horizon_incoming`, "Horizon event heads"). Measured shares
(the initial biases; 4v4,
scripted, 6.17M ship steps, `docs/rewrite/sections/heads-25/collect_damage.py`): none
99.254%, bullet 0.703%, collision 0.043%; damage on the hit steps median 7.1, 99th
percentile 27, 99.9th 51 points. Details: `docs/rewrite/sections/heads-25.md` section 5.

## Seen head (queue item 27, author 2026-11-29)

P(this ship is inside at least one living enemy's sight), the game's own sight test after the
tick's step (`bnb.game.sighted_by_enemy`: the sight egg, the tracking circle for a ship its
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

`ModelConfig.state_critic`: the value logits come from a separate FFN on the true game state
(`state_critic.py`, `StateCritic`) instead of the trunk's value head, so the value loss trains
that network alone and no value gradient reaches the trunk (the trunk's value head stays in
the model, unused and untrained, so checkpoints keep their layout). An alternative to
`privileged_critic` and to `opponent_win_rate_critic` (either with it on raises ValueError). The critic serves the run's own team size
only: fixed-size input, no pooling.

- **Record, per seat and tick:** `state_critic_record(state, seat_environment, seat_team)`
  gives (S, N, 11) float32 (`STATE_COLUMNS`): every ship slot's true x, y, heading cos and
  sin, world velocity x and y (over the medium's index), energy and shield fractions (zero on
  a ship not alive), then `alive`, `enemy` (an existing ship of the other team) and `clock`
  (seconds since the deal). Unfogged. The fields (`Obs.field`, `field_pos`, `field_mask`) and
  the zone (`Obs.globals` 0-6: the zone now and at its stage's end, the stage's time left)
  come from the seat's observation, which the fog does not touch. Bullets are left out. No
  recurrence.
- **Ego input** (`StateCritic.ego_inputs`, float32, built before the network so bf16
  autocast never touches it): per ship slot i one flat vector in i's body frame (x along the
  nose, y to its left; a dead ship takes its team's first living slot's frame, the world
  frame at the origin when none lives, so the fallen ships' team-wide values still read the
  state). Lengths are symlog(length / gun_range), velocities symlog(v / speed_scale);
  gun_range 696.8 m and speed_scale 372.1 m/s, the lineup's gun range and cruise speed
  (`lineup_scales`, from the default game's card, computed once). Blocks
  (`ego_layout(team_size, fields)`), in order:
  - own, 15: velocity (2), energy, shield, alive; zone centre offset (2), radius, margin
    (radius - distance); the next zone likewise (4); stage time left (over 60 s, the
    observation's), clock (over 60 s);
  - allies, (team_size - 1) x 12, then enemies, team_size x 12: every other living ship j of
    i's team, then of the other, nearest first (`torch.sort` on the device); offset (2) and
    distance, unit bearing (2), heading relative to i's (cos, sin), velocity (2), energy,
    shield, alive 1; unused rows zero (alive 0) and last;
  - fields, fields x 8: the fields in use nearest centre first; offset (2) and distance, unit
    bearing (2), radius, level (ln n), present 1; masked and absent rows zero and last;
  - globals, 3: i's team's and the other team's living counts over team_size, ln((own + 1) /
    (other + 1)).
  Width 206 at 4v4 with the default game's 13 field slots (494 at 16v16). The sizes are
  `state_critic_team_size` and `state_critic_fields` (defaults 4, 13); bnb.train sets them
  from the run (`run_sized`: team_size_maximum, `bnb.game.core.field_slots`). A record with
  more than 2 team_size slots or more field slots raises; fewer are read as absent.
- **Network:** three hidden layers of `state_critic_width` (256), each Linear -> RMSNorm ->
  GELU with the Linear orthogonal at gain sqrt 2, bias 0; output Linear orthogonal at gain
  0.01, bias 0, to the `value_levels x value_bins` HL-Gauss logits (the same per-ship,
  per-level outputs and supports as the trunk's head, so the losses, GAE and the decode are
  unchanged). One network shared by every slot. With `state_critic_trunk_features` the input
  also carries the trunk's ship token, 128 wide, **detached**. **233,917 parameters** at 4v4
  (266,685 with the trunk features; 307,645 at 16v16), 10.6% of the 2,216,585 trunk model's.
  1.86M multiply-adds per seat and tick at 4v4. CPU (10 threads, eager, float32, median of
  9; 2,048 seats x 8 slots, one tick): forward 110 ms, 53 us per seat-tick, of which the ego
  input 38 ms. Not timed on a GPU.
- **Plumbing:** the record rides the privileged critic's channel (`ModelConfig.critic_record`
  "state"; Policy.step's and sequence's `privileged`), so the rollout, the store (float32, 44
  bytes per ship slot and tick), the update, the fresh-target pass, the gradient
  decomposition and the diagnostics read it as they read the privileged record. Without it a
  value raises ValueError unless `acting_only` (the league's and evaluation's Stepper: the
  policy logits never read the critic). Its parameters are in the policy, so they share the
  model's optimiser (one parameter group), its averages and its checkpoints; the league's
  networks carry them unused.
- **Checkpoints:** off, the policy has no `state_critic` module and older checkpoints load
  unchanged. From `--start`, the critic's fields may change (src/bnb/train.py START_MODEL_FIELDS):
  a checkpoint without the critic, or with one shaped otherwise, gets a fresh one
  (`fresh_optional_modules`); `--resume` keeps the checkpoint's model.
- Tests: `tests/test_state_critic.py` (the layout's widths; the input unchanged under a
  rotation and translation of the whole world, dead ships included; allies, enemies and fields
  nearest first, unread rows zero and last; one ship's row in another's frame; no trunk
  gradient from the value logits, with and without the trunk features; the policy logits
  independent of the record and the critic's weights; step equals sequence; dead ships and
  masked or absent fields not read; living ships' values independent of the slot order; the
  record against the game, fog on; a fit under bf16 autocast to explained variance > 0.3 in
  60 Adam steps; slow: fullgraph static-shape compile under bf16 equals eager);
  test_model's masked-field test with the option; `src/bnb/learn/tests/test_state_critic.py`.

## Opponent-win-rate critic (branch opponent-critic; off by default, an experiment arm)

`ModelConfig.opponent_win_rate_critic`: the value head also reads one number per seat, the
league's estimate of the live policy's probability of winning against that game's opponent
(bnb.learn's rollout supplies it: 0.5 in self-play). `opponent.py`: `win_rate_logit` gives
logit(clamp(p, 0.01, 0.99)); `OpponentWinRateEncoder` is one Linear(1, width) (256
parameters), weight and bias zero at the start, its output added to every ship token of the
seat, exactly where the privileged term goes: the value head reads the tokens plus both
terms (each when its option is on); the policy head and the auxiliary heads read the tokens
alone. `privileged_stop_gradient` detaches the tokens for both terms.

`step` takes `opponent_win_rate` (E,), `sequence` (T, E), as probabilities. Without it they
raise ValueError unless `acting_only=True` (the Stepper, the league's networks, the
evaluation runner), as for the privileged record. Off, the policy has no encoder and its state
dict is unchanged; a checkpoint written before the field existed loads with it False.
Tests: `tests/test_opponent.py`.

## Next-state horizons (llm-options-46, off by default)

`ModelConfig.next_state_horizons` (default `(1,)`; e.g. `(1, 4, 16, 32)`): the next-state head
has every column once per horizon (`next_state_head_columns`, horizon by horizon; a column
`<name>_<h>` beyond one tick), 5 x 63 outputs more per extra horizon on the same hidden
layer. The target at horizon h is the same change against dead reckoning over h ticks
(`next_state_change`: the move minus the world velocity x h ticks in the nose frame at the
start, the heading change minus the nose rate x h ticks wrapped into (-pi, pi], the plain
change of speed and store). The horizons must rise from at least 1; 1 need not be among them. How the learner
makes the targets and splits the loss: src/bnb/learn/NOTES.md "Options".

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
default's. Off, the model has no such parameter and older checkpoints load; on, 2
numbers per spatial sublayer (8 in all).

## Body frame: measurements (branch `se2-47`, 2026-11-30)

`toolbox/benchmarks/body_frame_cost.py`, this branch's cloud container (4 CPU threads, torch 2.15.0, float32,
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

## Game token modes (author 2026-12-07; staged experiment, defaults unchanged)

Two ModelConfig settings, both class "both" in the run-code settings map. The defaults are
the model above: the same parameter names and shapes, so every checkpoint loads and plays as
before (outputs bitwise equal to the earlier code's on a fixed input, rotary and body frame; a
ModelConfig pickled before the fields existed reads them at their defaults).

- `game_token` (`GAME_TOKEN_MODES`):
  - "full": the game token as above, the first trunk token. A checkpoint saved before the
    setting existed loads as "full" (`CHECKPOINT_ABSENT`, `ModelConfig.__setstate__`).
  - "cross" (default; it beat "full" on two seeds, 64v64 about +310 Elo at 100M): the same input (globals + the centre's position code) through the game
    projection, then encoded as the fields are (shared Linear and norm, map memory Linear
    and norm) into one more map memory row, first. A key and a value in every spatial
    sublayer (always attendable; rotary identity: the centre, heading 0; body frame:
    isotropic at the origin), never a query, never updated by the blocks, no temporal
    state. The same parameters as "full" (the map memory projection is the fields').
  - "none": no game token and no game projection; the ship rows are the whole trunk.
  - "register": a full trunk token (query, key, temporal state) whose first projection is a
    learned constant `encoder.register_input` (2 x width, N(0, 1) at the start; gelu of it
    stands for gelu(norm(W x + b))), then the shared Linear and norm. No globals and no
    position code: the centre's code under the random offset is information (where the
    origin sits in code space), so with it the token would not be compute only. It keeps
    the rotary identity at the centre.
- `globals_in_ships`: every ship row's input also holds `Obs.globals` (the ship projection's
  input 10 wider).
- **Carry:** (blocks, E, 1 + N, 4, state_width) in every mode, so the rollout store, the
  evaluation runner's merged carries and the league are unchanged. With "cross" and "none"
  row 0 is not read and comes out zero.
- **Every query has a key:** in "full", "cross" and "register" the game token is always a
  key. In "none", an environment with no living ship and no field in use takes every ship
  slot as a key (only there; elsewhere the mask is the plain one), so no softmax runs over
  no keys and `attention_scales_with_keys`' ln(n) stays finite. Those rows' outputs are
  meaningless, as any masked row's. (On the CPU, torch's attention gives zeros, not NaN,
  for a fully masked row; the rule does not rely on any backend's handling.)
- **Diagnostics:** the representation taps' live mask (bnb.learn.diagnostics) has the game
  row only when it is a trunk token.

Parameters (`parameter_counts`; default 2,248,967 with five value levels; the table's counts
with three, each 32,382 lower than with five):

| game_token | globals_in_ships off | on |
|---|---|---|
| full | 2,216,585 | 2,219,145 (+2,560) |
| cross | 2,216,585 | 2,219,145 (+2,560) |
| none | 2,204,297 (-12,288) | 2,206,857 (-9,728) |
| register | 2,204,553 (-12,032) | 2,207,113 (-9,472) |

Planned arms: C "none" + globals_in_ships, B "full" + globals_in_ships, D "cross", E
"register" + globals_in_ships. A run sets them with `--settings` ({"model": {"game_token":
"none", "globals_in_ships": true}}); they shape the model, so `--start` and `--resume` take
the checkpoint's. Tests: `tests/test_game_token.py`.

## No temporal sublayer (queue item Q5c, author 2026-12-08; default unchanged)

`ModelConfig.temporal` (default True; class "both" in the run-code settings map). False: a
block has no temporal sublayer, only its `spatial_per_block` spatial ones, so the policy has
no recurrent state and a tick's outputs read only that tick's observation (memory only
through the fog fields, `visible` and `since_seen`). The arm is `{"temporal": false,
"blocks": 1, "spatial_per_block": 6}`: six spatial sublayers, the six residual layers of
the default's depth scale (s = 2/6). `blocks` 6 x `spatial_per_block` 1 is the same network
with other parameter names.

- **Why a flag and not zero temporal sublayers per block:** a block is built as (temporal,
  spatial x n), and zero spatial sublayers per block was already allowed; a flag is the
  matching switch for the other sublayer, keeps `blocks` meaning the block count, and keeps
  the default's module names (every checkpoint key) as they were. A ModelConfig pickled
  before the field reads True.
- **Carry:** `carry_blocks` is `blocks` with temporal sublayers, else 0, so the carry is
  (0, E, 1 + N, 4, state_width): no elements. The rollout store, the league's carries and the
  evaluation runner's merged carry (`carry_shape` reads `carry_blocks`; a network's part is
  `carry[:0]`) keep their code. `step` and `sequence` return an empty carry of the incoming
  one's other dimensions and never read the incoming one.
- **Parameters:** a temporal sublayer 279,808, a spatial 295,232; six spatial sublayers
  **2,279,815** (default 2,248,967 with five value levels; +30,848, +1.4%).

Tests: `tests/test_no_temporal.py` (the default unchanged, a pickled config, parameter
counts, the depth scale, shapes and the empty carry, no dependence on the incoming carry or
resets, a CPU training step). At the default, outputs on a fixed input are bitwise equal to
the earlier code's (before the setting) (rotary and body frame), with the same state-dict keys.

## Packed games (queue item Q1, 2026-12-08; nothing changes without `packing`)

`Policy.step` and `sequence` take `packing` (`Packing(slot_game)`, (B, N) long: each ship
slot's game in its row; src/bnb/learn/NOTES.md "Packed games"). A row then holds G games: G
game tokens (the observation's globals (..., G, GLOBAL_FEATURES), each game its own globals
and the shared map centre through the same game projection) lead its trunk ("full",
"register") or its map memory ("cross": G rows, then the F field slots; "none": none), then
the N ship slots; the carry is (blocks, B, G + N, 4, state_width) (`initial_carry`'s
`games`; the game rows stay zero in "cross" and "none"). The row's F field slots are shared
and each game uses its own subset: the observation's field_mask is (..., G, F), one row per
game (a row-wide (..., F) mask raises).

- **Attention** is block-diagonal with a per-query mask (rows, 1, Q, K): a token attends the
  trunk tokens of its own game (its game token and its game's ships), its own game's map
  memory row ("cross") and its own game's field slots, never another game's. With key-count
  scaling each query's log_keys counts its own game's keys. "none": a game with no living
  ship and no field in use keys its own ship slots (as an unpacked game keys all its slots).
- **Resets** are per game token (reset (T, B, G)); the temporal sublayer's fresh and keep
  masks take each token's game's (`token_reset`), so the games of a row restart at their own
  ticks.
- Rotary game-token angles, `globals_in_ships` (each slot its game's globals) and the
  "register" mode (one register per game) follow the game axis.
- Every game_token mode is supported. Rejected with ValueError: the privileged, state and
  opponent-win-rate critics (a record per seat, not per game).
- The default path is unchanged (no packing: the same code and shapes, the same checkpoint
  keys; no new parameter).

Tests: `tests/test_packing.py`.

## Horizon event heads (branch `feat/horizon-event-heads`, 2026-12-12; every option off by default)

Six more auxiliary targets, five `ModelConfig` switches, all False. Off, the policy has the
same parameters, state-dict keys and outputs as before (bitwise equal against d6f2c8f on
a fixed input, default and with horizons (1, 4, 16, 32); `tests/test_optional_heads.py`), and
a checkpoint pickled before the fields existed reads them as off. None has been in a
training run or on a GPU. The heads that predict future state are columns of the next-state
term and share its weight; only the enemy's action has a coefficient, unmeasured
(src/bnb/learn/NOTES.md "Horizon event heads"). The per-horizon targets are for the horizons of `next_state_horizons` beyond one
tick; a `horizon_*` switch without such a horizon is refused when the policy is built.

| Switch | Head | Outputs | Rows | Parameters at (1, 4, 16, 32) |
|---|---|---|---|---|
| `angle_column` | one more next-state column, `angle` (every horizon) | 63 per horizon | the next-state head's | 64,764 |
| `enemy_action_head` | `enemy_action` | 42 (`contract.JOINT`) | visible living enemies | 44,074 |
| `horizon_fate` | `fate` | 3 classes x 2 kinds per longer horizon | event rows | 37,906 |
| `horizon_incoming` | `horizon_incoming` and `horizon_damage` | 3 and 31 per longer horizon | event rows; those with a hit | 92,774 |
| `horizon_shield` | `horizon_shield` | 63 per longer horizon | the longer horizons' next-state rows | 81,853 |

All on: 321,371 parameters more (2,459,450 to 2,780,821). The angle column widens the
next-state head's last layer. The other heads are one more `HeadGroup`, `Policy.optional_heads`
(128 -> 256 per head -> the head's outputs, the heads of `ModelConfig.optional_heads` in
`OPTIONAL_HEADS`' order), built last so that the other modules' initial weights are the
same draws with it or without; it reads the ship tokens, as the auxiliary group, and exists
only with at least one of the four switches. `Sequence` has a field per head (None when off):
`enemy_action` (T, E, N, 42), `fate` (T, E, N, L, 2, 3), `horizon_incoming` (T, E, N, L, 3),
`horizon_damage` (T, E, N, L, 31), `horizon_shield` (T, E, N, L, 63), L the longer horizons.
`step` (acting) does not compute them.

**Rows.** The motion columns (the next-state columns, the angle and the shield among them)
keep the next-state rule: the seat observed the ship at t and it is alive and visible to the
seat at the horizon's end. The events (fate, hits, damage) are trained on every row the seat
observed at t whose window lies in one episode and in the segment: the ship may die or leave
the view inside the window (those are the targets), and the label is the true state's, as
the one-tick incoming-hit and seen labels are. Nothing is trained on a ship the seat does not
see at t. The learner makes the targets (src/bnb/learn/NOTES.md).

**1 and 3, the fate head (`horizon_fate`).** What became of the ship by the end of tick
t + h - 1: `in_sight`, `out_of_sight` or `dead` (`FATE_CLASSES`), one softmax per longer
horizon and per kind of row (`FATE_KINDS`). For the seat's own ship "in sight" is inside a
living enemy's sight (the seen head's label, at the horizon); for an enemy the seat sees at
t it is still visible to the seat. Death and visibility are one categorical, not three
Bernoullis: the three outcomes are exclusive and exhaustive (a dead ship is in nobody's
sight), so the softmax needs no "given alive" mask on the sight classes and no row is lost
to one; P(dead) is its own class and P(seen | alive) is in_sight / (in_sight + out_of_sight).
The two kinds have their own logits because they are different questions with different base
rates; each row trains its kind's. Measured 4v4 shares (the initial biases and the
diagnostics' baseline; `FATE_FREQUENCIES`, interpolated in log h between the measured
horizons, `shares_at`):

| Kind, class | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| own, out of sight | 0.289 | 0.288 | 0.285 | 0.280 | 0.268 | 0.246 |
| own, dead | 0.0015 | 0.0028 | 0.0055 | 0.0109 | 0.0218 | 0.0439 |
| enemy, out of sight | 0.0058 | 0.0084 | 0.0133 | 0.0219 | 0.0358 | 0.0542 |
| enemy, dead | 0.0021 | 0.0039 | 0.0077 | 0.0153 | 0.0305 | 0.0612 |

The shares move with the team size (an own ship in an enemy's sight at 2 ticks: 0.44 at 1v1,
0.71 at 4v4, 0.85 at 16v16; an own ship dead by 64 ticks: 0.0003 / 0.044 / 0.069), so at
another size the head starts off its base rate and the baseline measure is the 4v4 one.

**2, hits in the window (`horizon_incoming`).** `horizon_incoming`: none / a bullet / a
collision on ticks t to t + h - 1, the one-tick head's three classes (`INCOMING_CLASSES`)
with its rule carried to the window: a window with any collision is a collision, otherwise
any real bullet is a bullet. The classes were kept (not hit / no hit) because the one-tick
head's reason holds at any horizon (a collision is predictable from the geometry of two seen
ships, a bullet needs memory of who fired), and P(hit) is 1 - P(none). A count of hits was
left out: the damage head carries it. `horizon_damage`: the window's total damage (bullets
plus collisions, before the shield's clamp) as HL-Gauss targets on `DAMAGE_COLUMN`'s 31 bins
and knee 8 with the upper end grown to the window's measured range (`horizon_damage_columns`,
`HORIZON_DAMAGE_RANGES`), trained on the rows with a hit in the window. Measured 4v4 shares
and the damage's ranges (the 99.9th percentile over struck rows, the largest of the three
team sizes, rounded out, never under the one-tick 60):

| | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| bullet | 0.0144 | 0.0220 | 0.0351 | 0.0583 | 0.0986 | 0.1675 |
| collision | 0.0012 | 0.0023 | 0.0045 | 0.0088 | 0.0174 | 0.0342 |
| damage, upper end (points) | 60 | 60 | 70 | 96 | 110 | 120 |

Hit within 64 ticks at 1v1 / 4v4 / 16v16: 0.067 / 0.202 / 0.277.

**4, the shield at the longer horizons (`horizon_shield`).** The shield's plain change over
h ticks, HL-Gauss on 63 bins, its own head column per longer horizon (`horizon_shield_columns`):
not a next-state column, so the next-state head stays one rectangle of the same columns at
every horizon and the one-tick column (98.9% of its 4v4 rows exactly 0: why queue item 25
dropped it) is never built. It differs from the damage head: the motion rows (ships alive
and seen at the end), net of the recharge and after the clamp. Exact zeros at 4v4: 97.9% at 4
ticks, 95.0% at 16, 86.0% at 64. Knee 8 at every horizon (a bullet's scale does not grow
with the horizon; measured against linear and knee 1 on the rows that changed, the comment
at `SHIELD_COLUMN`).

**6, the angle of attack (`angle_column`).** The wrapped change of `State.angle`, one more
motion column at every horizon, in the next-state term and under its coefficients, with the
others' rows. The switch does not touch the `next_state_columns` field: the head's columns
are `ModelConfig.motion_columns`, the field as given and then `ANGLE_COLUMN` when the
switch is on, and every reader (`next_state_size`, `next_state_head_columns`, the record's
sizes, `next_state_change`, the priors, the diagnostics) goes through it. So
`replace(config, angle_column=False)` drops the column, a saved config says what was set,
and a config is the same model after replace, pickle or the run config's JSON. Listing the
angle in the field and setting the switch is refused. Knee 4.7e-3 rad, the median |change| at one tick
(measured occupancy at `ANGLE_COLUMN`), scaled with the range at the longer horizons as the
other columns'.

Measured ranges (`docs/rewrite/sections/horizon-events/measure.py` and `events_*.json`, the
method and sizes of "Next-state horizons": the default scripted agent against itself, the
training game, CPU, 2026-12-12; 4v4 128 environments x 3,000 ticks, 1v1 512 x 2,000, 16v16
32 x 2,000; the largest |0.1st| or |99.9th| percentile over the three sizes, rounded out):

| Column | 1 tick | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| angle (rad) | 0.09 | 0.18 | 0.33 | 0.54 | 0.76 | 0.95 | 1.2 |
| shield (points) | 8.8 (anchor only) | 18 | 31 | 44 | 58 | 70 | 82 |

**5, the enemy's action (`enemy_action_head`).** The 42-way joint action each visible living
enemy chooses ("locks in") on tick t: the same moment and the same thing the policy head
chooses for the seat's own ships. It is the true `pending` of the state after the step,
which the next tick applies (the one-tick action delay), recorded as one more column of the step's record
(`next_state_target`, `enemy_action_targets`). One tick only. The seat never observes an
enemy's pending action (`Obs.pending` is `NO_PENDING` on enemy rows), so the label is not in
the input. The bias starts at 0 (uniform, ln 42 = 3.74 nats: the baseline measure); no
marginal was measured, because the enemy is the league's mix and not the scripted agent
alone. It is not a prediction of future state, so its term is outside the next-state
budget, with its own `enemy_action_coefficient`. core-decisions.md 6.4(7) reads "No enemy-action head for now": that decision stands
as the default; this branch offers the head as an option for an arm.

**Priors.** `priors.json` has a record for the angle column (one tick; its longer horizons
start from it, as every next-state column's) and for the shield and damage columns at the
measured horizons 2 to 64 (`docs/rewrite/sections/horizon-events/make_priors.py`, the 4v4
subsample). A horizon between two measured ones has an interpolated support and no record:
its shield and damage heads start uniform. The supports and shares are refused beyond 64
ticks.

Not done: the fate and incoming shares are 4v4's at every team size; no prior for the
enemy's action; the one-tick own in-sight share came out 0.709 here against `SEEN_RATE`'s
0.588 of 2026-11-29 (the same test and method on a 3,000-tick run; not looked into, and
`SEEN_RATE` is unchanged). Tests: `tests/test_optional_heads.py`.

## Nearest-ship attention (`ModelConfig.ship_attention_nearest`, off by default)

`ship_attention_nearest = (allies, enemies)`: in every spatial sublayer a ship token's keys
among the ship tokens are itself, its `allies` nearest living team-mates and its `enemies`
nearest living ships of the other team (fewer when fewer live); with packed games only its own
game's. Every ship row is a query under the rule, the viewer's ships and the enemy rows alike
(team-mates by the observation's same-team flag, `feedforward.SAME_TEAM`).

- **Distance:** between `Obs.pos`, the position each token's code is built from (the code adds
  the episode's offset, which cancels in a distance), so an enemy under fog is at its
  last-seen position, as the model sees it. Ties are broken by `torch.topk`.
- **Unchanged:** the game token stays a key of every ship (a trunk token or the "cross" map
  memory row) and, as a trunk token, a query over every living ship; the fields stay keys of
  every token. The field slots do not depend on team size (`bnb.game.field_slots`: the game's
  `field_count` only). Dead and padded rows are not keys, as without the setting, and their
  own rows' outputs are as meaningless; a dead query keeps the nearest living ships.
- **Mask:** `nearest_ship_keys` gives (T, E, N, N) bool per tick from the positions (a topk
  per group over the distances with `count` infinite columns appended, so no branch on N);
  the attention mask becomes per query, (T E, 1, Q, K), as packed games' is. One compiled
  graph for every team size (fullgraph, dynamic sizes: one frame for 4v4, 16v16, 64v64 on
  the CPU). With `attention_scales_with_keys` each query's ln(n) counts its own keys.
- **No parameters:** any checkpoint runs with or without it. At 4v4 a ship has at most 3
  allies and 4 enemies, so (3, 4) keeps every key; the outputs at 4v4 are bitwise equal to
  the unmasked network's on the CPU (step and sequence, every game_token mode, with dead
  ships). An evaluation agent sets it per checkpoint (src/bnb/eval/NOTES.md "Entry points").

Tests: `tests/test_nearest_attention.py` (no change at 4v4, step and sequence, with dead
ships; at 8v8 the outputs differ and every head's attention weight on a ship outside the
nearest set is zero, on the game token and fields positive; the mask against a sorting
reference, packed games kept apart).

## Aggression dial input (`ModelConfig.aggression_input`, author 2026-12-19; off by default)

The learner's aggression dial (src/bnb/learn/NOTES.md "Five reward levels and the aggression
dial") gives each ship its own a > 0; ln a is one more per-ship input feature of the own
team's ship tokens, like every other own-team feature. Where it enters: Obs.ship carries one
more column (the last; the rollout writes each own-team ship's ln a there), which
`Policy._split_aggression` takes off the features and zeroes on every row without the
SAME_TEAM flag: the other team's tokens carry no dial (the opponent's dial is not
observable). It then enters through `aggression_encoder` (one Linear 1 -> 2 width, no bias,
initialised to zero) as a term added to the ship token's first projection (`Encoder`'s
`ship_term`, before the shared projection), the same as one more input column of that
projection. So the whole trunk plans with it, every head reads it, and team-mates see each
other's dials through attention as they see any other team-mate feature. With a = 1 (ln a =
0) the term is zero: the outputs are those of the same weights without the option. Attention
trunk only: `ModelConfig` refuses the option with a feed-forward kind.

An observation without the column (an evaluation's: bnb.eval builds views from the game
alone) takes ln a from the `log_aggression` buffer (0 unless set; non-persistent, so not in
the state dict; per network in the runner's stacked buffers) on every own-team row: bnb.eval's
`:aggression=A` sets it. The parameters exist only with the option (`aggression_encoder.weight`,
2 x width numbers); a checkpoint without it has no such key and loads as before (CHECKPOINT_ABSENT
needs no entry: the default is off). bnb.train sets the option from
`LearnConfig.aggression_dial` and refuses a policy whose option disagrees; from `--start` a
checkpoint without the input gets a fresh (zero) one (bnb.train OPTIONAL_MODULES).

Weights per level (`ModelConfig.aggression_level_inputs` K > 0, off by default; set from
`LearnConfig.aggression_mode` "levels"): the same input with K columns of ln w (one per varied
reward level) in place of the one ln a, through `aggression_level_encoder` (one Linear K -> 2
width, no bias, zero at the start) and a `log_aggression` buffer of K entries (bnb.eval's
`:levels=W1/...`). It excludes `aggression_input`. The encoder has its own name, so from
`--start` a dial checkpoint's one-column `aggression_encoder` is dropped and the per-level one
starts at zero (OPTIONAL_MODULES); from a BC checkpoint that played every dial at 1 (its dial
encoder still zero) that start is the same policy.

Tests: `src/bnb/learn/tests/test_aggression.py` (a = 1 equals the policy without the input,
through the column and the buffer; one ship's dial changes that ship's outputs and no other
row's; the buffer equals the column filled on every row).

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
- Not here: zones, an enemy-action head, a game-token outcome head (an
  ablation arm only).
