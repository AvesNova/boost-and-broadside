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
  (3) and the damage logits (31), the map-edge logits (63) and, given a `PairQuery`, the
  pairwise head's logits ((T, E, 2K, 6, 127) and the field pairs' (T, E, K_f, 63);
  `geometry.py`).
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
  `position.py` (position codes, `Rotary`),
  `value.py` (`symlog`, `symexp`, `buffered_centres`, `hl_gauss_targets`, `decode_value`,
  `value_bin_centres`).
- `next_state_target(config, state, next_state, step_out, tick_length)` makes the next-state
  head's targets of one game step (collect records them); `next_state_cross_entropy` is the loss.
- `geometry.py`: the relative-geometry heads (`PairHead`, `PairQuery`, `GeometryColumn`, the
  columns, the circular supports and their HL-Gauss targets); the learner picks the pairs and
  makes the targets (`lean.learn.geometry`).

## Shape

Width 128, 2 blocks (each one temporal sublayer, then two spatial), 2 heads of 64, MLPs 4 x
width, heads hidden 256, map memory width 64. Trunk tokens `[game, ship 0 .. N-1]`; fields are
keys and values only. Carry `(blocks, E, 1 + N, 4, width)` float32: per token the RG-LRU state
and the convolution's last three inputs. **2,378,687 parameters** with the geometry heads
(197,688 of them the geometry heads: the pair head 148,217 and the map edge), 2,180,999
without (`geometry_heads=False`); until queue item 25 2,301,906 and 2,152,738. The speed of
the whole loop is in `lean/learn/NOTES.md`.

## The pieces

- **Encoder:** per kind (ship, game, field) `gelu(norm(Linear))`, then a shared Linear and norm.
  The game token = `Obs.globals` (`contract.GLOBAL_COLUMNS`, 9 since 2026-11-28: the zone now
  and at its stage's end, the time to the stage's end, the alive fractions) + the position code
  of the map centre (the origin, offset like any token). A checkpoint from before 2026-11-28
  (3 globals) does not load: the game encoder's first Linear changed width.
  A ship = `Obs.ship` + fog pair (`visible`, `since_seen`) + position code of `pos + offset` +
  the pending action as an embedding (row 42 = none, a zero row).
- **Spatial:** pre-norm attention of the trunk tokens over trunk tokens and fields in one
  softmax, an element-wise sigmoid gate after the values are rotated back, a gated MLP. No
  biases, no null key.
- **Temporal:** Griffin's recurrent block (4-tap causal convolution, RG-LRU) by
  `linear_scan` (core-decisions "The training-path fixes"), then a gated MLP. Resets and masks are folded into decay and update. A state
  starting from zero takes its first input at scale 1 (recurrentgemma's rule), which makes
  `step` and `sequence` agree without a flag in the carry.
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
- **Position codes** (`ModelConfig.position_code`): "fourier" (default, 3 directions x 6 periods
  64 m to 20 km), "grid_cells" (an experiment arm), "v2_codes". The random position offset's range
  is the code's coarsest period (`draw_position_offset`).
- **Heads:** `last(gelu(norm(first x)))`. Group 1 (every tick): policy and value. Group 2
  (`sequence` only): next state, hit (the shooter's: missed, hit an enemy, hit a team-mate),
  incoming hit (the target's: none, a bullet, a collision on the step), damage (of a step
  with a hit) and the map edge.
  The pairwise head (`sequence` only, given pairs) below.

## Next-state head

63 bins per column, HL-Gauss cross-entropy (sigma 0.75 bin widths in bin space), nats per
column: ln 63 = 4.143 at a uniform prediction (a fresh head starts at its measured
marginal, below that). Bin counts per head since queue item 25 (one count per head from
15 / 31 / 63 / 127, 2^n - 1; docs/rewrite/sections/heads-25.md): the critic and the
next-state columns 63, the ship pairs 127, the field and map edge 63, the damage 31.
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

## Geometry heads (queue item 8c, author 2026-11-28)

Representation shaping: the current geometry as the team sees it, exact targets from the game's
own functions (`lean.game.pair_geometry`, `field_edge_distance`, `geometry_record`'s edge
column; `lean/game/tests/test_geometry.py`). Rows the team sees: its living ships and the
enemies visible this tick; a pair with a hidden or dead ship is masked (`lean.learn.geometry`).

- **Pairwise head** (`PairHead`): per ship two projections of its normed trunk token to
  128, u (the ship's side, shared) and v (the other ship's side); fields their own
  other-side projection of the map memory. A pair is GELU(RMSNorm(u_i x v_j)) (queue item
  25, author 2026-11-29: the product combine for every pair head, the ship pairs and the
  field pairs each their own norm; the norm sets the product's scale, which is the
  product of the sides' scales, at initialisation and throughout; MFB's normalisation
  after the product, Yu et al. 2017), then one Linear for all six columns (one bin
  count, 127: logits (T, E, 2K, 6, 127), rows K..2K-1 the reversed order, which only the
  order-dependent columns train). No per-side gates by default (the author, ~13:50: with a
  product the two gates would merge into one joint gate sigma(g_u) sigma(g_v), and the
  product, norm and GELU supply the nonlinearity; `pair_gates=True` brings them back);
  `pair_combine="sum"` is item 8c's GELU(u_i + v_j). The learner samples K pairs per view
  and tick before the pair layers (cost scales with K).
- **Ship pairs** (first < second, the upper triangle): range, range rate, line-of-sight rate
  (symmetric) and the energy difference (antisymmetric: first minus second; the lower triangle
  would be its negative) on one order; the antenna train angle and the gun solution error in
  both orders (first on second, second on first). Aspect angle and heading crossing angle
  follow from the train angles in both orders (aspect = pi - the other's train angle; the
  crossing angle = own train angle - the other's + pi), so they are not predicted.
- **Ship-field pairs:** the signed distance to the field's edge (the middle of its band,
  negative inside).
- **Map edge:** the signed distance beyond the zone's current edge (`lean.game.boundary_distance`
  at the row's tick: it follows the shrinking radius), per ship on the auxiliary head group.
- The gun solution error: from the launch direction of a shot now (velocity + muzzle along the
  nose, over the map, no spread) to the lead point (the target at its world velocity after the
  bullet's drag-law time of flight, 3 fixed-point passes, capped at the bullet's life). A
  bullet the game's `bullet_motion` flies along it passes the target within 3 cm (open map,
  150-550 m; the test).

Supports: every column a categorical in nats, HL-Gauss sigma 0.75 bin widths, a head's
columns stacked (`SupportTable`: one batched target, log-softmax and cross-entropy;
`support_targets` does the linear clamp and the circle's wrap per column by a mask). Linear and
symlog columns use `buffered_centres` (the measured range plus 3 buffer columns each end, as
every support here). Angles are a circle of bins over (-pi, pi], uniform in s = symlog(angle,
knee) (knee 0: uniform), the Gaussian wrapped onto the circle (each bin takes the mass at
its nearest image; no seam at +-pi).

Ranges measured 2026-11-28 (queue item 15, the core rules with the shrinking zone; the
default scripted agent against itself, training game, every 8th tick on 256 environments,
both views, the rows the team sees; 4v4 5.3M ship pairs, 24.7M ship-field pairs, 2.5M ships;
also 1v1 and 16v16; `docs/rewrite/sections/calibrate-15/`): each range the 99.9% interval over
the three team sizes rounded out; each knee about the finest scale that matters, traded
against the bins' balance. The ship-pair columns (first measured ~04:00 on the fixed arena)
still fit and are unchanged; the field edge and the map edge changed. Bin widths in target
units: innermost, outermost. Occupancy (4v4 / 1v1 / 16v16): bins holding 99% of the mass, the
largest bin's share.

Bins below are item 15's 32 (and the occupancy at 32); since item 25 the ship pairs have
127 and the field and map edge 63 (widths and occupancy at every count in
docs/rewrite/sections/heads-25.md).

| Column | Bins | Range | Knee | Bins: innermost, outermost | 4v4 0.1% / 50% / 99.9% | 99% in, largest |
|---|---|---|---|---|---|---|
| range (m) | 32 | 0 to 6,700 | 100 | 18 m, 1.75 km | 22 / 778 / 6,448 | 23 / 15 / 22, 6.9 / 10.6 / 11.9% |
| range rate (m/s) | 32 | +-1,000 | 50 | 13, 471 | -745 / -76 / 597 | 21 / 21 / 21, 9.8 / 6.4 / 9.7% |
| line-of-sight rate (rad/s) | 32 | +-6 | 0.05 | 0.021, 6.1 | -5.9 / 0 / 5.9 (1v1 +-8.6) | 22 / 25 / 20, 8.7 / 9.3 / 12.3% |
| energy difference (store) | 32 | +-33,000 (the full store) | linear | 2,640 | -32,820 / 0 / 32,810 | 26 / 22 / 26, 17.2 / 26.8 / 12.2% |
| train angle (rad) | 32 | circle | uniform | 0.196 (11.25 deg) | about uniform | 32 / 32 / 32, 7.2 / 8.0 / 5.4% |
| gun error (rad) | 32 | circle | 0.02 | 6.9 mrad, 0.73 | | 30 / 31 / 29, 8.6 / 9.6 / 9.2% |
| field edge (m) | 32 | -1,500 to 6,200 (-2,000 to 7,000) | 200 (50) | 50 m, 2.8 km | -1,424 / 2,107 / 6,068 | 23 / 23 / 23, 15.4 / 15.3 / 15.5% (was 21%) |
| map edge (m) | 32 (16) | -3,900 to 300 (-4,200 to 300) | 1,000 (100) | 77 m, 453 m | -3,831 / -1,516 / 60 | 19 / 20 / 19, 8.3 / 15.1 / 10.9% (was 6 of 16, 38-46%) |

Knees: range 100 m (collisions are tens of metres, the gun range 697 m); range rate 50 m/s; the
line-of-sight rate 0.05 rad/s (a sustained turn is 0.70 rad/s); the gun error 0.02 rad (a hit
needs about 8 mrad at 300 m: half the 4.75 m hit width); the field edge 200 m (the band is 160
m wide; knee 50 put 21% of the mass in one far bin); the map edge 1,000 m (the boundary ramp
is 300 m; the innermost bin 77 m). The map edge has 32 bins since 2026-11-28 (16 before, when
the scripted agent rarely neared a fixed edge; the shrinking zone brings every ship to it, and
16 bins left 6 for the mass). The bounded columns (range, energy difference, map edge) keep the
buffer columns beyond their hard bounds (unused bins, 3 of 32), for one support layout
everywhere.


`tests/test_model.py`: `sequence` equals repeated steps (resets, masks, fields, rotated
values on and off); a reset forgets state; padding and permutation leave real ships unchanged;
fields are an unordered memory; attention reads only relative positions; the rotary band ladder
and the coarsest band's recovery of separations to 0.1 m; one set of weights at any N and F;
initialisation and the heads at their starting values (the policy head small, the others at their recorded priors; test_priors.py: every default support has one); a state from zero takes its first input
unscaled; next-state targets, bins and loss; the incoming-hit class and damage from the record; the position codes; HL-Gauss targets; every support's 63-bin layout (0 a centre of a
symmetric range), the symlog round trip and HL-Gauss decoding within a bin on every support; backward
reaches every parameter and no masked row; Adam fits a tiny batch; bf16 is close to float32;
compiled `step` matches eager; the model reads fog; the circular bins wrap with no seam
(both knees), the gun-error circle is finest near zero, every geometry support's size; the
pairwise head reads only its two ships and the order.

## Open

- The value supports, next-state ranges, geometry ranges and hit shares are the game's of
  2026-11-28 (item 15, after items 12 and 13); measure again when the flight numbers, the
  lineup, the zone or the scripted agent change (`docs/rewrite/sections/calibrate-15/calibrate.py`
  and `analyse.py`, about 20 minutes on the laptop GPU for 1v1, 4v4 and 16v16).
- Grid cells (gain, phases, spacings) and the `v2_codes` period are builder picks.
- No parity test against v2's modules; no compiled or bf16 `sequence` test here (the learner's
  compiled tests cover the loss graph).
- The pairwise head has a ship and a field other-side projection; zones would add theirs.
- The map centre is the origin in three places: the game token's position code (`code(offset)`)
  and its rotary (identity: position 0, heading 0), and the fields' rotary heading (toward the
  origin). The zone's centre is the origin today (item 13); a moving centre (staged zones)
  would move the game token's code and rotary to the zone's centre (from Obs, not from the
  scaled globals) or add the zone as its own key. The position codes themselves (Fourier, 64
  m to 20 km, random offset over the coarsest period) and the rotary reach (twice the arena's
  diameter, `ModelConfig.for_arena` on the radius at the deal) read no zone and need no change.
- A checkpoint saved before the geometry heads does not load into a ModelConfig with them on
  (missing keys): load it with `geometry_heads=False` (no shim kept).
- A checkpoint saved before queue item 25 (2026-11-29) does not load: the next-state head
  lost the shield column, the auxiliary group gained the incoming-hit and damage heads,
  the pair head's Linears and bin counts changed (and the map edge's), and the
  ModelConfig field `value_levels` became `value_level_names`. Expected; no shim kept.
- The priors were measured on the scripted agent's 4v4 games; a run that changes a
  support or the lineup re-measures (`docs/rewrite/sections/heads-25/review.py`,
  `collect_damage.py`, `make_priors.py`; test_priors.py fails on a support without one).
- Not here: zones, nearest-k attention, an enemy-action head, a game-token outcome head (an
  ablation arm only).
