# Queue item 25: the output heads (2026-11-29)

The author's decisions of 2026-11-29: one bin count per head from 15 / 31 / 63 / 127; a head's
columns fused into one Linear and one batched log-softmax and cross-entropy; the product
combine for every pair head; prior biases on the categorical heads; the shield next-state
column replaced by a one-tick incoming-hit head and a damage head; new diagnostics. Progress
and times: `heads-25-progress.md`. Scripts: `heads-25/` (`review.py` the bin review,
`collect_damage.py` the incoming-hit measurement, `make_priors.py` the priors file).

## 1. Bin review

Data: queue item 15's collections (`calibrate-15/`, the default scripted agent against itself
under the training game; 4M-row subsamples per target; 4v4 and 16v16 here), read by
`heads-25/review.py`. For each support at 15 / 31 / 63 / 127 bins with today's range and knee:
the bin width in target units at typical values (bin space is uniform, so a symlog column's
width at x is the bin-space width times 1 + |x| / knee) and the occupancy (bins holding 99% of
the rows, the largest bin's share; each row to its nearest centre). Every non-circular support
keeps 3 buffer bins at each end, so 15 bins leave 8 intervals across the measured range.

### The rule

The game's finest scale for each head, with **about 4 bins across it**: the HL-Gauss target
(sigma 0.75 bins) puts 95% of its mass within +-1.5 bins, so a feature narrower than about 3 to
4 bins is smeared below the target's own width and the head cannot represent it however well it
learns. The smallest of 15 / 31 / 63 / 127 that meets it, which is a game-scale rule and not a
fit to today's occupancy. Where a head has no game scale finer than its target's own spread
(the next-state columns, the critic), the scale is the target's typical size (the median
|change|, one reward event's value).

### The game's scales

- **Aim**: a hit needs about 8 mrad of gun error at 300 m (half the 4.75 m hit width with the
  circle deflector; lean/game/NOTES.md).
- **Collisions**: hit radius 12 m (core 10 m), so two ships touch at 24 m.
- **Nose armour**: no bullet damage inside 30 deg of the nose, full beyond 45 deg: a 15 deg
  (0.26 rad) band on the train angle.
- **Zone**: the boundary damage ramps over 300 m beyond the edge (map edge).
- **Fields**: the band is 160 m wide (field edge).
- **Gun range**: 589 m (the near / far split of the diagnostics, 600 m).
- **Critic**: one hit's discounted value 0.219 damage units, a kill's 2.83 kill_death units
  (the event rule of the knees, lean/learn/config.py).
- **Damage**: a bullet's damage is at most 8 points x the kinetic factor (about 1.35 at the
  muzzle) x graze x armour; a collision takes up to the full 100-point shield.

### The table

Widths in target units; occupancy at 4v4 (99% in / largest bin). The chosen count in bold.

| Head (columns) | Range, knee | Finest scale | 15 | 31 | 63 | 127 |
|---|---|---|---|---|---|---|
| value damage | +-5.6, 0.0109 | one hit 0.219 | w 0.35; 7 / 52% | w 0.12; 18 / 41% | **w 0.051 (4.3 bins); 42 / 35%** | w 0.024; 89 / 31% |
| value kill_death | +-8.2, 0.141 | one kill 2.83 | w 3.0 | w 1.0; 18 / 44% | **w 0.43 (6.5 bins); 41 / 36%** | w 0.20; 87 / 30% |
| value outcome | +-10, linear | (time to the end) | w 2.5; 6 / 35% | w 0.83; 14 / 13% | **w 0.36; 30 / 6.1%** | w 0.17; 63 / 2.8% |
| next-state along (m) | +-0.53, 2.4e-3 | median 6.8 mm | w 12 mm | w 4.1 mm; 19 / 22% | **w 1.8 mm (3.8 bins); 43 / 10%** | w 0.83 mm; 91 / 5.4% |
| next-state across (m) | +-0.60, 0.0244 | median 30 mm | w 45 mm | w 15 mm; 19 / 11% | **w 6.4 mm (4.8); 44 / 5.7%** | w 3.0 mm; 94 / 3.6% |
| next-state heading (rad) | +-0.039, 7.7e-5 | median 1.1 mrad | w 1.8 mrad | w 0.60; 23 / 6.9% | **w 0.26 (4.2); 51 / 3.2%** | w 0.12; 109 / 2.0% |
| next-state speed (m/s) | +-3.6, 0.156 | median 0.25 | w 0.32 | w 0.11; 19 / 13% | **w 0.046 (5.4); 44 / 5.8%** | w 0.021; 93 / 2.8% |
| next-state energy | +-460, 0.18 | p90 162 (56% exactly 0) | w 318 | w 106; 21 / 59% | **w 45 (3.6); 47 / 58%** | w 21; 101 / 58% |
| pair range (m) | 0-6,700, 100 | 24 m at 20 m range | w 63 | w 21 (1.1 bins); 22 / 7.2% | w 9.0 (2.7); 50 / 3.1% | **w 4.2 (5.7); 106 / 1.5%** |
| pair range rate (m/s) | +-1,000, 50 | (none finer than its spread) | w 38 at 0 | w 13; 20 / 10% | w 5.4; 45 / 4.4% | **w 2.5; 97 / 2.1%** |
| pair line-of-sight rate (rad/s) | +-6, 0.05 | aim: ~40 mrad/s over a 0.2 s flight | w 60 mrad/s | w 20 (2 bins); 21 / 9.2% | w 8.6 (4.7); 49 / 4.0% | **w 4.0; 104 / 1.9%** |
| pair energy difference | +-33,000, linear | (none) | w 8,250 | w 2,750; 25 / 25% | w 1,180; 55 / 18% | **w 550; 117 / 13%** |
| pair train angle (rad) | circle, uniform | armour band 0.26 rad | w 0.42 | w 0.20 (1.3); 31 / 7.8% | w 0.10 (2.6); 62 / 3.9% | **w 0.049 (5.3); 125 / 1.9%** |
| pair gun error (rad) | circle, 0.02 | aim 8 mrad | w 19 mrad | w 9.2 mrad (0.9); 29 / 8.9% | w 4.5 (1.8); 58 / 4.6% | **w 2.2 (3.6); 117 / 2.3%** |
| field edge (m) | -1,500 to 6,200, 200 | band 160 m | w 140 at 0 | w 47 (3.4); 22 / 16% | **w 20 (8); 51 / 7.0%** | w 9.3; 108 / 3.2% |
| map edge (m) | -3,900 to 300, 1,000 | ramp 300 m | w 231 at 0 | w 77 (3.9 at 0; 3.0 at -300); 19 / 8.7% | **w 33 (9); 43 / 3.8%** | w 15; 91 / 1.8% |
| damage (points), new | 0 to 60, 8 | one bullet 8 points | w 4.3 at 8; 7 / 52% | **w 1.4 at 8 (5.6 bins across a bullet); 18 / 32%** | w 0.61; 40 / 18% | w 0.29; 83 / 9.8% |

The pair columns share one count (one Linear for all six): 127 is set by the gun error (8 mrad
needs 127: 3.6 bins; 63 gives 1.8), which the range (the 24 m collision distance) and the
train angle (the armour band) also need. The value supports stay 63 (one hit's value 4.3 bins,
a kill's 6.5); the next-state columns stay 63 (4-5 bins across the median change); the field
edge and the map edge go from 32 to 63 (31 would put 3.4 and 3.0-3.9 bins across the band and
the ramp, just short). Before this item: value and next-state 63, every geometry column 32
(an even count: no bin centred on 0 of a symmetric range).

**Ranges and knees: kept.** None is clearly wrong. Notes: the energy difference is linear over
the full store with its largest bin 13-18% at 63-127 bins (a store-matched pair sits at 0;
fine); the next-state energy has 56% of its rows exactly 0, which no knee spreads (irreducible);
the train angle stays uniform (author, 2026-11-29). The gun error's knee (0.02) and the 127
bins together put 2.2 mrad bins at the 8 mrad tolerance.

**Cost.** The pair logits are (T, B, 2K, 6, 127) with K = 8: 12,192 floats per view and tick
(6,048 at 63, 3,072 before at 32); a rough count of the trunk's saved activations per view and
tick is of order 100k floats, so this is not free; the loss runs in float32. To check on the GPU: steps/s and peak memory against
core (section 6).

## 2. The fused heads

- **Pairs** (`lean.model.geometry.PairHead`): one `ship_last` Linear(hidden, 6 x 127) over the
  forward and reverse pair rows together, (T, B, 2K, 6, 127); one `support_targets` (HL-Gauss
  for linear, symlog and circular columns in one pass: the circle's offset wrap and the
  linear clamp chosen per column by a mask) and one log-softmax and cross-entropy over (rows,
  columns). The reverse rows (second on first) train only the order-dependent columns: a
  per-column order weight (`Policy.pair_order_weights`: 0.5 / 0.5 for train angle and gun
  error, 1 / 0 for the others), exactly the old per-column sums. The symmetric columns' reverse
  logits are computed and multiplied by 0 (4 x 127 outputs of a 128-wide Linear on K rows:
  cheaper than a second Linear and a second cross-entropy).
- **Value, next state**: already one Linear and one batched cross-entropy each (unchanged).
- **Field edge, map edge, damage**: one column each, the same `support_cross_entropy`.
- A head's columns must share a count (`support_table` raises otherwise): the author's one
  count per head.

## 3. Product combine

pair = GELU(RMSNorm(u_i ⊙ v_j)), then the output Linear; u and v plain Linears of the normed
token (or map memory) with no per-side gates (author 2026-11-29 ~13:50: with a product the two
sigmoid gates merge into one joint gate sigma(g_u) sigma(g_v), and the product, RMSNorm and GELU
already supply the nonlinearity; a simplification, not a claim that the gates are exactly
redundant). `pair_gates=True` brings the gates back; `pair_combine="sum"` is item 8c's GELU(u +
v). The ship pairs and the field pairs each have their own norm after the product; no other
norm is added (a norm discards magnitude).

### Literature (short check)

- **GLU, Dauphin et al. 2017** ("Language Modeling with Gated Convolutional Networks"): h =
  (XW + b) ⊗ sigma(XV + c), a multiplicative gate whose linear path keeps the gradient from
  vanishing; standard init, no normalisation of the product.
- **GLU variants, Shazeer 2020** ("GLU Variants Improve Transformer"): SwiGLU, GEGLU and the
  bilinear form (no nonlinearity on either side, (xW) ⊗ (xV)), all better than ReLU / GELU
  FFNs at matched parameters; the bilinear form is close to the gated ones. The product
  itself is a sufficient nonlinearity, which is what dropping the gates leans on.
- **Jayakumar et al. 2020** ("Multiplicative Interactions and Where to Find Them", ICLR): the
  multiplicative interaction f(x, z) = z^T W x + U z + V x + b unifies gating, hypernetworks,
  FiLM and attention, and strictly enlarges the functions a layer of a given size represents;
  they recommend it for fusing two streams (here: the two entities). A low-rank W factorised
  as U^T diag(.) V gives the Hadamard form (Ux) ⊙ (Vz) followed by a Linear: exactly the pair
  head's u ⊙ v then the output layer.
- **Low-rank bilinear pooling** (Kim et al. 2017, "Hadamard Product for Low-rank Bilinear
  Pooling"; Yu et al. 2017, MFB, ICCV): the same (Ux) ⊙ (Vz) form for two-modality fusion. MFB
  normalises after the product (a signed square root, then L2): in their ablation the L2
  normalisation is worth about 3 points of accuracy, and without it the output distribution
  "varies seriously over the entire training course". The product's scale is the product of
  the two sides' scales, so it drifts quadratically and is off at initialisation (two
  unit-variance factors give unit variance but heavy tails; with PyTorch's default Linear init
  on normed inputs each side has variance about 1/3, the product about 1/9). An RMSNorm after
  the product is the standard fix and holds the scale throughout (here: before the GELU, so the
  GELU sees unit-RMS inputs as everywhere else in the model).
- **Init**: no special rule in these papers beyond the standard fan-in init of each side; the
  norm after the product removes the scale question, and the output layer keeps its small
  gain (below).

## 4. Initialisation

- **Policy head**: the last layer orthogonal with gain 0.01, bias 0 (Andrychowicz et al. 2021,
  "What Matters in On-Policy RL": the policy's last layer scaled down 100x, one of their
  strongest choices; a near-uniform policy at the start).
- **Value and auxiliary categorical heads**: the same small weight gain, and the output bias at
  the log of the target's marginal over its bins (Lin et al. 2017, "Focal Loss for Dense
  Object Detection": the prior bias b = -log((1 - pi) / pi) for the rare class, so the first
  updates are not dominated by the base rate; Karpathy's "init well" in "A Recipe for Training
  Neural Networks" (2019) is the same for regression and softmax heads). With small weights the
  softmax equals the prior whatever the input, so the initial loss is the cross-entropy of the
  targets against their own marginal instead of ln(bins). The hit head did this already with
  its class shares.
- **The marginals** (`lean/model/priors.json`, written by `heads-25/make_priors.py`): the mean
  HL-Gauss target (sigma 0.75 bins) over the measured rows, which is the constant prediction
  with the least cross-entropy; mixed with 1% of the uniform distribution (`PRIOR_FLOOR`: no
  bin starts below 0.01 / bins, costing at most 0.01 nats) so a bin the measurement left empty
  stays reachable. Each record holds the support it was measured on; a support without a
  matching record keeps bias 0 and `lean/model/tests/test_priors.py` fails, so a changed range
  or count needs a new measurement. The critic's supports live in the learner's config, so
  `lean.train` checks them against the records and starts a level uniform where they differ.
  Sources: value levels (perfect-critic Monte Carlo returns), next-state and geometry columns:
  item 15's 4v4 collection (1M-row subsamples); the damage and the incoming-hit shares: the
  collection below.
- **Prior means (flag)**: a fresh critic now decodes damage -0.0005, kill_death -0.007 and
  **outcome +0.97** (of +-10), not 0 as the uniform softmax did (lean/learn/config.py: "an
  untrained critic reads 0"). The outcome marginal is over living ships' rows, and the winners
  keep more ships alive (survivorship), so it leans positive. Built as decided (the measured
  marginal); mirroring the critic's marginals (the mean of each with its reverse) would restore
  the 0 reading if wanted.
- **Initial losses**: each head's prior entropy against ln(bins): value 3.1-3.3 of 4.14,
  next-state 2.8-3.9 of 4.14, pairs 4.4-4.8 of 4.84, field 3.4 and map edge 3.7 of 4.14,
  damage 2.2 of 3.43 (nats; on the measured data, the cross-entropy at the start is about
  these plus the 0.01 of the floor).

## 5. The incoming-hit and damage heads

The shield next-state column is gone (99.3% of its rows were exactly 0, so it taught almost
nothing). In its place, on the auxiliary head group:

- **Incoming hit** (`incoming`): P(what hits this ship on this tick's step), a categorical over
  none / bullet / collision.
- **Damage** (`damage`): the step's damage given a hit, a categorical in shield points (31
  bins, 0 to 60, knee 8: section 1), trained only on the rows with a hit.

**Bullets and collisions split.** The bullets are invisible to the agents, so predicting a
bullet hit needs memory of who fired and when, which is the point of the head; a collision is
between two ships the team sees, which the geometry predicts. One merged class would let the
geometry carry the collision part of the probability and blur the bullet signal. They also
differ: 16 times as many bullet steps, and the damage (median 7.0 points for a bullet step,
13.5 for a collision). A step with both is a collision (155 of the 2,652 collision steps). The
shooter's hit head (did my bullet hit an enemy, a team-mate or nothing) stays as it was.

**Labels from the existing record.** `next_state_target` now records, after the five
next-state columns, the step's damage taken by kind (`INCOMING_COLUMNS`: real bullets' and
collisions', summed over the attackers, before the shield's clamp; `StepOut.bullet_damage`,
`collision_damage`). The boundary damage is left out (a function of the position the ship
sees). The record keeps its name and place in the store (float16): no new rollout field, and
rollout.py's only change is `config.bins` -> `config.value_bins` (the renamed field).
`incoming_targets` reads the class and the damage off the record.

**Rows.** Every observed row (alive at the step's start, own or visible), so the step that kills
a ship counts as a hit (the next-state rows exclude it). A one-tick target needs no later tick:
no row is lost at a segment's end or an episode's end. Longer horizons (4, 16, 32 ticks) are
planned (noted in the code); they would mask the rows whose horizon passes a segment's or
episode's end, as the hit labels do (`store.unresolved_rows`).

**Normalisation.** Both nats per observed row: the damage's cross-entropy summed over the hit
rows and divided by the observed count (the store's counts have no hit count, and adding one
would need a new resident record). So each hit row weighs as a row of any other per-ship head,
and the term's size follows the hit rate (about 0.75%: the damage term is small, by
construction). Coefficients 0.05 each, as the shooter's hit head (PROVISIONAL).

**Measured** (`heads-25/collect_damage.py`: the default scripted agent against itself, 4v4,
the training game, 256 environments x 4,000 ticks on the CPU, finished games re-dealt; 6.17M
ship steps): none 99.254%, bullet 0.703% (43,387 steps), collision 0.043% (2,652); 2,497 hit
steps had no bullet, 43,318 one shooter, 224 two. Damage on the 46,039 hit steps: 1% / 10% /
50% / 90% / 99% / 99.9% = 0.024 / 2.6 / 7.1 / 8.7 / 27 / 51 points, largest 90. 1% of the hit
steps take under 0.025 points (grazes at the hit radius's soft edge); they count as hits, as
the game counts them. 4,132 of the hit steps killed the ship.

## 6. Diagnostics

In `lean/learn/diagnostics.py`; the item 22 names are kept, these are added (panels in
`lean/wandb_views.py`, "Losses" and "Heads in game units").

- **Every update (inside the compiled loss, reductions only):** the loss terms `incoming` and
  `damage`; `heads/incoming/{predicted,realised}_{bullet,collision}` and
  `heads/incoming/base_rate_nats`, the log-loss of the base-rate predictor (the measured class
  shares, which are the head's initial biases) on the same rows, to set against `incoming`.
- **The diagnostics pass (every 16 updates, eager):**
  - every geometry column's baseline `heads/{pair,field,edge}/baseline/<column>_<unit>`, the
    constant predictor of the pass's rows: the **weighted mean** for the linear and symlog
    columns, the **median** for the angles (train angle, gun error; of the values wrapped to
    (-pi, pi], the error wrapped), per micro-batch;
  - near / far splits `heads/pair/{error,baseline}/{near,far}/<column>_<unit>` (pairs nearer
    than 600 m, about the 589 m gun range) and the gun error near the nose
    `heads/pair/{error,baseline}/nose/gun_error_mrad` (|gun error| under 0.1 rad, where the 8
    mrad aim tolerance decides a hit);
  - the field edge's `heads/field/{error,baseline}/{near,far}/field_edge_m` (the edge nearer
    than 500 m, inside included);
  - the damage head's `heads/damage/{error,baseline}/damage_points` (the hit rows; the
    baseline their mean damage);
  - these are RATIO measures: the numerator and the denominator are summed over the pass's
    micro-batches and divided at the end, so a split's mean is over all its rows whatever the
    micro-batching (`diagnose`). A group with no rows on a pass (a short run's near pairs or
    hits) is left out of that pass.
- Removed: `heads/next_state/{error,baseline}/shield_points` (the column is gone; its panel
  went with it).

## 7. Checks

CPU only (OMP 4; the GPU held bnb-22-rl-resume).

- Quick tier on the touched files (`-m "not slow"`): lean/model/tests/test_model.py,
  test_priors.py, lean/learn/tests/test_geometry.py, test_diagnostics.py, test_learn.py,
  test_hit_head.py, test_recipe.py, test_gradients.py, test_rewards.py, test_wandb_views.py:
  all pass. test_wandb_views' offline build needs `wandb_workspaces`, which the v2-run22b
  venv lacks (an environment gap, not this branch: it passes with the v2-logging22 venv).
- lean/learn/tests/test_compiled.py (slow, CPU): 5 passed in 17 min (compiled collect and
  update, the loss equal to eager, fullgraph, static through the league); the only warning
  is the existing lru_cache one at returns.py:49.
- ruff check and format: clean.
- Traced operations (Dynamo, compile_check's miniature on the CPU with the counting backend;
  core e71df993 -> heads-25), one graph each, no graph break:

| Graph | core | heads-25 | change |
|---|---|---|---|
| minibatch_loss | 1,779 (AOT forward 2,008, backward 2,223) | 1,656 (1,947, 2,271) | -6.9% (AOT -3.0%, +2.2%) |
| advance | 3,360 | 3,357 | -0.1% |
| act | 577 | 577 | 0 |
| scripted_actions | 7,036 | 7,036 | 0 |
| slot_actions | 720 | 720 | 0 |
| merge_league | 27 | 27 | 0 |

  The loss graph shrank: the six per-column pair Linears, targets and cross-entropies became
  one each; the new heads (incoming, damage, the base-rate measure) and the norms cost less
  than that saved. advance: the shield column out, the two damage sums in (3 fewer).
- Bin-count tests now check 2^n - 1 counts; the prior tests check every default support has a
  matching record; the bf16 test's value tolerance is 0.12 (0.074 to 0.090 measured over
  eight seeds with the prior biases, which bf16 rounds by about 0.02; the bug it guards drifted
  0.18 to 0.26).

For the coordinator (GPU): the cold compile against the 175 s budget (compile_check.py); steps/s
and peak memory against core on the real trainer for a few updates (the pair logits are
12,192 floats per view and tick at 127 bins, 4x item 8c's; the loss is float32); and that
the first update's `next_state`, `pair`, `value` start below ln(bins) (the priors), and
`incoming` near `heads/incoming/base_rate_nats`.
