# Queue item 26: why the field-edge head does not learn (2026-11-29)

Branch `fields-26` (from core 702b41b8). Progress and times: `fields-26-progress.md`. Scripts
and logs: `fields-26/` (CPU only, in bnb.slice).

## Answer

The cause is not a data, target or measurement bug. It is a **frame mismatch in the head's
wiring**. The two inputs the field path multiplies hold position in frames that do not meet:

- **The field side** is the raw map memory (`Encoder`, lean/model/policy.py:431-442). Its only
  position is `code(field_pos + offset)` (policy.py:766), so the field's place is known only
  in the *offset frame*: a random translation of up to 10 km per episode
  (`draw_position_offset`, policy.py:270). The memory never passes through the trunk. Only
  attention reads it, after a rotary rotation (policy.py:778, 505-508).
- **The ship side** is the trunk token after 2 blocks (`pair_head(ships, field_memory, query)`,
  policy.py:827). By then the trunk keeps position the way its losses use it: |pos| and the
  relations it gets from rotary attention. It has dropped the ship's own offset-frame code.
- `PairHead` (lean/model/geometry.py:250-259) then forms GELU(RMSNorm(u_ship ⊙ v_field)). That
  product can only compare the two positions if both sides carry the same frame. Here they
  don't, so the head can do little better than a constant plus coarse radial cues. Its
  correlation with the target is 0.41.

The trunk does hold the geometry, in its own relative (rotary) frame. A head that reads the
pair in that frame recovers it (E6 below).

## Evidence

All the real-data numbers come from arm 3's BC checkpoint `bc_000060817408.pt` (update 58).
The data is 24 environments x 300 ticks of 4v4, collected on the CPU with lean's own `collect`.
Every observed ship-field pair is used (774,500). Splits are on held-out views.

| # | Experiment | Result |
|---|---|---|
| E1 | Targets recomputed with `cdist`, 120 ticks x 12 views, 36 re-deals | match to 1e-3 m; the field rows looked up through the deal table equal the game's; `field_index` is the same slot in target and model. Target mean 2,469 m, std 1,532; 10.8% < 500 m; 3.8% inside |
| E2 | Measurement on hand-made rows | perfect head 1.5-14 m; constant head = baseline in every group; baseline = hand computation |
| E3 | Capacity: the real `Encoder` and `PairHead` field path, ship tokens taken straight from the encoder, synthetic positions, random offset, 800 steps | product 161 m (near 146), sum 111 m (near 66), against a baseline of 1,409. The layers can learn it |
| E4 | Checkpoint head on real data | 1,159 m against 1,261; near 1,930 against 2,379. This reproduces the run |
| E4 | Linear probes (ridge) of the trunk token | \|pos\| R² 0.97; code(pos + offset) R² ≈ 0 on every period; world x, y R² ≈ 0. The encoder's ship token: code R² 0.73 |
| E4 | Same probes with the offset forced to 0 | trunk unchanged (code 0.04, x, y ≈ 0, \|pos\| 0.97) |
| E6 | A fresh field head on the **frozen** trunk and memory, 2,000 steps: product combine | 909 m; \|d\| < 500: 1,428 against 2,146; inside 1,615 against 2,752 |
| E6 | Same, **rotary combine**: u rotated by the ship's rotary angles, v by the field's, pair = conj(R_s u)·(R_f v) as real and imaginary parts, then the same RMSNorm, GELU and last layer | **267 m; \|d\| < 500: 191; inside 303; far 276** |
| E5 | Whole model on the field loss alone (CPU, 12 of 48 views x 24 ticks per step, Adam 3e-4; stopped at step 900, overfitting its 24 training maps: training loss still falling, held-out flat) | from the checkpoint with the offset: 1,228 → 794 m (near 1,222); from the checkpoint with **zero offset**: → 460 m by step 500 (near 618-700); **head only** with the trunk frozen, from the checkpoint: 1,222 m, no progress; **fresh init** with the offset: → 552 m (near 1,012) |

E5 says the same thing from the other side. At full weight the field loss can teach the
whole model, but it has to rebuild the shared frame inside the trunk. That is slow with the
offset, faster without it, and impossible for the head alone on the frozen trunk.

E6 is the decisive one. The trunk and the memory are the same in both rows; only the combine
differs. Read in the trunk's relative frame, the frozen BC representation already gives the
field edge to about 190 m near the edge. Read the product way, it doesn't.

The sign checks out end to end (the author's question). The target is |ship − centre| − r,
negative inside (lean/game/core.py:3025). The support's centres run from −2,095 m to +8,442 m,
in a signed symlog with knee 200. `symexp` decodes with the sign. The prior's P(inside) is
5.5%, against 4.8% measured, and `field_last.bias` equals the prior. The checkpoint head
predicts a mean of +1,554 m for rows inside a field (target −450), +2,035 m for |d| < 500
(target +118) and +2,477 m for far rows (target +2,655). It has learned no sign.

## Bug fixed: the near split (the author's request)

lean/learn/diagnostics.py: `near` was `distance < FIELD_NEAR`, which counted every row inside a
field however deep. Now `field_groups` builds the groups. Near is `|distance| < FIELD_NEAR` on
either side, far is the rest, and there is a new `inside` group (`distance < 0`). The metric
names are kept, `heads/field/{error,baseline}/inside/field_edge_m` is added (also in
`head_error_names` and the W&B field panel), and the regression test is
`test_field_groups_split_on_the_edge_either_side` (lean/learn/tests/test_diagnostics.py). For
the next run, the near and far numbers will read differently from arm 2's and arm 3's. Don't
compare them across the change. Nothing in training changes.

`test_wandb_views.py` fails on this machine before and after the change, because
`wandb_workspaces` is not installed. The failure has nothing to do with this change.

## Recommendation (design change, not made)

Give the field pair the trunk's own frame: a **rotary field combine** in `PairHead`. Rotate the
ship side by the ship's rotary angles and the field side by the field's (both are already
computed in `_forward`, policy.py:776-778), and take the conjugate product per rotated pair,
as E6 does (`fields-26/e6_rotary.py`). This is the relation attention already uses, so it
shapes the representation the policy reads. The cost is a rotation of two (K_f, hidden)
tensors. Alternatives, weaker:

- Feed the field side `code(field_pos − ship_pos)`. This gives the head the answer without the
  trunk, which defeats the shaping.
- Drop the offset for fields. E4 shows the trunk has no world x, y either, so this does not fix
  the frame on its own (though in E5 a model trained with zero offset learned faster).
- Raise `field_coefficient` (0.05; trunk gradient share 0.002-0.003 at arm 3's updates 48-64).
  This forces the trunk to keep the offset-frame code for one head.

The ship-pair head has the same structure (both sides are trunk tokens, product combine). It
works today (range near 91 m). Whether a rotary combine helps it too is untested.

## Other things about fields

- **The near baseline is weak.** Every group's baseline is the global constant (lean/learn/
  diagnostics.py `split_errors`). A near group sits far from the global mean, so "near error <
  near baseline" is easy to pass. Today's head passes it while learning almost nothing.
- **The band feature is a constant.** `field_band_width` is 160 m for every field, so
  `FIELD_BAND / FIELD_BAND_SCALE` = 4.0 on every row (core.py:3308). That is a dead input, and
  large next to the other two features (≤ 2 and ±1).
- **Overlaps.** 95% of maps have at least one overlapping pair of fields, 15% of field pairs
  overlap, and the fields cover 34% of the arena (draw_fields, 10,000 maps). Each field's
  signed distance is still well defined, but "inside field i" says little about the medium
  where fields overlap.
- **Paired fields.** Fields come in point-symmetric pairs with identical radius and level
  (core.py:2556). This is by design, and harmless to the head.
- **The radius clamp.** At least 1% of radii sit at the clamp maximum (1,200 m x the map
  scale 1.615 = 1,938 m); the 99th percentile equals it. The deepest inside target, −1,938 m,
  is still within the support's buffer (−2,095 m).
- **Fog.** Fields are always observed, always attendable and episode-constant. There is no
  stale-field path; the deal table matched the game on every tick in E1.

## What the fix changes for the next run

- **The fix made:** diagnostics only. Near is now |d| < 500, and there is a new inside group.
- **The proposal:** with the rotary combine, the field-edge error should fall from about
  1,100 m to a few hundred metres within the first updates. E6 reached 267 m from a frozen BC
  trunk with no trunk updates. The field loss would then send real gradient into the trunk's
  relative frame, instead of the near-zero, incoherent share it has now.
