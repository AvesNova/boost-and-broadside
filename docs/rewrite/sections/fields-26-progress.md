# Queue item 26: field-edge head progress

- 17:43 start. Read geometry.py field loss, game observe/draw_fields, policy._forward field path,
  PairHead, diagnostics geometry_errors. Near group = distance < 500 (inside included), baseline =
  one constant over all rows: the reported near numbers fit a head close to a constant.
- 17:47 E1 targets: recomputed from cdist on 41,800 pairs (120 ticks x 12 views, 36 resets): match to 1e-3 m; deal-table field/field_pos == observed. Target mean 2,469 m, std 1,532, 10.8% < 500 m, 3.8% inside. No wiring bug in target/index.
- 17:49 E3 capacity, synthetic (real Encoder + PairHead field path, ship tokens straight from the encoder, random offset, 256x8x10 per step, Adam 1e-3): product 161 m (near 146) vs baseline 1,409 at 800 steps; sum 111 m (near 66). Head + encoder capable; product a bit slower than sum.
- 17:53 E4 probe, arm 3 BC checkpoint bc_000060817408 (update 58), 24 envs x 300 ticks 4v4 on
  the CPU, every observed ship-field pair (774,500): checkpoint head 1,159 m vs baseline 1,261
  (near 1,930/2,379): reproduces the run's numbers. Linear probes (held-out views): the trunk
  token holds |pos| (R2 0.97) but NOT code(pos + offset) (R2 ~0 on every period) nor x, y; the
  encoder's ship token holds code(pos + offset) (R2 0.73). The field memory has only
  code(field_pos + offset). -> hypothesis: frame mismatch. The ship side of the head is in
  the arena frame (rotary to the game token, boundary features), the field side only in the
  offset frame (a random +-10 km translation per episode); nothing in the head ties them.
  Fresh field head on the frozen trunk + memory (1,500 steps): product 883 m, sum 1,169.
- 17:54 E4 again with the position offset forced to 0 in the collection: trunk probes the same
  (code R2 ~0.04, x, y R2 ~0, |pos| 0.97); fresh head on the frozen trunk 840 m (product);
  on the frozen encoder ship tokens 532 m (925 with the offset). The trunk keeps |pos| but no
  world-frame position or orientation, offset or not.
- 17:55 E5 started: the whole model trained on the field loss alone from the checkpoint (CPU,
  12 views x 24 ticks, Adam 3e-4, 1,500 steps, ~0.55 s/step): offset vs zero offset vs head-only
  vs fresh init. ETA 18:12 (worst 18:25).
- 17:57 E2 measurement check (hand-made rows, perfect head = log of its own HL-Gauss target,
  constant head at the mean): decoded error 1.5-14 m for the perfect head, the constant head
  equals the baseline in every group, the baseline matches a hand computation. Not a
  measurement bug. The near group's baseline is the global constant's deviation, so near
  error < near baseline is a weak test.
- 17:59 Author (via coordinator): check the sign; near should be |d| < 500. Sign checked end to
  end: target |ship - centre| - r (negative inside), bins -2,095..8,442 m (symlog, signed),
  symexp decode signed, prior's P(inside) 5.5% vs measured 4.8% (prior bias == field_last
  bias). Consistent. Fixed the split: near = |d| < FIELD_NEAR, plus an `inside` group
  (`field_groups`, test_field_groups_split_on_the_edge_either_side). test_wandb_views fails
  before and after on this machine (wandb_workspaces not installed): not this change.
  On real.pt the checkpoint head predicts a mean of 1,554 m for inside rows (target -450),
  2,035 for |d| < 500 (target 118), 2,477 for far (2,655); corr(pred, target) 0.41.
- 18:06 E6 decisive: fresh field heads on the frozen checkpoint trunk + map memory (held-out
  views, 2,000 steps, same data): the product combine 909 m (|d|<500 1,428 / baseline 2,146);
  a rotary combine (ship side rotated by the ship's rotary angles, field side by the field's,
  pair = conj(R_s u) * (R_f v), real and imaginary parts, then RMSNorm, GELU, last) 267 m
  (|d|<500 191, inside 303, far 276). The trunk knows the field geometry in its own relative
  (rotary) frame; the head's field path reads it in a frame the trunk does not keep. Cause found.
- 18:12 Findings written (fields-26.md); scripts and logs in fields-26/. Waiting on E5 (ETA 18:40, worst 18:50).
- 18:14 E5 stopped at step 900 (held-out error flat from ~step 500 while the training loss
  still fell: 24 training maps, it overfits; another 600 steps would add nothing). Offset
  1,228 -> 794 m; zero offset -> 460 m (step 500 429); head only 1,222 (no progress); fresh init
  with the offset 552. Added to the findings. Done; next: the author decides on the rotary
  field combine.
