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
