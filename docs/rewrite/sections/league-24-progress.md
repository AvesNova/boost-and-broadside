# Item 24 progress (league option 3: resident members), branch `league-24`

Started 2026-11-29 13:21. CPU only (bnb-22-rl-resume holds the GPU until ~15:00).

- 13:21 read pool.py, rollout's league path, the tests, compile_check. Core's traced
  operations on the CPU (compile_check's miniature, a counting backend that runs each Dynamo
  graph eagerly, so Dynamo's counts only), core 35b5b36d: act 577, scripted_actions 7,036,
  advance 3,360, minibatch_loss 1,779, slot_actions 720, merge_league 27; no graph break.
- 13:40 design chosen (in the pool docstring): one network slot per network member at least,
  S = 2 + snapshot_members + league_spare_slots slots of C = ceil(capacity_factor L / S) rows
  (total capacity cf L as before); level 2 draws the member by its PFSP share among members
  with a free row, then routes each member's games over its slots by rank (recomputed every
  tick, so games move freely between slots of one member); level 1 (between updates and at
  every segment's start) sets each member's slots to ceil(q L / C) from the spares, closing
  extras (no new games beyond the new capacity; freed when empty); scripted members need no
  network slot. Building. ETA 15:30 (worst 16:30).
