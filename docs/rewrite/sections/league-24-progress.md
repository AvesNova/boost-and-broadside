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
- 13:44 built and committed (b7e90a56): pool.py rewritten around resident members, config
  (`league_slots` removed), rollout/compiled/train/wandb comments and log keys, tests
  rewritten for the new levels, NOTES. test_league.py 29 passed on the CPU.
- 13:46 found: /tmp (tmpfs, per-user quota) full: a test run's pytest directory hit the
  quota (/tmp/torchinductor_vizia holds 15 GB, not mine; left alone). My runs now put TMPDIR,
  --basetemp and the inductor cache under ../league24-tmp (deleted at the end).
- 13:50 tried: the simulation (docs/rewrite/sections/league-24/simulate.py; core's pool in the
  same harness for the comparison). Worked: core's total variation between dealt and target
  is 0.6 to 0.7 at 8,192 x 1 x 128 (all spares draining, as in arm2), option 3's 0.06 over
  10-update windows with 4 spares. Didn't: a margin of 3 sqrt(q L) rows in the spare rule
  (no better at 4 spares, slightly better at 8; dropped, the plain rule kept). The residual
  0.04 to 0.06 is the capacity cap (members held at ceil(q L / C) slots as far as the spares
  go): 8 spares 0.04, capacity factor 1.5 0.03 (each costs calls or rows; defaults kept at
  4 and 1.25, for the author).
- 14:00 quick tier on the touched learner tests: test_train, test_recipe, test_learn,
  test_diagnostics, test_wandb_views (60 passed; the SIGTERM test failed once under load at
  its "second signal" step and passed alone; test_wandb_views' two offline-build tests need
  `wandb_workspaces`, not installed in this venv). Traced operations on the CPU (same method
  as core's): advance 3,360 -> 3,394 (+1.0%), the others unchanged, no graph break. Running:
  test_compiled.py on the CPU.
- 14:14 test_compiled.py (CPU, 21 min): 4 passed; the static-through-the-run test compiled
  once with no recompile but failed its scenario check (no member held two slots: with
  C = L every share fits one slot). Fixed the scenario (capacity factor 2, C = 2 of L = 8;
  the EMA's share raised then dropped, so it takes extra slots and then closes them);
  checked eagerly, rerunning compiled.
- 14:18 done. The static test passes compiled (CPU); test_train + test_league 36 passed on
  the final tree; ruff clean. Next (GPU, the coordinator): compile_check's cold time against
  the 175 s budget; steps/s against core (RL, league networks playing: up to 18 network calls
  a tick of C rows instead of up to 16 of 1.25 L / 12).
