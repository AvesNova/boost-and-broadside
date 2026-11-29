# Item 28 progress (one discount and one lambda for every level)

Branch returns-28 (worktree v2-returns28), CPU only.

- 21:15 started, phase 1 (measurement and design; lean/ untouched until item 27 merges).
- 21:19 collect.py written (per-tick learner rewards of ScriptedConfig() mirrors, training
  game). CPU speed: 4v4 256 envs 0.27 s/tick (8 threads). Timing 1v1 / 16v16 / 4v4 512.
- 21:25 timings (8 threads, CPU shared with item 27's tests): 1v1 1,024 envs 0.29 s/tick,
  16v16 64 envs 0.32, 4v4 512 envs 0.82 (contended). analyse.py written and smoke-tested on
  a 1v1 32 x 1,500 collection (14 episodes): the old discounts with V = 0 give shares
  0.015 / 0.11 / 0.87, close to arm 3's logged 0.01 / 0.13 / 0.86.
- 21:26 collections started (collect.sh): 4v4 256 x 7,000, then 1v1 512 x 6,000, then 16v16
  48 x 6,000; log data/returns-28/collect.log. ETA 22:40 (worst 23:10).
- 21:57 4v4 written (1,235 episodes). First look: the shaping price of a kill 2.67 and of
  100 damage points 2.74 at 4v4 (current 2.83 / 2.74); one-discount shares 0.06 / 0.20-0.24 /
  0.70-0.74.
- 22:12 1v1 written; ~22:13 merged core (item 27, 0cbc6783; the coordinator's go) once the
  16v16 run had imported lean. Phase 2 started: LearnConfig.discount / gae_lambda (floats),
  generalised_advantages takes floats, tests; value_coefficient 0.1. Quick tier on
  test_learn + test_store 28 passed.
- 22:35 16v16 written (186 episodes). Full analysis: supports damage +-5.1 knee 0.067,
  kill_death +-10 knee 0.82 (new knee rule: event x 0.9997^3,934), outcome +-10; weights
  (2.74, 2.67, 10) by the price rule. Committed; NOTES and config comments updated.
- 22:45 quick tier test_learn, test_store, test_rewards, test_train, test_recipe, test_model:
  108 passed, 2 skipped; ruff clean. test_compiled.py and the operation count running (CPU).
- 22:56 test_compiled.py 5 passed (14 min, CPU); traced operations unchanged against
  heads-27 (advance 3,489 vs 3,490). Phase 2 done; design doc complete.
