# Item 20: the scripted trigger redesign (progress)

Branch `trigger-20` (from `core` 5a88e603). Design (author 2026-11-29 ~00:00): queue item 20.

- 00:05 built: `_expected_value_trigger` (lean/scripted/opponent.py) beside the old gated rule,
  selected per ship by the row `fire_rule` (1 new, 0 old; for this measurement). New rows
  `fire_uncertainty` (k) and `fire_gate_scale` (s, 0.25 log units, shared by the worth gate
  and the team-mate gate). Quick tests on lean/scripted pass (two old tests loosened to the
  soft gates, two new). Variants in variants/*.json; mirror-game statistics behaviour.py.
- 00:10 the CPU is too slow for step 1 (a 256-game 4v4 mirror did not reach 300 ticks in 3 min at 4 threads). Step 1 waits for the GPU: a watcher launches `bnb-20-step1` (step1.sh, under the GPU lock) once bnb-17-rl is inactive (ETA 02:40, worst 03:15). Step 1 ETA: start + ~1.5 h (first GPU run of these scripts; revised once it runs). CPU smoke tests of the eval path and the mirror script meanwhile.
- 02:29 bnb-17-rl inactive at 02:29; `bnb-20-step1` launched and waiting on data/gpu.lock behind `bnb-17-eval` (the dry run's eval). Log: data/trigger-20-step1.log; outputs data/trigger-20/ (mirror/*.json, elo.sqlite, elo_*.txt, styles_*.txt). Handed back before any step-1 number.
- 03:31 step 1 done (`bnb-20-step1`, 02:41-03:31, performance profile, load 2.8 at start,
  GPU otherwise idle). Mirrors: data/trigger-20/mirror/*.json; round robin: elo.sqlite (8
  agents, 8,190-8,198 games per agent per size), elo_*.txt, styles_*.txt. Elo rises with the
  window at both sizes: old trigger t6 / t3 / t10 top at 4v4 (1104 / 1096 / 1088), t10 / t6
  / t3 at 1v1 (1045 / 1043 / 1039); the new trigger at fire_tolerance 1 is narrower (k 4
  1050 / 1006, k 0 953 / 998). The gun fires every tick (fire_interval 1) and a miss costs
  only the firing tick's thrust cut, so wider windows trade hits per shot for more hits.
- 03:33 step 2 (`bnb-20-step2`, ETA 04:05, worst 04:20): the best k (4) at fire_tolerance 2,
  and, since Elo rose with the window, 4 and 8; mirrors, then each against every agent.
- 04:01 step 2 done (coordinator's combined Elo, 4v4 / 1v1, new k1 = 1000): old t6 1105.3 /
  1039.7, old t3 1098.7 / 1039.3, old t10 1086.4 / 1042.2, new k4-t4 1084.0 / 1019.8, new
  k4-t2 1072.4 / 1013.6, new k4-t8 1057.0 / 1015.7, new k4 1054.6 / 1005.1, old t1 1054.5 /
  1011.0, new k2 1026.9 / 1002.2, new k1 1000 / 1000, new k0 950.9 / 995.0.
- 04:05 decision (coordinator): teacher = the gated rule at fire_tolerance 10; both rules kept
  (`fire_rule` a real setting). Defaults fire_rule 0, fire_tolerance 10, fire_uncertainty 4.
  lean/scripted quick tier 33 passed, 1 skipped; ruff clean. Act-step timing and the CUDA
  kernel test running in `bnb-20-speed` (log data/trigger-20-speed.log).
- 04:08 the trigger computes only the selected rule when fire_rule is one number for every ship (the yardstick path); per-ship rows (the evaluation's table, the training league's rows) compute both. First timing (both rules always): act 7.04 ms core, 7.64 ms branch, 7.06 core again; CUDA kernel test passed. Second timing (single-rule path) in bnb-20-speed2 (data/trigger-20-speed2.log).
- 04:07 second timing (single-rule path, bnb-20-speed2, performance, load 1.2): act core 7.47 ms, branch 7.51 ms, core again 7.81 ms (within run-to-run noise); first call 35 s branch (compile; core's 6 s is a warm cache); CUDA kernel test passed again.
