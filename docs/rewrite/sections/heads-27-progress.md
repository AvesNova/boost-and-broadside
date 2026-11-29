# Queue item 27 progress (branch heads-27)

- 20:29 started; read fields-26, heads-25, the model, learner and game files.
- 20:35 core traced operations counted (count_operations.py, aot_autograd counting backend, CPU): act 577, scripted_actions 7,036, advance 3,391, minibatch_loss 1,656 (AOT fw 1,980 / bw 1,721), slot_actions 720, merge_league 27. Seen/feature collection running (128 envs x 6,000 ticks). Model geometry + policy edited.
- 20:43 model/learn/game code edited: pair/field/edge heads out, probe module lean/learn/probe.py, seen head, new ship scalars (scales provisional until the collection ends).
- 20:49 author addition: field row is radius + ln n (band width dropped, FIELD_FEATURES 3 -> 2); ship ln n input in the same units (raw ln n). Coordinator bug fix: teacher gate needs teacher_gate_games=100 ended scripted games (League.ended, undecayed); regression test; committed.
- 20:52 collection done (4.56M ship steps, 821 s): seen rate 0.588; ln n +-0.693 (45% of rows in a field's medium); |grad ln n| 99th 0.0081 /m, max 0.0128 (overlaps), 86% exactly 0; zone inside -348 to 4,164 m (0.14% beyond the edge). Scales: ln n raw, gradient /0.004 per m (linear), zone symlog(d/300 m).
- 20:58 learner tests ported (test_probe.py new: observed rows, seen label, probe isolation, plateau fit + warm start, NaN rows). Bug found by the new test: nn.Linear's default init in PairProbe drew from torch's default generator (the training's compiled draws use it); fixed with fork_rng. Probe study on arm 3's BC weights running.
- 21:01 traced operations on the branch (CPU, counting backend): minibatch_loss 1,656 -> 1,159 (AOT fw 1,980 -> 1,453, bw 1,721 -> 1,546), advance 3,391 -> 3,490 (+2.9%, the sight test for the seen label), act 577 -> 585 (+8, the new scalars), the others unchanged; one graph each, no break.
- 21:09 probe study done (16 configs x cold/warm, CPU): settings kept at 32,768 pairs. Author changes: RL teacher term removed entirely (gate fix reverted, League.ended gone); gradient_clip 2.0. Learner tests running.
- 21:17 quick tier on every touched test file: 220 passed, 2 skipped, 2 failed (test_wandb_views offline build: no wandb_workspaces, known). test_compiled.py next.
- 21:43 test_compiled.py (CPU): 5 passed in 25 min. Design doc finished. Done.
