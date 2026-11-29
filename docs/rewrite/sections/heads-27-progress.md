# Queue item 27 progress (branch heads-27)

- 20:29 started; read fields-26, heads-25, the model, learner and game files.
- 20:35 core traced operations counted (count_operations.py, aot_autograd counting backend, CPU): act 577, scripted_actions 7,036, advance 3,391, minibatch_loss 1,656 (AOT fw 1,980 / bw 1,721), slot_actions 720, merge_league 27. Seen/feature collection running (128 envs x 6,000 ticks). Model geometry + policy edited.
- 20:43 model/learn/game code edited: pair/field/edge heads out, probe module lean/learn/probe.py, seen head, new ship scalars (scales provisional until the collection ends).
- 20:49 author addition: field row is radius + ln n (band width dropped, FIELD_FEATURES 3 -> 2); ship ln n input in the same units (raw ln n). Coordinator bug fix: teacher gate needs teacher_gate_games=100 ended scripted games (League.ended, undecayed); regression test; committed.
- 20:52 collection done (4.56M ship steps, 821 s): seen rate 0.588; ln n +-0.693 (45% of rows in a field's medium); |grad ln n| 99th 0.0081 /m, max 0.0128 (overlaps), 86% exactly 0; zone inside -348 to 4,164 m (0.14% beyond the edge). Scales: ln n raw, gradient /0.004 per m (linear), zone symlog(d/300 m).
