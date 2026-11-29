# Queue item 27: the heads and inputs, round 2 (2026-11-29)

The author's decisions of 2026-11-29, with two additions the same evening (the field row; the
RL teacher term removed, the clip at 2.0). Branch `heads-27` from core c27746ff. Progress and
times: `heads-27-progress.md`. Scripts and data: `heads-27/` (CPU only, in bnb.slice).

## 1. What changed

| Change | Where | Why |
|---|---|---|
| Ship-field pair head removed (field column, PairHead's field path, `field_coefficient`, the field pair draw, its prior, diagnostics, panels) | lean/model/geometry.py, policy.py, priors.json; lean/learn/* | The field side was the raw map memory in the offset frame and the trunk keeps no offset-frame position (fields-26.md). Fields stay in the observation and in attention. |
| Ship-pair head is no longer a loss: `pair_coefficient`, `pair_samples`, the pair draw and pair counts, its priors and every-update metrics, the gradient-decomposition parts are gone | lean/learn/training.py, gradients.py, store.py, config.py; lean/learn/geometry.py deleted | The author: measure what the trunk holds, without shaping it. |
| Detached pair probe on the diagnostics pass | lean/learn/probe.py (new), diagnostics.py `diagnose`, train.py (one `Probe` per stage) | Section 2. |
| Seen head: P(in a living enemy's sight), own living rows, Bernoulli, bias at log 0.588, `seen_coefficient` 0.05 | lean/model/policy.py (`SEEN_RATE`, `seen_targets`, the 5th auxiliary head), lean/learn/rollout.py `advance` (the label), training.py (the loss), diagnostics.py (`seen_measures`) | Section 3. |
| Ship inputs: ln n, d ln n / dx, d ln n / dy at the ship, world frame; SHIP_SCALARS 18 -> 21 | lean/game/core.py `observe`; lean/contract.py | Section 4. |
| Zone distance: symlog(d / 300 m), no clip | lean/game/core.py `observe` (`ZONE_DISTANCE_SCALE`; `BOUNDARY_CLIP` gone) | Section 4. |
| Map-edge head removed (edge column, coefficient, prior, diagnostics, panels, tests; the `edge` column of the geometry record) | lean/model/policy.py; lean/game/core.py `GEOMETRY_COLUMNS` | Its target is now an input. |
| Field row: radius / 1,000 m and ln n; FIELD_FEATURES 3 -> 2 (`FIELD_BAND_SCALE`, `FIELD_LEVEL_SCALE` gone) | lean/game/core.py `observe`; lean/contract.py | Author addition ~21:00: the band width was 4.0 on every row; the level in ln n shares units with the ship's medium input. |
| RL teacher term removed (`TeacherTerm`, `teacher_coefficient`, `_decay`, `_gate`, `_cutoff`, `teacher_weight` in logs and panels, its tests) | lean/learn/training.py, config.py, gradients.py, train.py, wandb_views.py | Author ~21:00: v2 had none and did not collapse; arm 3's RL ran without it and leads arm 1b. A gate-evidence fix built just before (a minimum game count) was reverted with it. The BC stage keeps its loss and the teacher record; RL feeds the same graph a zero record. |
| `gradient_clip` 3.0 -> 2.0 | lean/learn/config.py | Author: 3.0 never bound; arm 3's BC peaked at 2.6. |

The model has 2,215,305 parameters (2,378,687 before). **Old checkpoints do not load** (the
ship and field encoders' first Linears changed width, heads removed and added): noted in
lean/model/NOTES.md.

## 2. The pair probe

**Design.** On every diagnostics pass (16 updates), `diagnose` runs its eager forward on the
first 64 views as before; the forward now also returns the ships' trunk tokens
(`Sequence.ships`), which `minibatch_loss(errors=True)` hands back detached. From each
micro-batch `draw_rows` takes up to probe_pairs / micro-batches observed **ordered** pairs (i
on j, i != j, both observed) uniformly without replacement, from the probe's own CPU generator,
with the six targets of `lean.game.pair_geometry` (the same supports, PAIR_COLUMNS, 127 bins
each). Rows are gathered from observed rows only; rows with a non-finite target are dropped
anyway (no weightless row ever enters). Every 4th micro-batch (whole views) is held out.

The probe (`PairProbe`, 131,578 parameters): RMSNorm per token, u = Linear(128, 128) of the
first, v = Linear of the second, GELU(RMSNorm(u x v)), Linear(128, 6 x 127): the product combine.
Adam 1e-3, minibatches of 2,048 rows; every 25 steps the held-out loss; stop after 3 checks
without a 0.002-nat gain or at 2,000 steps; keep the best check's weights, and start the next
pass from them (warm start, still run to the plateau). Metrics: `heads/pair/{error,baseline}
[/near|/far]/<column>_<unit>`, `.../nose/gun_error_mrad` (the names kept), plus
`probe/pair/{fit_steps,fit_seconds,held_out_nats,fit_rows,held_out_rows}`. The baseline is the
held-out rows' own constant predictor, as before.

**Isolation.** Tokens are detached copies; the probe's weights, Adam and generators are its
own; it is built inside `torch.random.fork_rng`, because nn.Linear's default initialisation
draws from torch's default generator before the probe redraws its weights (the new test
`test_the_probe_leaves_the_global_generators_alone` caught this; the compiled rollout draws
from that generator, so it would have shifted training). `test_the_diagnostics_leave_the_
training_unchanged` (BC and RL) checks the weights and every update measure are equal with the
pass on and off.

**Stability (CPU; `heads-27/probe_study.py`).** Arm 3's final BC weights (bc.pt, mapped onto the
new inputs: the 3 new ship columns zero, the band column folded into the bias, the level column
rescaled to ln n; the zone column kept on its new input, an approximation), 44 environments of
4v4 x 512 ticks, the first 64 views. Four seeds (draws and initialisation) per size, a cold fit
then a warm fit on a fresh draw. Mean, seed-to-seed standard deviation (sd / mean):

| probe_pairs | fit | range m (baseline 1,406) | near range m (baseline ~1,880) | gun error mrad (baseline ~1,215) | nose gun error mrad (baseline ~56) | steps | CPU s |
|---|---|---|---|---|---|---|---|
| 8,192 | cold | 474 +- 15 (3%) | 363 +- 21 (6%) | 297 +- 11 (4%) | 200 +- 46 (23%) | 350 | 9.6 |
| 8,192 | warm | 407 +- 5 | 266 +- 29 | 241 +- 3 | 157 +- 12 | 175 | 4.7 |
| 16,384 | cold | 383 +- 15 (4%) | 229 +- 14 (6%) | 220 +- 6 (3%) | 144 +- 4 | 556 | 12.8 |
| 16,384 | warm | 345 +- 8 | 184 +- 13 | 193 +- 3 | 123 +- 10 | 213 | 4.8 |
| **32,768** | cold | 328 +- 13 (4%) | 153 +- 9 (6%) | 177 +- 3 (2%) | 109 +- 7 (7%) | 1,056 | 25.1 |
| **32,768** | warm | 297 +- 10 (3.5%) | 139 +- 8 (6%) | 161 +- 3 (2%) | 102 +- 10 (10%) | 325 | 7.5 |
| 65,536 | cold | 299 +- 6 (2%) | 129 +- 10 (8%) | 152 +- 2 (1%) | 99 +- 4 (4%) | 1,856 | 54.3 |
| 65,536 | warm | 276 +- 8 (3%) | 120 +- 6 (5%) | 142 +- 3 (2%) | 94 +- 6 (6%) | 369 | 11.9 |

Chosen: **32,768** pairs (8,192 held out). Seed-to-seed spread is 2-4% on the whole-set errors
and 6-10% on the near and nose splits (fewer rows). 65,536 halves little of it at twice the
cold cost; 8,192 is too noisy on the near and nose splits. The held-out loss's spread is under
0.3% everywhere. The draw itself costs 0.03-0.05 s.

**What to read into it.** The probe is data-limited: more rows lower every error, and the warm
fit (which has seen the previous pass's rows) beats the cold one by about 10%. So a pass's
number depends a little on the probe's history as well as on the trunk; compare runs at the
same update, and treat the first pass (cold) as about 10% high. At the nose the probe (~100
mrad) is worse than the constant (~56 mrad): it decodes an expectation over 127 bins, and the
nose rows are a narrow slice near zero; this split was easy for the trained head too. The
in-training head of arm 3 reported much lower errors (near range ~91 m, fields-26.md) because it
trained for 60 updates on every update's pairs; the probe's numbers are a different, smaller
measurement and do not continue that series.

**Cost.** CPU (OMP 6, with other jobs on the machine): cold 25 s, warm 7.5 s, about 23 ms a step
of 2,048 rows. On the GPU a step is a handful of small kernels: expect about 1-2 ms, so a warm
pass of ~325 steps plus 13 held-out checks well under a second, and the first (cold) pass of
~1,000 steps about 1.5-2 s: under the ~2.6 s budget (2% of a 130 s update), every 16th update.
Not compiled (eager), so no new graph. To check on the GPU: `probe/pair/fit_seconds` and
`perf/diagnostics_seconds` on updates 0 and 16.

## 3. The seen head

Label: `sighted_by_enemy(next_state, tracked_by_enemy(state))` in `advance`: the game's own
test with the sight egg, the tracking circle (from the sightings before the step, exactly as
the step's `perceive` uses them) and the field cores blocking; with fog off the egg alone. It is
the state **after** the tick's step (as the incoming-hit head's "on this tick's step"): the
label for the observation's own tick would need the previous tick's sightings, which the
rollout does not keep, and the step's sightings are not recoverable from `state` alone
(`ticks_since_seen == 0` also counts the reveals by firing, hits and collisions). It is stored
as one more float16 column of the next-state record (8 columns, was 7): no new rollout field.
`advance` gains one sight test (an N x N egg test and the field blocks): 99 traced operations.

Loss: 2-class cross-entropy on the viewer's own living rows (`own`), nats per own row,
`seen_coefficient` 0.05 (provisional). Measures every update `heads/seen/{predicted, realised,
base_rate_nats}`; panels in "Losses" and "Heads in game units".

Base rate (`heads-27/collect_seen.py`: the default scripted agent against itself, 4v4, the
training game, 128 environments x 6,000 ticks on the CPU, finished games re-dealt): **0.588**
of 4,555,159 living ship steps (2,677,655 in sight). It rises through a game: 0.35 in the first
10 s, 0.67 to 33 s, 0.83 to 67 s, 0.89 after, as the zone closes the teams in. The prior's
log-loss is 0.678 nats; the head should go well below it (the egg geometry of the visible
enemies predicts most of it).

## 4. The new inputs (lean/game/NOTES.md "Feature scales")

From the same collection (a quarter subsample, 1.14M rows):

- **ln n** at the ship: -0.693 to 0.693 (the four levels +-0.35, +-0.69), 55% of rows exactly 0.
  Kept as ln n (bounded, no scale), the field row's level in the same units.
- **d ln n / dx, dy** (world frame): 86% exactly 0; 0.1% / 99.9% +-0.0074 per m, 99th
  percentile of |grad| 0.0081, maximum 0.0128 (overlapping bands). Over 0.004 per m, linear:
  about half a lone strongest field's peak slope (1.875 ln 2 / 160 m), so |x| <= 2 on a lone
  field and 3.2 at the maximum.
- **Zone distance** (signed, inside positive): -348 to 4,164 m, median 1,552, 0.14% beyond
  the edge. symlog(d / 300 m) spans -0.77 to 2.71 (median 1.82); 300 m is the boundary
  damage's ramp, so near the edge one unit is about a ramp and the resolution is kept where it
  decides damage. Before, d / 1,000 m clipped to 1 saturated in most rows until the zone closed
  in.
- The values come from the state the physics already set (`log_index`, `gradient_x`,
  `gradient_y`, from `medium` at the end of the tick's flight), an enemy's as last seen.

## 5. Checks

CPU only (the GPU ran arm 3's RL).

- Quick tier (`-m "not slow"`) on the touched files: lean/model/tests (test_model.py,
  test_priors.py), lean/game/tests (test_geometry.py, test_zone.py, test_observe.py,
  test_fog.py, test_fields.py), lean/learn/tests (test_probe.py new, test_diagnostics.py,
  test_gradients.py, test_store.py, test_learn.py, test_hit_head.py, test_recipe.py,
  test_rewards.py, test_wandb_views.py, test_train.py, test_league.py). Results in section 6.
- ruff check and format: clean.
- Traced operations (Dynamo, compile_check's miniature on the CPU with a counting backend that
  runs no Inductor, `heads-27/count_operations.py`; core c27746ff -> heads-27; one graph each, no
  graph break):

| Graph | core | heads-27 | change |
|---|---|---|---|
| minibatch_loss | 1,656 (AOT forward 1,980, backward 1,721) | 1,159 (1,453, 1,546) | -30% (AOT -27%, -10%) |
| advance | 3,391 | 3,490 | +2.9% (the sight test for the seen label) |
| act | 577 | 585 | +1.4% (the medium scalars, the zone symlog) |
| scripted_actions | 7,036 | 7,036 | 0 |
| slot_actions | 720 | 720 | 0 |
| merge_league | 27 | 27 | 0 |

(AOT counts here are aot_autograd's default partition, not Inductor's: compare them only with
each other.) The probe is eager: no new graph.

## 6. Test results

- Quick tier on the files in section 5 (CPU, OMP 12): 220 passed, 2 skipped, 2 failed: the
  known `test_wandb_views` offline builds (`wandb_workspaces` not installed in this venv);
  `test_every_panel_plots_a_logged_series` passes for both stages.
- lean/learn/tests/test_compiled.py (slow, CPU): 5 passed in 25 min (compiled collect and
  update, the loss equal to eager, fullgraph, static through the league).
- New tests: test_probe.py (6), test_observe's medium inputs, test_diagnostics' seen measures,
  test_fields' field row, the zone scalar in test_zone and test_geometry.

## 7. For the coordinator (GPU)

- Cold compile against the 175 s budget (compile_check.py): minibatch_loss is 30% smaller,
  advance 3% larger; expect a shorter cold compile. Steps/s against core: the loss graph lost
  the pair layers ((T, B, 2K, 6, 127) logits per micro-batch), advance gained one sight test.
- The probe's cost per diagnostics pass: `probe/pair/fit_seconds` (expect about 1.5-2 s on the
  first, cold pass and under 1 s warm) and `perf/diagnostics_seconds` on updates 0 and 16.
- The first update's `seen` near `heads/seen/base_rate_nats` (0.678), then below it.
