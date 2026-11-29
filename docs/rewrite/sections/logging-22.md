# Logging review (queue item 22, 2026-11-29)

The author's request (2026-11-29 ~10:20): an independent list of what a PPO + BC + league
multi-agent trainer should log, in three tiers, cross-checked against v2, then a final list
with costs, built in lean. Rule: logging must not cost measurable step time (target under 1%
of steps/s); per-tick numbers stay on the GPU and are reduced once per update; no extra host
syncs in the hot path; anything costly runs on a cadence, off the compiled path (as
lean.learn.gradients does).

Cost classes: **free** = values already computed, or one host read per update; **small** = an
extra reduction on the GPU (inside a compiled graph: more traced operations, a little more
compile time, no measurable step time); **costly** = an extra forward or backward (cadence
only, eager).

What lean logs today (core 757ceb27): `update` returns the loss terms (loss, surrogate, value,
entropy, next_state, hit, pair, field, edge, bc, bc_kl), approximate_kl (and per epoch),
clip_fraction, gradient_norm (before the clip), skipped_steps, hit_labelled, the value
supports' range monitor, advantage shares and std, entropy_fraction, teacher_weight,
learning_rate, adam_steps, the gradient decomposition on a cadence; lean.train adds the
league's slot counts, win rates by position, scripted_win_rate / dealt, overflow, loads,
steps_per_second and peak memory. Everything goes to W&B; the stdout line shows a subset
(SHOWN). The geometry heads' losses (pair, field, edge) are in W&B for runs logged live but
not on the stdout line, so the runs backfilled from train.log (the dry-run BC and RL) have
none; their per-column parts exist only inside the gradient diagnostic.

What was hard to judge from the dry-run logs (dry-run-2026-11-28.md): the gunnery gap (hits
per shot 0.14 vs the teacher's 0.25) and the RL spray (175 shots per ship-minute) were seen
only by running lean.eval afterwards; nothing in training said whether the critic explained
the returns; the fire factor and the flight factor were lumped in one entropy and one bc_kl;
no per-member league view (win rates by position, whose meaning shifts as members join);
nothing about generalisation across sizes (training is 4v4 only; eval needed).

## 1. The list (independent of v2)

Tier: **N** need, **W** want, **H** nice to have. Cadence: U every update, C on the
diagnostics cadence (default every 16 updates), E evaluation only.

### Losses per head

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| total and each weighted term (surrogate, value, entropy, next_state, hit, pair, field, edge, bc) | N | the balance, a term blowing up | exists | U | free |
| value loss per level | N | which level the critic fails on | masked mean of the per-level cross-entropy | U | small |
| next-state loss per column (along, across, heading, speed, energy, shield) | W | which quantity the head learns | masked mean per column | U | small |
| pair loss per target (range, range rate, LOS rate, energy difference, train angle, gun error) | W | the pair head is a bundle of six | the per-column totals geometry_losses already forms | U | small |
| non-finite terms | H | which term made a skipped step | isfinite per term | U | small |

### Critic

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| explained variance per level, out of sample | N | is the critic useful at all; the first sign of a broken return | 1 - Var(G - V) / Var(G) over own rows, V the values stored at collection (before any step), G the GAE targets; moments in float64 summed in the target pass | U | free (target pass, eager) |
| value bias per level | N | a systematic offset (dead-ship values, bootstrap) | mean V - mean G | U | free |
| calibration per level | W | where in the range the critic is wrong (bimodal outcome) | 8 bins of V in the support's bin space; per bin count, mean V, mean G; summary = count-weighted mean abs gap | U | free |
| return mean / std per level | W | the scale the supports must hold | the same moments | U | free |
| advantage mean abs, raw std | W | the policy signal's size | exists in part (advantage_std); add the mean abs | U | free |
| support clipping | N | targets beyond the support | exists (range_* monitor) | U | free |
| explained variance in sample (after the epochs) | H | how far the fit runs ahead of the out-of-sample one | moments in the loss | U | small |
| value KL (loss minus the target's entropy) | H | a loss floor at 0 | the target distribution's entropy | U | small |

### Policy

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| entropy per factor (flight 21, fire 2) | N | the fire factor's collapse hides inside the joint entropy | marginals of the 42-way softmax (logsumexp over the other factor) | U | small |
| approximate KL (per epoch), clip fraction | N | the trust region | exists | U | free |
| fire probability (policy) and fire rate (sampled) | N | spray vs restraint (the RL dry run's 175 shots per ship-minute) | mean P(fire) and mean sampled fire over own rows | U | small |
| flight usage: stick (7) and power (3) marginals | W | a factor collapsing to one option | mean marginal probabilities | U | small |
| log-ratio stats: mean abs log ratio, far-ratio share (abs(r - 1) > 2 clip) | W | the clip fraction misses the tail | masked means | U | small |
| ratio at the first minibatch (behaviour vs learner mismatch) | H | a stale or wrong log-probability shows as KL > 0 before any step | approximate KL of the first minibatch | U | small |
| entropy quantiles, near-certain share | H | a few collapsed states inside a fine mean | histogram of the entropy | U | small |

### BC / teacher

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| bc_kl (joint) | N | the BC objective's distance | exists | U | free |
| bc_kl by factor (flight, fire) | N | the gunnery gap was a fire-factor question | KL of the teacher's marginals to the policy's | U | small |
| fire agreement, flight top-1 match | N | the imitation in plain terms | argmax of each factor, teacher vs policy, own rows | U | small |
| teacher and student fire probability | W | the student under- or over-fires | means over own rows | U | small |
| BC score vs the teacher | N | the stage's goal (0.4) | exists: scripted_win_rate of the training games | U | free |

### Auxiliary heads in game units

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| next-state error per column (metres, mrad, m/s, store, shield points) against the zero-change baseline | W | nats per column do not say whether a head is useful | decoded expectation vs target, mean abs, on next_valid rows; baseline mean abs target | C | costly (eager forward on the first minibatch) |
| pair errors (m, m/s, mrad/s, store, mrad) | W | the same for the pair head | decoded expectation vs the game's target; angles wrapped (circular mean) | C | costly (same pass) |
| field and map-edge errors (m) | W | the same | decoded vs target | C | costly (same pass) |
| hit head: predicted vs realised enemy-hit share | N | the prior / label bias shows as a gap | mean softmax[1] vs mean label==1 over labelled observed rows | U | small |
| hit head calibration and AUC | H | ranking quality | binned | C | costly |

### Optimisation

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| gradient norm before the clip | N | exists | clip_grad_norm_'s return | U | free |
| clip binding share | N | a clip that binds on every step changes the effective learning rate | (norm > clip) per step | U | small |
| largest gradient norm in the update | W | a spike the mean hides | max over steps | U | small |
| skipped (non-finite) steps | N | exists | found_inf | U | free |
| learning rate | N | exists | | U | free |
| update ratio and parameter norm per module group | W | an update too large or too small for the weights; a group that does not move | one copy of the weights per update (9 MB), foreach norms after | U | free (a few kernels per update) |
| Adam second-moment RMS per group | H | the effective step size | foreach over the state | U | small |

### Gradient decomposition (exists)

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| shares, norms, cosines, coherent fraction, actor share | W | which term moves the trunk (loss balance) | lean.learn.gradients | C (now off by default; the dry runs used 16) | costly (~30 s a measured update) |

### Representation health

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| effective rank per block | W | representation collapse | exp(entropy of the normalised singular values) of up to 4,096 sampled block-output tokens | C | costly (forward hooks on the diagnostics pass; one SVD per block) |
| dormant share per block | W | dying units (ReDo) | share of MLP hidden units with mean abs activation <= 0.1 x the units' mean | C | same pass |
| activation RMS per block | H | a residual stream growing | rms of the block output | C | same pass |

### League

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| win rate per member, by name (yardstick, ema, uniform, snapshotK, personas) | N | the curriculum; by position the series change meaning as members join | the tallies | U | free (host) |
| PFSP target share per member | N | where the games should go | League.probabilities | U | free |
| games tally and realised share per member, slots held per member | W | whether the two levels deliver the target | dealt (cumulative, per-update difference), held() | U | free |
| draining, slot occupancy by kind, overflow | N | exists | | U | free |
| sampling entropy (normalised) | H | a collapse onto one member | entropy of the target shares | U | free |
| snapshot age per snapshot member | H | snapshotK's identity changes with retention | snapshot_step | U | free |

### Game / behaviour (training games)

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| shots, bullet hits, collision hits per ship-minute, hits per shot | N | gunnery and spray (the dry run's main finding came from eval) | per-tick sums in the advance graph, kept on the device, read once per update | U | small |
| tail-chase share of hits | N | the duel degeneracy indicator (item 12) | lean.game.train_angle of the target to the shooter, beyond 120 degrees | U | small |
| deaths per ship-minute by cause (bullet, collision, zone) | N | collision and zone deaths are behaviours to watch | the larger damage part on the death tick | U | small |
| damage dealt / friendly damage | W | team-kills | bullet damage by team | U | small |
| game length, draw share, games ended (self-play and league) | W | games getting shorter or longer | at done: the tick count | U | small |
| the same for the league opponents' ships | W | the student next to its teacher (the dry run compared shots 175 vs 56 in eval) | the second row of the sums | U | small |
| kills per ship-minute | W | equal to the opponents' deaths in league games | from the opponents' row | U | free |
| turning share, climb / dive, speed, energy | H | flight style (lean.eval.style) | the eval's per_ship (nearest enemy, O(N^2)) | U | small (more traced ops) |
| per team size, per mode | H | training is 4v4 only now | | U | small |
| generalisation to 1v1 / 16v16 | W | the RL dry run lost at 16v16 | lean.eval | E | costly (separate) |

### Throughput

| item | tier | why | how | cadence | cost |
|---|---|---|---|---|---|
| steps/s | N | exists | | U | free |
| collect vs learn time | N | where the time goes | CUDA events (collect) read after the update's own sync, wall time for the rest | U | free |
| update wall seconds (the first update holds the compile) | W | the compile's cost | perf_counter | U | free |
| peak memory per update | W | exists as the run's peak; add the update's | max_memory_allocated + reset | U | free |
| GPU temperature, SM clock, power | W | the laptop throttles | torch.cuda.temperature / clock_rate / power_draw need pynvml, not installed; nvidia-smi once per update (~30 ms, a subprocess on the host between updates) | U | free |
| diagnostics seconds | W | the cadence pass's own cost | perf_counter | C | free |

## 2. Against v2

v2 (src/bnb/runtime/metrics.py: one float64 read per update; sinks.py: JSONL + W&B, x-axis
`counters/environment_steps`; dashboards.py: two W&B workspaces, "headline" and "curated",
through wandb_workspaces, saved after the first record of an online run).

| group | v2 names | in lean | missing in lean (and taken now?) |
|---|---|---|---|
| losses | `<head>/loss` (unweighted nats); no total / policy loss (dropped as uninformative) | the weighted-term means under plain names | per level / per column parts: taken (`critic/value_loss/<level>`, `heads/next_state/<column>`, `heads/pair/<column>`) |
| critic | `critic/explained_variance/<level>` (rollout values, before any step: "honest"), `critic/explained_variance_fit` (last epoch), `critic/value_bias`, `critic/return_mean`, `critic/support_clip`, `critic/value_kl`, `returns/p5/p50/p95`, `outcome/brier_skill`, `outcome/reliability` (table) | range monitor only | EV, bias, return mean / std, calibration: taken; fit EV, value KL, quantiles: deferred |
| policy | `policy/kl` (last epoch), `policy/kl_first`, `policy/clip_fraction` (+ by entropy bucket), `policy/divergence/*`, `policy/ratio_drift/*` (extra forward), `policy/entropy/{joint,power,stick,shoot}`, `policy/far_ratio_share`, `policy/near_certain_share`, `policy/factor_coupling`, `policy/entropy_quantile/*`, `policy/usage/{power,stick,shoot}/*`, `policy/switch_rate/*` | joint entropy, approximate_kl per epoch, clip_fraction | entropy by factor (lean's factors: flight = stick x power, fire), usage, far-ratio share, log ratio: taken; first-minibatch KL: taken (cheap); quantiles, coupling, switch rate, ratio drift: deferred |
| optimisation | `train/gradient_norm`, `train/clip_fire_rate`, `train/skipped_steps`, `train/parameter_norm/<group>`, `train/update_ratio/<group>`, `train/nonfinite_steps/<term>`, `counters/recompiles` | gradient_norm, skipped_steps | clip share, max norm, parameter norm and update ratio per group: taken; non-finite per term: deferred; recompiles: lean raises on any (static), nothing to count |
| gradients | `gradient/*` (same measures), `gradient/policy_level_*` | ported (item 11) | per-level policy gradient: deferred |
| representation | `representation/{effective_rank,dormant_share,activation_rms}/trunk_block_<i>` (hooks, 4,096 tokens, SVD on the host) | none | taken (cadence) |
| heads | `next_state/error/<quantity>/{head,persistence}` (metres, m/s, rad), `next_state/gain`, `shot/*_rate/{realised,predicted}`, `geometry/cross_entropy/<target>`, belief, density, enemy action | losses only | next-state, pair, field, edge errors in game units against a baseline, hit realised vs predicted: taken; belief / density / enemy action: lean has no such heads |
| BC | `bc/kl`, `bc/entropy/{target,student}`, `bc/agreement/<factor>`, `bc/kl_by_pool`, `bc/score/<kind>`, the stop rule's series | bc, bc_kl, scripted_win_rate | kl by factor, agreement, teacher / student fire: taken; by pool: deferred (lean's self-play / scripted split) |
| league | `pool/score/<kind>`, `pool/game_share/<kind>`, `pool/sampling_entropy`, `pool/slot_share`, `pool/entries` (table), ratings (Bradley-Terry every update, lanes) | slots by kind, win rates by position | per member by name: win rate, target share, realised share, games, slots; sampling entropy: taken; in-training ratings: deferred (lean.eval rates) |
| game | `episode/*` (count, length, ends, results, lifespan, reward), `combat/{deaths,hits}_per_ship_minute`, `combat/{damage,kill}_share/<aspect>`, `physics/*`, `fog/*`, `reward/*` | none | shots, hits, hits per shot, tail share, deaths by cause, damage, game length, draws, opponents' row: taken; aspect shares, fog, physics, reward event shares: deferred |
| alerts | `alerts/*` (17 rules, e.g. combat collapse, critic useless EV < 0, entropy collapse, support clipping) | WARNING lines: value support, KL, skipped steps | an EV < 0 warning line: taken; the rest deferred (the dashboards show the series) |
| throughput | `train/environment_steps_per_second`, `train/ship_tokens_per_second`, `train/time/{rollout,learner,update,logging,checkpoint,cadence}_seconds`, `train/memory_peak_gigabytes` | steps_per_second, peak | collect / learn / update / diagnostics seconds, per-update peak, GPU temperature and clock: taken |

What v2's docs record as useful or useless (docs/rewrite/diagnostics.md): dropped as useless
the total loss, policy-gradient loss, entropy loss (= minus the entropy), loss proxies, ratio
mean (1 by construction), ratio max (one max over 12M tokens is noise; far-ratio share
instead), raw histograms; added after v1 because they were missing: EV measured before
fitting (the last-epoch EV flattered the critic), KL split into before-step and last-epoch,
update ratio per module, effective rank / dormant share (nothing else watched collapse),
action usage, a combat-collapse alert (an RL run from BC stopped fighting within ~60 updates;
seen only through hits and deaths per ship-minute). Lean keeps its existing names (the request);
so the loss, surrogate and entropy terms stay.

## 3. The final list

**Build now** (all N and the cheap W; none adds a host read in the hot path; the compiled
loss gains reductions only):

| item | names | where | cost |
|---|---|---|---|
| geometry losses on the stdout line | pair, field, edge in SHOWN | lean/train.py | free |
| value loss per level | `critic/value_loss/<level>` | minibatch_loss | small |
| next-state loss per column, pair loss per target | `heads/next_state/<column>`, `heads/pair/<column>` | minibatch_loss | small |
| EV, bias, return mean / std, calibration per level | `critic/explained_variance/<level>`, `critic/value_bias/<level>`, `critic/return_mean/<level>`, `critic/return_std/<level>`, `critic/calibration_error/<level>`, `critic/calibration/<level>/{predicted,realised,share}_<bin>` | target_pass (eager, epoch 0, stored values) | free |
| advantage mean abs | `critic/advantage_mean_absolute` | target_pass | free |
| entropy per factor, fire probability and sampled fire rate, stick / power usage | `policy/entropy/{flight,fire}`, `policy/fire_probability`, `policy/fire_rate`, `policy/usage/stick/<k>`, `policy/usage/power/<k>` | minibatch_loss | small |
| log-ratio stats, first-minibatch KL | `policy/log_ratio_mean_absolute`, `policy/far_ratio_share`, `policy/kl_first` | minibatch_loss / update | small |
| teacher: KL by factor, agreement, fire | `bc/kl/{flight,fire}`, `bc/agreement/{fire,flight}`, `bc/fire_probability/{teacher,student}` (only while the teacher's record is read) | minibatch_loss | small |
| hit head realised vs predicted | `heads/hit/{predicted,realised}_enemy`, `heads/hit/{predicted,realised}_team` | minibatch_loss | small |
| clip share, max gradient norm | `optimiser/clip_share`, `optimiser/gradient_norm_max` | update | small |
| parameter norm, update ratio per group | `optimiser/parameter_norm/<group>`, `optimiser/update_ratio/<group>` | update (once per update) | free |
| game statistics of the training games | `game/{shots,bullet_hits,collision_hits,deaths,kills}_per_ship_minute`, `game/hits_per_shot`, `game/tail_share`, `game/death_cause/{bullet,collision,zone}`, `game/friendly_damage_share`, `game/length_seconds/{self_play,league}`, `game/draw_share`, `game/games_ended`, `game/opponent/...` (the league opponents' ships) | the advance graph (one (2, S) sum per tick), summed per segment, read once per update | small |
| league per member | `league/win_rate/<label>`, `league/target_share/<label>`, `league/dealt_share/<label>`, `league/games/<label>`, `league/slots/<label>`, `league/sampling_entropy` | pool.League.metrics (host, one read) | free |
| throughput | `perf/{collect,learn,update,diagnostics}_seconds`, `perf/peak_allocated_update_gib`, `perf/gpu_temperature_c`, `perf/gpu_clock_mhz`, `perf/gpu_power_w` | lean/train.py | free |
| head errors in game units | `heads/next_state/error/<column>` and `.../baseline/<column>` (metres, mrad, m/s, store, shield points), `heads/pair/error/<column>`, `heads/field/error`, `heads/edge/error` | diagnostics pass, cadence (`LearnConfig.diagnostics_every`, default 16) | costly, cadence |
| representation health | `representation/{effective_rank,dormant_share,activation_rms}/block_<i>` | same pass | costly, cadence |
| EV warning | `WARNING critic explained variance below 0: <levels>` | lean/train.py | free |
| W&B views | lean/wandb_views.py: a workspace per stage with sections per group | offline build, push on the coordinator's word | none |

**Deferred** (with cost): in-sample EV and value KL (small: two more reductions in the loss);
entropy quantiles, near-certain share, factor coupling (small: a histogram in the loss);
switch rate (small, in the rollout); ratio drift (costly: an extra unroll); non-finite per
term (small); Adam moments (small); hit calibration bins / AUC (cadence pass, small on it);
per-level policy gradient (costly: a backward per level); flight style from lean.eval.style
(small but O(N^2) in advance, more compile); per-team-size / per-mode slices (training is 4v4,
one mode); damage / kill shares by aspect (small); in-training ratings (lean.eval does it);
alerts beyond the warning lines (host, free; the dashboards show the series first).

Costs to confirm on the GPU (for the coordinator): the compile check (more traced operations
in minibatch_loss and advance; the 10% tripwire may need a baseline reset; cold compile under
175 s) and steps/s with the new defaults against core (target within 1%).

## 4. Built (branch `logging-22`, 2026-11-29)

As the final list, names in lean/learn/NOTES.md "Logging". Differences from the list: the
per-row policy, teacher and hit measures are stacked into one reduction each
(`policy/factors`, `bc/factors`, `heads/hit` in the graph; `update` names the entries), which
cut the loss graph's added operations from +185 to +134; the GPU state comes from nvidia-smi
between updates (pynvml is not installed, so torch.cuda.temperature is unavailable).

- lean/learn/diagnostics.py (new): factor, teacher and hit measures; critic_sums /
  critic_metrics; the heads' decoding (column_error, next_state_errors); Taps
  (representation); parameter_groups / group_norms; diagnose (the cadence pass);
  tick_game_sums / game_metrics.
- lean/learn/training.py: minibatch_loss (the measures, `errors` for the pass), target_pass
  (critic sums, advantage |A|), update (vector measures, kl_first, clip share, max norm,
  update ratios, one float64 read, `diagnose_heads`).
- lean/learn/geometry.py: geometry_losses `errors` (pair, field, edge in game units).
- lean/learn/rollout.py: advance's `game` record, Rollout.game_sums.
- lean/learn/pool.py: League.metrics.
- lean/learn/config.py: diagnostics_every (16), diagnostics_views (64).
- lean/train.py: pair / field / edge on the update line, the detail line, the
  diagnostics_json line, perf (CUDA-event collect time), per-update peak, nvidia-smi, the EV
  warning (from update 8), --diagnostics-every.
- lean/wandb_views.py: two workspaces (BC: 12 sections, 79 panels; RL: 13, 89), built
  offline; `--save [--entity E | --url URL]` writes them (not run: the coordinator's word).

Checks (CPU, OMP 4): test_diagnostics.py 12 and test_wandb_views.py 4 pass; the quick tier
lean/learn + lean/model + lean/eval 216 passed, 2 skipped (one earlier run of it had 12
failures and 4 errors in lean/eval that did not recur: the rerun and test_style.py alone
pass; not explained); test_compiled.py (slow, CPU: compiled collect and update, loss equal to eager, fullgraph, static through the league) 5 passed on the final tree;
ruff clean. Traced operations (Dynamo, compile_check's miniature on the CPU with a counting
backend; core 757ceb27 -> branch): minibatch_loss 1,645 -> 1,779 (+8.1%), advance 3,260 ->
3,360 (+3.1%), the others unchanged, no graph break. GPU counts can differ; the tripwire's
tolerance is 10%.

For the coordinator (GPU): the compile check (traced operations, cold time against the 175 s
budget); steps/s against core on the real trainer for a few updates (target within 1%; the
added work per tick is the game sums in advance, per micro-batch a few reductions, per
update one weight copy, an nvidia-smi call and the league read; the diagnostics pass every
16 updates is timed in `perf/diagnostics_seconds`); `python -m lean.wandb_views --save
--entity ...` once the views may go online.
