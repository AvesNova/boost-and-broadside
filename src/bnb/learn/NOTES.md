# src/bnb/learn and src/bnb/train.py

The learner: rollouts, a BC stage, RL against a league, weight averages, checkpoints. Decisions:
`docs/rewrite/core-decisions.md`; history: `docs/rewrite/core-worklog.md` (and this file's git
log: the long notes before step L1). Evaluation is its own package (`src/bnb/eval/NOTES.md`).

## Entry points

    python -m bnb.train                                   # BC (96 updates), then RL (1000)
    python -m bnb.train --stage bc --out DIR              # BC only: DIR/bc.pt
    python -m bnb.train --stage rl --start DIR/bc.pt --out DIR   # RL from the hand-off: DIR/rl.pt
    python -m bnb.train --stage rl --start RUN/rl.pt:ema --out DIR  # a fresh RL stage from a checkpoint's EMA
    python -m bnb.train --resume DIR [--updates N]        # DIR's latest checkpoint (or a file)
    python -m bnb.train --fork CKPT --out NEW --updates N [--settings F]  # CKPT continued in NEW
    python -m bnb.train --smoke --device cpu [--stage bc|rl]     # tiny, eager
    python -m bnb.train ... --live-snapshots                # the live weights after every RL update
    python -m bnb.train ... --wandb online|offline|off    # W&B (default online; off without --out)
    TORCH_ELASTIC_SHUTDOWN_TIMEOUT=600 torchrun --standalone --nproc_per_node N -m bnb.train ...
                                                           # data-parallel on N GPUs (src/bnb/train.py: stopping)
    python -m bnb.train --team-size 16 --auto-size --out DIR     # 16v16 (64: 64v64), sized by a memory probe
    python -m bnb.learn.autosize --team-size 64           # the probe alone: its measurements and layout
    bash src/bnb/tool/node_setup.sh                           # a fresh GPU node: src/bnb/tool/NOTES.md

## Modules

- `config.py`: `LearnConfig` (every number, with its reason), `learning_rate`.
- `rollout.py`: `start`, `collect`, `abandon`, `Opponent`, `CollectCarry`, `Rollout`; seats, the
  league side (`league_networks`: capacity routing, every network slot in one batched call),
  hit labels, the teacher's record. A tick is
  `act` (returns a `Decision`: views, the live policy's sample through
  bnb.model.agent.agent_step, value, the scripted agent's per-ship parameters; the live
  policy's seats in `policy_step_chunks` chunks, `chunked_step`, each chunk a nested compile
  region traced once), `scripted_moves` (the scripted agent where it is used, below),
  `league_actions` (a `LeagueMove`) and `advance` (the game half is bnb.game.tick). `advance` returns
  each ship's bullet outcomes by age; `collect` assembles the segment's hit labels once at its
  end (`assemble_hit_labels`), nothing is written in place in the tick.
- `store.py`: `RolloutStore`, an update's segments, compact, streamed to pinned host memory on a GPU.
- `returns.py`: GAE per level, chaining across segments, advantage scaling and shares, the value
  supports' range monitoring.
- `training.py`: `update` (both stages), `TeacherTerm`, `make_optimiser`, the losses.
- `schedule_free.py`: `ScheduleFreeAdamW` (the `optimiser` option, below "Options").
- `rollout.observed_rows` gives the rows the auxiliary losses train.
- `gradients.py`: the gradient decomposition (a diagnostic, below).
- `diagnostics.py`: the logging-22 measures (below "Logging"): the policy's factors, the
  teacher's agreement, the critic's fit and calibration, the heads in game units,
  representation health, the update sizes, the training games' statistics.
- `autosize.py`: `choose`, the memory probe behind `--auto-size` (below "Team sizes and the
  memory probe").
- `weights.py`: `WeightAverages` (EMA and uniform), checkpoints: tensors and plain values only,
  an object of the code as its class's name and fields (`CLASSES`).
- `pool.py`: `League` (the pool of members and tallies, every member resident: level 1
  `allocate` of the network slots, level 2 `draw` / `member_draws` / `member_routes`, closing
  and draining slots, the persona parameter table), `SnapshotSchedule`, `retained`.
- `rewards.py`: v2's reward levels (those that train, `LearnConfig.level_names`) and the damage
  ledger.
- `compiled.py`: `graphs(shapes)`: act, advance, scripted_actions (one graph per environment
  count: one at self_play_share 0.5), league_networks, minibatch_values,
  minibatch_loss, and minibatch_loss_cuda_graphs (the loss replayed as CUDA graphs, torch.compile
  "reduce-overhead"; used on a GPU while `LearnConfig.loss_cuda_graphs`, the default; the
  update copies a minibatch's first gradients, since a replay overwrites the graph's outputs).
  `LearnConfig.compile_shapes`: "static" (the default) compiles
  each for the run's sizes (environments, slots, fields, micro-batch, the league table: all
  fixed in a run) and any second compile raises; "dynamic" compiles once for every size (duck
  sizing off). The critic's support (`returns.value_support`) is built on the device once per
  process (cached per ranges, bins and device) and passed into the graphs; the next-state support is a policy buffer (a table made
  with torch.tensor inside a graph is a pageable copy at every call).
- `tick_graph.py`: `TickGraph`, the collection tick replayed as one CUDA graph
  (`LearnConfig.collect_cuda_graphs`, default on; static shapes on a GPU). `collect` (both
  layouts) runs a segment's first tick as before, then captures the whole tick (the compiled
  act, scripted, league and advance calls; a packed run's every part and its packed records)
  with torch.cuda.CUDAGraph and replays it for the other ticks; the graph is freed at the
  segment's end, so anything set between segments (league.prepare's table, the deals, the
  weights) is captured afresh. The state and carry live in buffers the graph owns (each
  replay copies the tick's new values back into them); the league tallies the tick reassigns
  (`record`, `draw`) are copied back into the tensors they held before the capture. A
  replay's records are overwritten by the next replay: the next replay waits for the store's
  copy stream, and collect's own lists take clones. The captures share one memory pool, so a
  later capture can place its outputs in blocks an earlier capture used for temporaries (which
  that capture's replay rewrites while the store's copy stream may still be reading them):
  every capture after the first copies its outputs into buffers allocated outside the pool.
  Without that (abb32fd4 to the fix) the store held other ticks' values in about half the
  replayed ticks (heading, value, key_mask): BC diverged and RL's kl_first was 0.4.
  Graph and no graph are bitwise equal on
  the same seeds (600 ticks, plain and packed, league networks playing). The tree walks
  (`positions`, `with_leaves`) recurse through module functions: a closure that calls itself
  is a reference cycle, and one per call held a replay's outputs and the graphs' memory until
  Python's full garbage collection, which a training run seldom reaches (peak +0.8 GiB an
  update until it was fixed; now flat).
- `src/bnb/train.py`: the stages, checkpoints, `--resume`, the graceful stop (`StopRequest`).
- `parallel.py`: data-parallel training over torchrun processes (`DataParallel`, `start`):
  each process its share of the environments and its own rollout; `update(parallel=...)` sums
  each minibatch's token counts, the target pass's tallies and the gradients over the
  processes, so the step is the whole batch's (the same weights on every process);
  `League.merge` sums the processes' new games into the tallies after each collect (each
  process decays by league_decay ** N per game). Rank 0 prints, logs, writes checkpoints and
  snapshots; ranks above 0 keep their games, league slots and random states in
  `checkpoints/rank<k>/`. Checks: `tests/parallel_check.py` (torchrun, gloo) and
  `tests/test_parallel.py`.
- `src/bnb/wandb_log.py`: W&B logging (`WandbLog`, `update_record`, the run's name and kept id);
  the backfill from a train.log is toolbox/training/wandb_backfill.py.
- `src/bnb/wandb_views.py`: the W&B workspaces (one per stage, sections per group; built
  offline, `--save` writes them).

## The recipe

- **Update:** 2,048 environments x 1 segment x 512 ticks (1,048,576 environment ticks), returns
  bootstrapped only at the end of a seat's ticks, 4 epochs, 32 minibatches, micro-batches of 2
  views with gradient accumulation (speed only, per GPU), targets once per update.
- **Levels** (author 2026-12-19; damage, kill_death and outcome from 2026-11-28 ~13:30):
  damage_dealt, damage_taken, kill, death and outcome train (section "Five reward levels and
  the aggression dial"); objective_progress and objective (no mode pays them yet) only with
  `LearnConfig.objective_levels` (off): no rewards, returns, supports, value bins, value loss
  or store columns for them, and the value loss averages over the levels that train. The
  per-level settings keep all seven levels (`LEVEL_NAMES` order; `LearnConfig.per_level`
  picks; a settings file with another count is refused); the model's critic has
  `ModelConfig.value_levels` levels, set by bnb.train from the learner (a checkpoint from
  before 2026-12-19 has 3 and neither resumes nor forks on this layout; it still loads and
  plays for evaluation, which builds the policy from the checkpoint's own config).
- **Dead ships** (author 2026-11-28, option C on the team-wide levels): a fallen ship's value in
  the returns (its post-death ticks and the update's bootstrap) on the outcome (and the
  objective levels when on) is its living team-mates' mean value at that tick and level
  (`returns.fallen_team_values`, the store's `fallen` record), so the outcome reaches its
  earlier ticks at gamma^k; on the damage and kill halves, each ship's own, it is 0 (a team-mate's
  value there holds that team-mate's own future damage and kills). Its death penalty stays. Team-shared payments (boundary deaths,
  friendly-fire compensation, unattributed boundary healing) go to the living ships only.
- **Seeds:** the explicit generator takes `--seed` + 1,000,003, torch's default generators
  (initial weights, the compiled rollout's draws) `--seed`, the deal generator (`start`'s and
  each segment's deals, compiled or not: `collect(..., deals=)`) `--seed` + 2,000,003, so runs
  of one seed that differ in a setting get the same deals: the same starting games, and each
  segment the same pool of deals in the same order, while the environment count, segment
  length, team-size range, persona spread and the game's deal settings match. Which
  environment a deal lands in follows the games' lengths, so it differs once the policies do.
  Runs from one BC start from the same weights. Sampled actions are not matched in any useful
  sense: the games diverge from the first different action.
- **BC stage** (`update(..., cloning=True)`): the student plays its own games (half self-play,
  half against the scripted agent). Loss: cross-entropy of the 42-way policy against the scripted
  teacher's full distribution (its joint over the 42 actions, flight x fire, `bnb.scripted.Choice`) at 1.0, plus the
  entropy bonus (0.003, as RL: author 2026-11-24, "on for the whole run, teacher phase
  included"; applied since 2026-11-28, item 11), value and the auxiliary heads; no
  surrogate. 96 updates (100.7M ticks at 2,048 x 1 x 512), the learning rate warmed up over
  `bc_warmup_steps` (512 Adam steps, 4 of the 96 updates; RL's `warmup_steps` 2,000). The hand-off is
  the stage's EMA, with a fresh optimiser, warm-up, league and averages.
- **Teacher term in RL** (removed 2026-11-29, restored by the author 2026-11-30 ~00:50 for
  arm 4): the same cross-entropy at 0.5 x 0.95^k at RL update k; off for good once
  the win rate in the decided games against the yardstick (wins over wins and losses from the
  decaying tallies, draws left out: `League.yardstick_win_rate`) reaches 0.45 with at least
  `teacher_gate_games` (100) decided games against it ended (`League.decided`, not decayed),
  or the weight falls below 0.005. The evidence rule (2026-11-29): in arm 3's RL, at update 0 with 512-tick
  segments, the few league games that ended inside the first segment (short, decisive ones)
  read a win rate of 1.000, so the gate tripped at once and the teacher term never ran. Arm 3
  rated about 160 Elo below arm 1b (which had the term) and kept 0.66 of its 16v16
  generalisation against arm 1b's 0.96, so the term is back, with the minimum-game rule
  (`test_recipe.py`: a handful of early won games do not trip the gate). The removal also
  dropped `teacher_weight` from the logs and the gradient diagnostic's `teacher` term; both
  are back.
- **The scripted agent where it is used** (2026-11-28, item 6; audit findings 5 and 6):
  `rollout.scripted_moves` calls it on the league environments every tick (the scripted slots'
  moves; rows playing networks are computed and unused) and, while the teacher is used (BC; RL
  until the term is off for good: `collect(teacher=...)` from bnb.train), on the self-play
  environments too. The two calls are one graph (`scripted_actions`, the same sizes at
  self_play_share 0.5), both from the first tick, so the term switching off drops a call and
  compiles nothing. The teacher's record (`Rollout.teacher`, (T, S, M, 22) float16) holds the
  seat's own rows only (`own_slots`: its living ships in slot order, M = team_size_maximum,
  zero past them) as the 21 flight probabilities and the fire probability; the loss gathers
  the policy's own rows and forms the joint in float32 (`teacher_joint`). With the term's
  weight 0 the record is neither written nor copied (a zero record of the same shape goes into
  the same loss graph; scoring it costs nothing measurable) and once the term is off the store
  drops it (`RolloutStore.drop`).
- **Averages:** an EMA (0.95 per update) and a uniform mean, both started from the live
  weights at the end of the stage's warm-up (author 2026-11-30; the EMA a copy of the live
  weights until then, so no warm-up weights remain in either); side copies never read by
  training, saved with the live weights.
- **Optimiser:** fused Adam, no weight decay, epsilon 1e-5, global clip 2.0 (author 2026-11-29:
  3.0 in arm 3 never bound, arm 3's BC peaking at a norm of 2.6; 1.0 before bound on 97-99% of
  RL steps), a non-finite step
  skipped and counted; learning rate 3e-4 after a 2,000-step linear warm-up per stage, then
  constant.
- **PPO:** clip 0.2; no KL stop (`approximate_kl_epoch_<k>` logged, a warning above 0.02);
  advantages summed over levels and divided by their standard deviation, mean kept.
- **Loss coefficients** (fixed, on scale-free terms): value 0.1 (author 2026-11-29, queue item 28; 0.25 from 2026-11-28, literature-loss-balance.md; 0.05 in arm 3 and before 2026-11-28), next-state 0.02 (0.1 before 2026-11-30), hit 0.05, entropy
  0.003 on the joint 42-way entropy in both stages; the incoming-hit and damage heads
  (PROVISIONAL, queue item 25, 2026-11-29, as hit) 0.05 each; the seen head (PROVISIONAL,
  queue item 27, as hit) 0.05. The pair, field-edge and map-edge terms are gone (queue item
  27, author 2026-11-29; below).
- **Incoming hit and damage** (queue item 25, author 2026-11-29; src/bnb/model/NOTES.md): the
  target's view of the step's hits, from the next-state record's last two columns (the
  damage the ship took from bullets and from collisions; no new rollout record, the store
  keeps the record float16). Both on the `observed` rows (alive at the step's start: the
  step that kills a ship is a hit, no later tick needed, so no row is lost at a segment's
  end), nats per observed row: the incoming class (none, bullet, collision) on every such
  row, the damage's HL-Gauss cross-entropy summed over the rows with a hit (so each hit row
  weighs as a row of any other per-ship head, and the term's size follows the hit rate; the
  minibatch's hit count is not among the store's counts). Longer horizons (4, 16, 32 ticks)
  are planned and would mask the rows whose horizon passes a segment's or episode's end.
- **Seen** (queue item 27, author 2026-11-29; src/bnb/model/NOTES.md "Seen head"): P(in a living
  enemy's sight after the step), nats per own row, on the viewer's own living rows only (an
  enemy's "seen by us" is observed). The label is the next-state record's last column,
  computed in `advance` by the game's sight test (`sighted_by_enemy` of the state after the
  step, the tracking circle from the state before: what the step's perceive tests); one
  float16 column more per ship-tick in the store. Measures `heads/seen/{predicted,realised,
  base_rate_nats}`.
- **Auxiliary rows** (author 2026-11-28): next-state, hit, incoming-hit and damage train on the
  rows the seat sees (`observed`: its living ships and the enemies visible this tick; hidden
  enemies and dead ships masked). A next-state row also needs the ship alive and visible to
  the seat after the step (its target is what the team sees on both ticks) and the episode
  not ended; a hit row a label (a plain game label, an enemy's bullet too). A bullet reports
  once, at its first contact (hit) or its last tick (miss), and one in flight at an episode end
  or the update's end never reports, so there hits would be labelled and misses not: the store
  unlabels every row whose miss would land after its episode's last tick or the update's last
  tick (`store.unresolved_rows`, in `end_segment`: the 11 rows before each such end;
  2026-11-28, training-review-2 part 1).
- **Returns:** one discount (0.9997, a 111 s horizon) and one GAE lambda (0.97) for every
  level (`LearnConfig.discount`, `gae_lambda`; queue item 28, author 2026-11-29; v2's
  per-level 0.982 / 0.990 / 0.995 / 0.999 / 0.9997 and 0.81 / 0.90 / 0.95 / 0.97 / 0.97
  until then). The discount defines the objective, so every level asks the same long-run
  question; lambda is the bias-variance lever (gamma lambda's horizon 33 ticks on every
  level). The levels keep separate value heads (the Hybrid Reward Architecture, van Seijen et
  al. 2017). docs/rewrite/sections/returns-28.md.
- **Rewards:** v2's levels, damage and kill_death each split in two halves since 2026-12-19
  (the objective levels off by default). Weights: the outcome 10 a
  win (the anchor); damage 2.74 per 100 points (both halves) and kill_death 2.67 a kill (both
  halves), each priced at its
  measured worth to the outcome (a logistic fit of the win on the material balance over the
  default scripted agent's 4v4 games, as the outcome's discounted value; queue item 28): under
  the one discount they are close to potential-based shaping of the outcome. One win = 3.7
  kills = 46 hits. Value supports from measured returns (2026-11-29, queue item 28, under the
  one discount; the default scripted agent, 1v1, 4v4 and 16v16; Monte Carlo returns, a
  perfect critic's target, which bound the bootstrapped lambda-returns of a converged
  critic): damage +-5.1 (+-5.6 under item 15's 0.982), kill_death +-10 (+-8.2), outcome +-10,
  objective levels +-1 (placeholders); each symmetric, the largest |0.1st| or |99.9th|
  percentile over the three sizes rounded out, 57 bins across the range plus 3 buffer columns
  of the same width beyond both ends (63 bins; src/bnb/model/NOTES.md). Damage and kill_death
  are symlog (`value_knee`, the event rule: one event x 0.9997^3,934 = 0.307, the least one
  event can weigh in a return: a hit of 8 points 0.067, a kill 0.82; e^-3 until 2026-11-29;
  innermost bins 0.011 and 0.079, outermost 1.18 and 1.26); outcome (bimodal) and the
  objectives linear (bins 0.357 and 0.0357). At 4v4 99% of the returns lie in 50 / 41 / 31 of
  the 63 bins, the largest bin 6.8% / 15.3% / 6.2% (35% / 36% / 6% under the short
  discounts). The outcome's middle bins are empty by construction: with no clock a game lasts
  at most 3,934 ticks, so |outcome return| >= 10 x 0.9997^3,934 = 3.1 except draws. The range
  monitoring counts bins in bin space (`usage_counts` takes the knees); its thresholds
  (`range_narrow_bins` 8, `range_bin_share`) are unchanged.
- **Store:** positions and PPO numbers float32, other floats float16, actions int8;
  `observed` is resident (counted on the device). The
  counts per view are own, next_valid, labelled and observed tokens (the pair counts went
  with the pair losses).
- **Privileged critic** (branch critic-48, 2026-11-30; `ModelConfig.privileged_critic`, off by
  default; `--privileged-critic`, `--privileged-stop-gradient`; `src/bnb/model/NOTES.md`). On:
  `act` builds each seat's `privileged_record` from the true state and the live step adds the
  encoder's term to the value, so the stored values and the bootstrap are the privileged
  critic's; `collect` keeps the record per tick (`Rollout.privileged`, float32 in the store,
  9 floats = 36 bytes per ship slot and tick); the update's loss, the fresh-target pass
  (`targets_every_epoch`), the gradient decomposition and the diagnostics read it
  (`training.critic_input_names`, `critic_inputs`). Off: no record is built, stored or read,
  and the calls are the ones made before the option existed.
  Cost, measured on the CPU, eager, float32 (4 threads, 2026-11-30), option on against off:
  the store 6.13 -> 7.04 MB at 32 environments x 64 ticks (+14.7%; at the default update,
  512 ticks x 3,073 views x 8 slots, +453 MB of pinned host memory); the encoder's activations
  held for the backward pass, 72 MB per micro-batch of 512 ticks x 2 views; at 32
  environments x 64 ticks (48 seats; two rounds of three updates each, medians) collect 10.4
  -> 11.3 s (+8%) and the update 13.1 -> 13.8 s (+5%; 14.3 s with the stop-gradient), single
  updates spreading about 5%; at the default shapes the live step of one 512-seat chunk 109 ->
  113 ms (+4%) and one micro-batch's forward and backward 849 -> 864 ms (+2%). Not measured on
  a GPU; the compile tripwire (`toolbox/benchmarks/compile_check.py`) needs one.
- **Opponent-win-rate critic** (branch opponent-critic; `ModelConfig.opponent_win_rate_critic`,
  off by default; `--opponent-win-rate-critic` or `--settings` {"model":
  {"opponent_win_rate_critic": true}}; `src/bnb/model/NOTES.md`). On: `collect` copies the
  league's per-member win rates (`League.win_rates`, the decaying tallies PFSP reads) once at
  the segment's start into `CollectCarry.win_rate_table`, so a seat's rate is constant over
  the segment while `League.record` moves the tallies in the tick; `act` gives each seat its
  rate (`rollout.seat_win_rates`: both seats of a self-play game 0.5; a league seat its
  member's rate from the table, re-read when a re-deal draws a new member; a RETIRED member's
  0.5) and the live step adds its term, so the stored values and the bootstrap are this
  critic's. In BC the league holds only the scripted agent and tallies the BC games against
  it, so the league seats read the BC stage's rate against scripted; without a league (tests)
  every seat reads 0.5. `collect` keeps the rate per tick and seat (`Rollout.opponent_win_rate`,
  float32 in the store, 4 bytes per view and tick) and the update's loss, the fresh-target
  pass, the gradient decomposition and the diagnostics read it (`training.CRITIC_INPUTS`,
  `critic_input_names`, `critic_inputs`, shared with the privileged record). The table is a
  device tensor of fixed shape (members,): new rates are new data for the compiled tick, no
  host read. A run from `--start` without the encoder gets a fresh one (`train.CRITIC_ENCODERS`).
  Off: nothing is built, stored or read.

- **State critic** (branch state-critic; `ModelConfig.state_critic`, off by default, no
  flag: `--settings` {"model": {"state_critic": true}}, with `state_critic_width` and
  `state_critic_trunk_features`; `src/bnb/model/NOTES.md` "State critic"). On: `act` builds each
  seat's `state_critic_record` (every ship's true state, the enemy flag, the clock; the
  critic turns it, the zone and the fields into one flat input per ship in that ship's body
  frame and runs a three-layer FFN, sized for the run by bnb.train's `run_sized`) and the
  values are the state critic's, so the stored values and the bootstrap are its; the record
  is kept per tick in the privileged record's place (`Rollout.privileged`, store key
  `privileged`, float32: 11 floats = 44 bytes per ship slot and tick; at 2,048 environments x
  512 ticks at 4v4, 3,073 views x 8 slots, 554 MB of pinned host memory; the observation's
  globals, which the critic reads the zone from, stay float16 as in every run) and every pass that
  runs the critic reads it (`training.critic_input_names` checks the record's width against
  the policy's critic). The value term trains the critic only: the gradient decomposition's
  `gradient/norm/trunk/value` and `share/trunk/value` read 0 (`critic_norm` 0, its cosines
  NaN). Its parameters are in the policy and the one optimiser (`optimiser/update_ratio/
  state_critic`). Tested on the CPU (quick tier, the compiled slow tests: the learner's
  with dynamic shapes, the critic's fullgraph with static shapes under bf16; the smoke run
  with --resume); not run on a GPU or under the loss CUDA graphs (no host read in the
  critic: static shapes, the slot sort on the device).

## The league

Every member resident (`pool.py`; option 3, author 2026-11-29: the queue's item 24;
docs/rewrite/sections/league-24-progress.md). Before it, level 1 loaded members into K = 12
slots by their shares and an unloaded slot drained until its last game ended; with the
shrinking zone a game lasts up to 3,934 ticks (31 updates at 1 x 128 ticks), so at 8,192
environments all spares sat draining, new snapshots got no games and the mix froze (arm2,
2026-11-29; the simulation below: total variation 0.6 to 0.7 between dealt and target).

- Environments 0 to E/2 - 1 are self-play (two live seats); the rest are league games (one live
  seat); the live policy's games continue across updates.
- The pool (host memory), fixed member indices: the yardstick scripted agent (0), the EMA (1),
  the uniform average (2), up to 12 snapshots, then the scripted personas
  (`LearnConfig.league_personas`, four placeholders from the persona study's round 1). All are
  sampled alike. The BC stage's league holds the yardstick only; RL opens it
  (`League.open`): the personas and the EMA join before the first deal, the uniform average
  once it holds an update, snapshots by the schedule. Tallies: AlphaStar's decaying games,
  wins, draws (0.99 a game, unplayed 0.5); targets PFSP (1 - p)^2 with the 1/8 uniform floor.
- Slots: a scripted member needs no network slot (its rows take the one scripted call with its
  parameter row; one scripted entry each, no row limit). The networks have S = 2 +
  snapshot_members + league_spare_slots = 14 + 4 = 18 slots of C = ceil(1.25 L / S) rows (72 at
  L 1,024, 285 at L 4,096), fixed for the run: the total capacity stays 1.25 L, on more,
  smaller calls. A slot is free, loaded, closing (its member's, no new rows, freed once empty)
  or draining (a retired snapshot's games); a load copies weights into the slot's own device
  buffers (graph inputs: no compile).
- Level 2 (`draw`, at a game's end, in the tick): the member by its PFSP share (computed in the
  tick from the tallies) among the members with a free row (capacity: loaded slots x C; L for
  a scripted member): accepted within the free rows, one redraw, then the scripted members by
  their shares. A member at its capacity is skipped, so its share is capped by its capacity and
  the excess goes to the others by their shares. Then every present member's games are routed
  over its slots by rank (row k in slot k // C, loaded slots first), every tick: the carry is
  per environment, so a game moving between two slots of one member changes nothing.
- Level 1 (`allocate`, at `open`, after every update and at every segment's start, host side):
  each present network member holds a loaded slot (a new snapshot is loaded as it joins and
  plays from its first tick; one slot kept free for it); the rest go one at a time to the
  member most short of its share, q L - n C > 0, so a member holds about ceil(q L / C) slots
  as far as the spares go; a member's surplus closes (its fewest-rows slots), a closing slot
  it needs again reopens. A member dropped by retention stops at once; its slots with games
  drain (RETIRED, untallied), the others free. No game is ever re-dealt. If no slot is free
  for a new member, the most served member's surplus closes and the new one loads when it
  frees (`unhoused`; 0 in every simulation).
- Large shares (the choice, for the author): one slot is C = L / 14.4 rows, so a member with
  more than about 0.07 of the games needs several (the uniform average's 0.19: 3). The spares
  go to the most short first; when they run out the largest members are capped and their
  excess spreads over the others. The simulation
  (`toolbox/training/league_simulation.py`, 120 updates, synthetic win rates, games of
  300 to 2,160 ticks plus a 5% tail to 3,934): total variation between dealt and target over
  10-update windows 0.06 at 8,192 x 1 x 128 with 4 spares (0.04 with 8, 0.03 with 4 spares
  and capacity factor 1.5), 0.03 at 2,048 x 4 x 128 (0.02 with 8 spares); the sampling noise
  alone is 0.07 per update, about 0.02 per window. Before: 0.7 and 0.3.
- Compute: every network slot runs on W = C rows in one batched call (`league_networks`:
  torch.func.vmap over the S slots' weights, which `League.prepare` stacks once per segment,
  the matmul weights in bf16 under bf16; a free slot runs a filler no row reads), routing and
  merge in the same graph (queue item 29: the per-slot calls, one graph called once per slot
  holding weights, were host-bound, 1.04 ms of host time each, 16.6 of the league's 18.7 ms a
  tick at the cap; batched 9.8 ms, docs/rewrite/sections/perf-29.md). Simulated network calls per tick
  16 (before: 13) and rows 1.13 L (before: 1.34 L) at 2,048 x 4 x 128; 16 (before: 9) and 1.13 L (0.92
  L) at 8,192 x 1 x 128 with 4 spares. The EMA plays from RL's first tick, so the routing
  compiles there and never again (`test_the_league_tick_is_static_through_loads_unloads_and_duplicates`).
- Checkpoints from before option 3 (K slots and debts) do not load (League.load says so; the
  old config's `league_slots` is gone too).
- Snapshots: v2's schedule (5, 10, ... 160M RL steps, then every 30M) and retention (newest 8,
  plus the nearest to each age 2^k back, at most 12).
- Checkpoints: every 10M environment steps, `DIR/checkpoints/<stage>_<steps>.pt`, none deleted:
  live weights, averages, optimiser, league tallies, teacher term, counters, the games in progress
  and the generators' states. Each snapshot's weights are written once to `DIR/snapshots/`.
  `--resume` continues with the checkpoint's settings and plan, giving the same updates as a run
  that never stopped (to rounding; `test_train.py`).
- Stop and pause (item 19, author 2026-11-28 ~19:55): SIGTERM or SIGINT asks the run to stop; it
  finishes the update in progress, writes a checkpoint like the periodic ones (off the 10M
  schedule: `DIR/checkpoints/<stage>_<steps>.pt`), prints `<stage>: stopped after update N ...`
  and exits 0; a second signal ends the process by that signal (no checkpoint; the last one stays
  whole). Pause = stop + `--resume DIR`. The stop waits for an update boundary (a checkpoint
  mid-update would have to keep the partial store and the league's mid-collect tallies), so the
  wait is up to one update (~120 s on the laptop at ~8,700 steps/s, more with the gradient
  diagnostic) plus the write, longer than systemd's default 90 s stop timeout: start training
  units with `systemd-run --user -p TimeoutStopSec=300 -p KillMode=mixed ...` (mixed: SIGTERM to
  the trainer only; W&B's service and compile workers are killed after it exits, not before).
  The check and the logging are host code between updates, outside every compiled graph.
- W&B (item 19): one W&B run per stage in v2's project `boost-and-broadside-v2`, named
  `<DIR>-<stage>` (`<parent>-<stage>` when DIR is named for the stage, e.g.
  runs/dry-2026-11-28/bc -> dry-2026-11-28-bc), grouped by the base name, id kept in
  `DIR/wandb.json` so `--resume` continues the same W&B run (resume="allow"). The x-axis is
  `environment_steps` (the stage's); each update logs every metric `update` returns (the shown
  ones, the range and KL monitors, per-epoch KL, advantage shares, the gradient decomposition's
  `gradient/...` when measured), the league's numbers (`league_slots/<kind>`,
  `league_win_rates/<i>` by present member, scripted_win_rate, scripted_dealt, ...),
  steps_per_second and peak memory, and the stage's cumulative `agent_steps` = `steps` x the
  ships in a game at the deal, both teams (2 x team_size_maximum; computed on the host, no
  device counting), so runs at different team sizes compare (`steps`, the x-axis, stays
  environment ticks). `agent_steps` is in the update line, the W&B record, the checkpoints and
  the stage's `saved` line; `agent_steps_per_second` = `steps_per_second` x ships per game (the
  update's; W&B `perf/agent_steps_per_second`). Config: LearnConfig, ModelConfig, GameConfig, seed, commit
  (`-dirty` when the tree has uncommitted changes), stage, plan (paths as directory names).
  Online without credentials, or a failed online start (60 s), falls back to offline (files in
  `DIR/wandb`, `wandb sync` later); any W&B failure is a warning and training goes on. W&B's
  git, code, console and system metadata (host, user name, command line) are off. A resume from
  a checkpoint before the last logged update logs those updates again (a graceful stop leaves
  none).

## Lopsided league (queue item Q4; `LearnConfig.lopsided_splits`, off by default)

League games (not the self-play half) dealt as uneven splits with the live policy on the
smaller side, each member handicapped so the live policy's win rate against it sits near
`lopsided_target` (0.5); every member, the scripted ones included. Off (`lopsided_splits` empty,
the default) nothing below is built, drawn or logged, and the deals, tallies and checkpoints are
the ones made before the option existed.

- Rungs (`pool.lopsided_rungs`): rung 0 is the run's own deal (4v4), then each split (live,
  league). A split keeps the live side at 1 to `team_size_maximum` ships (the teacher record's
  rows per seat), the game within the 2 x `team_size_maximum` slots (slots are shared between
  the teams, `game.deal`), the league side larger, its ratio at most `lopsided_ratio_maximum`
  (2.0), the ratios rising. The arm's rungs: 4v4, 3v4 (1.33), 3v5 (1.67), 2v4 (2.0); 3v5 fills
  all 8 slots, 3v4 leaves 1 empty, 2v4 2. 2v3 (1.5, 3 empty) is left out: mixing 3v4 and 3v5
  reaches the same ratios on fuller games. The wide rungs add 2v5 (2.5, 1 empty) and 2v6 (3.0,
  all 8 filled) with `lopsided_ratio_maximum` 3.0 (top log2 ratio 1.585): handicaps up to 3:1
  with the live side never below 2 ships (no 1-ship rung such as 1v3).
- Handicap h per member, in doublings of the ship ratio (`League.handicap`, (members,) on the
  device): a game's rung is drawn at its deal, in the tick, from its member's h. First the
  spread (`spread_handicap`): h' = h + Normal(0, `lopsided_spread`) (0.25 doublings), clipped to
  [0, the top rung's log2 ratio]; at spread 0 h' = h with no draw (the deals and the generator's
  stream as without the setting). Then the two rungs around h' by linear interpolation in log2
  ratio (`rung_weights`, `lower_rung`), so the expected log2 ratio is h away from the clips (a
  member near 0 or the top gets games pushed inwards: at h = 0 half its games are 4v4, the rest
  above) and fractional ratios come from the mix. The spread spreads each member's games over
  more rungs, so its value is learnt over a band of ratios rather than at one or two. The draw
  is one more normal per finished league game, on the device, at fixed shapes (one compile).
- Controller (`League.record`, in the tick): each ended game moves its member's h by
  `lopsided_step` (0.005) x (score - target), score 1 a win, 1/2 a draw, 0 a loss, within [0, the
  top rung's log2 ratio]: wins push toward bigger handicaps, losses toward smaller. A per-game step
  (an Elo-style update) rather than one per update from the decayed tallies: the tallies
  remember about 100 games, which for a member at PFSP's floor (about 2 games an update at 17
  members and 270 league games an update) is about 50 updates. At about 1,100 Elo per doubling
  (equal-strength scripted games), the score's slope near 0.5 is about 1.6 per doubling, so the
  loop's time constant is about 1 / (0.005 x 1.6) = 125 games and its noise about 0.02 doublings
  (20 Elo); a member's games in flight (about 60 at an equal share of 1,024 league games) delay
  the reading, and 0.005 keeps step x slope x delay near 0.5 (stable).
- Start: the step is 0 until the league opens (the BC stage stays at rung 0). At `open` and when a
  checkpoint without the controller is loaded with it on (`--fork`), each present member starts
  at the h its win rate p implies, 400 log10(p / (1 - p)) / `lopsided_elo_per_doubling` (1,100),
  p within [0.5, 0.995] (so at most 0.84 doublings): without it a member the live policy beats at
  99% sits at PFSP's floor and would need about 300 games to climb. A member joining (a new
  snapshot) starts at 0.
- Deals (`rollout.draw_next_episodes`, `redeal`): the segment's deal pool holds a block of E
  deals per rung (block 0 the run's own deal, drawn as before; block k at rung k's sizes with the
  live side the learner team), so the shapes stay fixed for the run (one compile); a finished
  league game draws its member, then its rung (`League.draw_splits`, the spread included), then
  takes the next deal of that rung's block (6 blocks with the wide rungs). Self-play games always take block 0. A run's first league games (and the
  games in progress at a fork) are rung 0. `CollectCarry.split` (L,) holds each league game's
  rung.
- Bookkeeping that needs no change: rewards, returns and value targets are per ship and per seat
  (`rewards.reward_step`, `returns.fallen_team_values`) and read the slots that exist; the
  outcome pays every ship of a team +-10; team-shared payments split over the receiving team's
  living ships, so a ship of the smaller team gets a larger share of each such event (each event
  stays zero-sum between the teams). There is no survival reward: a ship earns only by damage,
  kills and the outcome. What an outnumbered ship can gain by surviving is the discount on a
  later loss (10 x 0.9997^t: a loss 1,000 ticks later costs 7.4 instead of 10).
  Measured (2026-12-08, CPU, the yardstick on both sides, training spawn; 128 games at 4v4 and
  3v4, 48 at 3v5 and 2v4): mean game length 38.7 / 34.0 / 34.6 / 28.2 s, the smaller side's
  win rate 0.55 / 0.23 / 0.10 / 0.02, its rewards per ship over a game (damage, kill_death,
  outcome) +0.08 +0.09 +1.1 / -0.21 -0.70 -5.5 / -0.32 -0.94 -7.9 / -0.78 -1.71 -9.6, zone
  deaths at most 1%: uneven games end sooner, not later, and the smaller side's reward follows
  its result.
- Logging: per present member `lopsided/handicap/<label>`, `lopsided/ship_ratio/<label>` (2^h),
  `lopsided/split_share/<label>/<rung>` (games dealt this update), `lopsided/win_rate/<label>/
  <rung>` (score per game ended at that rung, since the start); over all members
  `lopsided/split_share/<rung>`, `lopsided/win_rate/<rung>`, `lopsided/occupied_slot_share`
  (ships dealt over slots, by games), in W&B under `lopsided/` (no workspace section: the views
  test plots only series a default run logs). train.log adds a line per
  update: `rl update N lopsided [<label> <ratio>:<win rate> ...] split_shares [4v4:.. 3v4:..
  ...] occupied_slot_share X` (the win rate the decayed tally PFSP reads). The ratio shown is
  2^h, the centre of the member's games; the split shares show their spread. `lopsided_spread`
  is in the run's config with the other settings (W&B `learn.lopsided_spread`, the
  checkpoints' `learn_config`).
- Cost: the networks and the game run on all 8 slots whatever the rung, so an empty slot is
  wasted compute: at the pre-check's win rates (B4DR10D, RL updates 96-192) the handicaps
  imply about 6% of league slots (3% of all) empty and 3.25 live ships per league game against
  4, so about 6% fewer trained ship rows per update. `agent_steps` still counts 2 x
  team_size_maximum ships per environment tick; occupied ship-ticks are in `game/ship_minutes`
  and `game/opponent/ship_minutes`.
- PFSP reads the same tallies, now of handicapped games: as every member nears 0.5 the target
  shares flatten towards uniform, so the scripted members (5 of 17) get more league games than
  without the handicap (their 4v4 win rates near 1.0 kept them at the floor).
- Data-parallel: `merge` adds each process's handicap steps and per-rung counts.
- `--fork CKPT --out NEW --updates N [--settings F]` (src/bnb/train.py): a resume of CKPT into a new
  run directory (snapshots copied in), with F's learn fields among `train.FORK_FIELDS` (the
  `learning_rate`; the lopsided settings, the spread included; the speed-only
  `collect_cuda_graphs`, `loss_cuda_graphs`, `micro_batch_views`, `policy_step_chunks` and
  `stream_rollout`) over the checkpoint's; live weights, averages, optimiser, league, teacher
  term, games in progress and generators continue, so a fork without settings repeats the
  source run's next updates (to rounding). The new directory resumes with `--resume NEW`.
  The three speed-only fields (per-GPU best: `--micro-batch-views`, `--policy-step-chunks`,
  `--stream-rollout / --no-stream-rollout`) also change on `--resume`; the checkpoints'
  LearnConfig keeps them. No divisibility is needed (the last micro-batch is padded, the last
  policy chunk shorter), and a resume is a new process: it compiles and captures its graphs anew.
  On a GPU, a start with no explicit value takes the speed profile of the GPU model and run shape
  (bnb.learn.speed_profile, measured by `python -m bnb.tool.speedtune`; src/bnb/tool/NOTES.md
  "Speed sweep"), recorded in machine.json's `speed`; `--no-speed-profile` turns it off.
  A fork may add rungs on top of its checkpoint's (B16DR24D's four, then 2v5 and 2v6): the
  handicaps and the first rungs' tallies carry over, the new rungs' tallies start at 0; any
  other change of the rungs is refused. A checkpoint from before `lopsided_spread` loads with
  0.0 (`train.CHECKPOINT_LEARN_ABSENT`), so its resume and its fork without the setting play as
  it did.
  A forked `learning_rate` takes effect from the fork's first Adam step: the optimiser's
  restored state holds the source's rate, but every step's rate is set from the LearnConfig
  before the step (`bnb.learn.config.learning_rate`, warm-up and decay counted from the source
  stage's start). The decay and its floor are not fork fields: a decay's plan is the source stage's
  (`decay_updates`), so a changed one would not start at the fork. With the schedule-free
  optimiser the averaging weight keeps the largest rate seen so far, the source's included.
- Cool-down from a checkpoint (`learning_rate_cooldown` "off" | "linear" | "cosine",
  `learning_rate_cooldown_floor`, default 0.1; both fork fields): a factor on top of the
  warm-up and decay, 1 before its window, falling to the floor at the window's last Adam step and
  staying there. The window (`Stage.cooldown_updates`, saved in every checkpoint as
  `cooldown_updates`) is a fresh stage's whole plan, or, for a `--fork` whose `--settings` name
  `learning_rate_cooldown`, from the checkpoint's update to the fork's `--updates` (naming it
  again in a later fork restarts the window there; "off" removes it). A resume keeps the window;
  an extension past it runs at the floor (with a warning, as the decay's). The start value is
  the rate the schedule gives at the fork: the source's, or the fork's `learning_rate` when the
  settings also give one. So a cool-down can branch off any checkpoint of a long constant run:
  `--fork RUN/checkpoints/rl_N.pt --out NEW --updates M --settings F` with F
  `{"learn": {"learning_rate_cooldown": "linear", "learning_rate_cooldown_floor": 0.1}}`.
  The decay stays a non-fork field: its plan is the source stage's.
- A fork of a stage-all run's last BC checkpoint (`checkpoints/bc_<steps>.pt` at the BC plan's
  end) finds the BC stage done, hands its EMA to RL and starts RL with the BC's generator
  states, exactly as the run's own RL stage began (test_train.py); with `--settings` it starts
  that RL stage under the forked fields (the 2026-12-14 learning-rate sweep). `--stage rl
  --start bc.pt` gives the same hand-off weights but reseeds the generators (other deals).
- Run codes: `learn.lopsided_spread` is in the state only with `lopsided_splits` set
  (`bnb.runcodes.settings.GATES`), baseline 0.0: runs without the league keep their numbers
  whatever the default, and B16DR24D / B16CR24C (no value) mean 0.0. The tag is
  `+lopsided_spread=0.25`; `lopsided_ratio_maximum` has none (the +lop rungs show it).
- Tests: `tests/test_lopsided.py` (the rungs' rules, the deal blocks, redeal by handicap, the
  controller's direction and range, the state round trip and the fork's start; the wide rungs,
  the spread's mean, width and clips, spread 0 as the plain interpolation, the wide deal pool's
  fixed shapes, a fork onto added rungs and a CPU smoke fork into the wide spread league).

## Options (llm-options-46, each off by default)

Tested on the CPU only (the quick tier); none has been run on a GPU, compiled, or in a
training run, and the compile tripwire has not been run on them.

- **Learning-rate decay** (`LearnConfig.learning_rate_decay`, `--learning-rate-decay`):
  "constant" (the default), "cosine" or "linear". After the warm-up the rate falls from
  `learning_rate` to `learning_rate_floor` x `learning_rate` (0) at the stage's last Adam step;
  `update` takes the stage's Adam steps as `total_steps` (bnb.train: the stage's planned
  updates x epochs x minibatches at the stage's start; review 2026-11-30: `--resume --updates N`
  keeps that plan, so the rate never rises again, and an extension past it runs at the floor,
  with a warning). Each stage
  has its own fall, as its own warm-up.
- **Schedule-free AdamW** (`LearnConfig.optimiser` "schedule_free_adamw", `--optimiser`;
  `schedule_free.py`; Defazio et al. 2024, "The Road Less Scheduled"): AdamW on a base
  sequence z, the gradient taken at y = (1 - momentum) z + momentum x, x the running average
  of z weighted by the squared largest learning rate so far. `update` puts the policy on y
  for its steps and back on x at its end, and bnb.train puts it on y for the rollout too
  (review 2026-11-30, C10: the convention y for gradients and for acting, x for evaluation),
  so the behaviour log-probs are those of the point the first gradient is taken at and the
  first minibatch's ratio is 1 (`test_schedule_free.py`); the EMA and uniform averages (now
  averages of x), the league's snapshots, the checkpoints and evaluation hold x; z, x and Adam's
  second moment are the optimiser's state (three copies of the weights against Adam's two),
  saved in the checkpoint's optimiser state, and a resume is exact (`test_train.py`).
  `policy/kl_first` is 0 to rounding (before 2026-11-30 the rollout acted with x, and it read
  the x-to-y gap). y is a function of z and x, which change only at a step, so the rollout's
  y is the update's starting y exactly. Settings: `schedule_free_momentum` 0.9, `weight_decay` 0
  (decoupled, applied at y; this optimiser only), Adam's second-moment decay 0.999, the same
  epsilon, clip, warm-up and learning rate (the decay above applies to it too). A non-finite
  step is skipped through `found_inf` as with fused Adam, but read on the host (one host
  read per Adam step; fused Adam has none).
- **Next-state horizons** (`ModelConfig.next_state_horizons`, `--next-state-horizons 1 4 16
  32`; src/bnb/model/NOTES.md "Next-state horizons"): the next-state head predicts the change
  from tick t to tick t + h for every listed h. The rollout makes the longer horizons'
  targets as it collects (`rollout.HorizonTargets`): `advance` also returns each ship's motion
  before and after the step and whether it is alive and visible to the seat after it; the
  target of tick t at horizon h is known at tick t + h - 1 and is stored on that tick, 5
  float16 columns per longer horizon appended to the `next_state` record, with its rows in a
  new resident record `horizon_valid` (T, S, N, longer horizons). The loss moves them back to
  tick t (`rollout.next_state_targets`, a roll over the view's ticks). A row is valid when
  the seat observed the ship at t, the ship is alive and visible to the seat after tick
  t + h - 1, and no episode of the seat ended on ticks t to t + h - 1; a horizon that passes
  the segment's end has no target (the last h - 1 ticks of a 512-tick segment: 6% of the rows
  at h = 32). The loss: each horizon is nats per column over its own valid rows (its own
  count, `RolloutStore.counts` columns 4 on); the one-tick horizon keeps the full
  `next_state_coefficient` and the longer horizons' mean weighs
  `next_state_horizon_coefficient` (0.02, provisional; review 2026-11-30, C9: the earlier mean
  over all horizons gave the one-tick loss 1/H of the coefficient), so horizons (1,) is the
  single-horizon term (`training.next_state_loss_weights`). The `next_state` measure is the
  one-tick horizon's nats per column (without a one-tick horizon, the horizons' mean). Measures: `heads/next_state/<column>` for one tick as
  before, `<column>_<h>` for the
  others, the same names in the gradient decomposition (`next_state_<column>_<h>`) and the
  diagnostics pass (`heads/next_state/error/<column>_<h>_<unit>`).
- **Attention scaled by the key count** (`ModelConfig.attention_scales_with_keys`,
  `--attention-scales-with-keys`): src/bnb/model/NOTES.md.

The two model options are a fresh model's: a resumed or `--start`ed run keeps its
checkpoint's ModelConfig. With every option off the checkpoints, the store and the metric
names are unchanged; the one-tick loss is the same arithmetic.

## Numbers (laptop RTX 4070, performance profile, 2,048 x 4 x 128, compiled, bf16, the default game)

- Speed 57 (2026-11-30, branch speed-57, rented RTX 5060 Ti 16 GB, other GPUs of the box
  busy; the real trainer at 2,048 x 1 x 512, league filled, micro-batches of 2 views, second
  update): the loss loop was host-bound, 6,144 micro-batches an update at 21.8 ms each against
  12.9 ms of kernels (651 kernels each). CUDA graphs on the loss (`loss_cuda_graphs`): RL
  6,851 -> 11,409 steps/s (learn 139.4 -> 78.2 s, collect 13.5 s), BC 7,099 -> 11,765 (learn
  136.8 -> 78.2 s, collect 10.7 s); the first update's metrics equal, the second's
  within the baseline's own run-to-run spread. With graphs the loop is GPU-bound (12.92 ms
  wall, 12.69 ms of kernels per micro-batch). Micro-batch views with graphs: 1: 85.0 s, 2:
  78.2, 4: 80.5, 8: 84.4 (8 without graphs: 84.5): 2 stays the fastest. `policy_step_chunks` 1: collect
  14.07 s against 13.50 s at 6. The collect tick is GPU-bound (26 ms, 25 ms of kernels).

- Teacher 6 (2026-11-28, `docs/rewrite/sections/teacher-6-progress.md`, the real trainer, 3
  updates): the store 3,345.5 -> 2,601.5 MiB with the teacher (its record 1,008.1 -> 264.0
  MiB), 2,337.4 MiB once the term is off; RL collect segment with the teacher off 3.07 ->
  2.71 s (-2.8 ms a tick, -1.4 s an update); BC speed unchanged; the BC losses equal to the
  shown digits; the teacher's BC cross-entropy from the compact record equals the joint
  record's to 1.2e-7 relative.

- Speed 5 (2026-11-28, `docs/rewrite/sections/speed-5-progress.md`; core 2b7bc58e against
  the branch, quiet machine): micro-batches 64 -> 8 views, a whole BC update on the real
  trainer 124.8 -> 107.4 s (16: 111.2), peak 5.1 -> 1.3 GiB, the BC loop 7,605 -> 8,711
  steps/s; the live policy in 6 seat chunks, BC tick 25.34 -> 20.87 ms, RL tick (EMA, 2 slot
  calls) 27.70 -> 23.22 ms, cold first segment +2 s. The real trainer, 3 updates: BC 7,605 -> 8,933 / 8,747
  steps/s, RL (fresh weights) 7,545 -> 8,678 / 8,786, peak 5.2 -> 1.2 GiB. Both are per-GPU settings
  (`micro_batch_views`, `policy_step_chunks`): re-measure on the 5090 (larger L2, the host's
  ~6 ms per micro-batch binding sooner).
- Loop speed (2026-11-27, before the two-level league): BC 8,255 steps/s, 127.0 s per update
  (collect plus update); the update alone 114.5 s (149.1 ms per micro-batch), peak allocated
  4.74 GiB.
- Geometry heads (2026-11-28 ~04:56, quiet machine, `docs/rewrite/sections/heads-8c/cost.py`):
  the compiled update per micro-batch of 64 views x 128 ticks, 4v4: off 150.2 ms, K = 4 162.1
  (+8%), K = 8 165.4 (+10%), every pair (28 + 80) 193.1 (+29%); peak allocated 4.24 / 4.57 /
  4.59 / 5.38 GiB; most of K = 8's cost is fixed (per-ship projections, targets, edge column).
- League side, two levels (2026-11-27, back to back with the one-level league): the RL tick
  27.9 ms with no snapshot (EMA, 2 x 107 rows; one-level 24.1, no network), 28.6 ms with 1
  (26.4), 33.1 ms with 12 (32.5); the BC tick 25.5 ms (24.2: the per-row scripted parameters,
  1.3 ms). Share tracking and the smoke run: docs/rewrite/sections/league-pool/.
- Compile (baseline reset 2026-11-28 ~09:48 on `teacher-6`: 6 graphs, act 555 traced
  operations and scripted_actions 5,258 (the scripted call out of act, traced once for both
  of its calls), advance 3,306, minibatch_loss 1,645, slot_actions 720, merge_league 27; cold
  164.7 s, still over the 150 s budget, budget kept). The bisect (teacher-6-progress.md):
  the scripted-delay merge (8b) adds about 9.5 s of act's backend, the geometry heads (8c)
  about 13.6 s of the loss's; either alone measured 139-152 s, the spread between runs about
  10 s. Before: (baseline reset 2026-11-28 ~07:50 on `speed-5`, `compile_baseline.json`): 5 graphs
  (act 5,788 traced operations, advance 3,307, minibatch_loss 1,627, slot_actions 720,
  merge_league 28), cold 164.3 s, **over the 150 s budget** (budget kept; for the author). Core
  before speed 5 (2b7bc58e) already failed the old baseline (05:05, act 4,613, cold 141.6 s):
  act 6,325 operations, cold 160.3 s (measured 07:34; the scripted-delay merge reached src/bnb/
  after that baseline, the likely cause, not bisected); the seat chunks then cut act's
  operations (the step traced once) and add about 3-4 s of cold compile. The
  compile tripwire (`compile_check.py`) fails on any graph break, new graph, recompile, or a
  function's traced operations over 10% above its baseline (`docs/rewrite/scoreboard.md`
  "Compile time"). Run it at the end of every step:

      PYTHONPATH=src python toolbox/benchmarks/compile_check.py

- The inductor and triton caches default to ~/.cache/bnb-inductor (bnb.contract, when
  TORCHINDUCTOR_CACHE_DIR is unset): /tmp is wiped at reboot, and a warm cache skips most of the
  cold compile.

## Team sizes and the memory probe (2026-11-30)

- `--team-size N` sets `team_size_minimum` and `team_size_maximum`: every deal is NvN, the
  state has 2N slots, and the rollout, the store, the scripted teacher, the league and the
  update take their sizes from it (nothing else is sized for 4v4; the smoke run at 16 and 64
  and real updates at both run, below). Not changed by the team size, for the author: the
  arena (4,200 m for 128 ships as for 8), the value supports (measured at 1v1, 4v4 and 16v16)
  and the update's size in environment ticks (an update of 1,048,576 ticks is 16 times the
  ship-ticks at 64v64 that it is at 4v4).
- `--auto-size` (`bnb.learn.autosize`): the logical batch stays (`--envs` x
  `--segments-per-update` x segment_ticks environment ticks an update, the same views, the
  same `minibatches`), so no hyperparameter moves. The probe picks E = envs / 2^k environments
  at once with 2^k times the segments, and the largest `micro_batch_views` up to the
  configured one, so that the predicted peak (the store on the device, plus the larger of the
  collect's peak at E and the update's at the micro-batch) is within `--memory-fraction`
  (0.8) of the device's free memory. Measured, not modelled: a few ticks of the real collect
  at 16 and 32 environments, a line to the largest E within the budget, a measurement at that
  E; one real update per micro-batch size on a segment of the real length. Eager and
  allocated bytes, so the fraction leaves room for the compiled graphs and fragmentation.
  The layout is kept in the checkpoint (LearnConfig and plan): a resume does not probe.
  What differs from the unsplit update: with 2^k times the segments each game runs 2^k times
  further inside one update on weights as old, and the league's slots hold fewer rows.
  A store too large for the host's pinned memory, or no layout within the budget, is an
  error naming the sizes (a smaller logical batch is the author's choice, never made here).
- Measured (2026-11-30, a 4-core cloud CPU box with 15 GiB, eager, `--device cpu
  --no-compile --diagnostics-every 0`, BC; no GPU there, so no GPU peak or GPU steps per
  second yet: the trainer prints both on every update's line, `peak_allocated_gib` and
  `steps_per_second`): 16v16, 8 environments (4,096 ticks an
  update, 12 views, micro-batches of 2), 3 updates: 19 steps/s (collect 69-70 s, update
  144-147 s), peak resident 7.24 GiB, BC KL 2.69 / 2.64 / 2.55. 64v64, 4 environments (2,048
  ticks, 6 views, micro-batches of 1), 2 updates: 6 steps/s (collect 106-109 s, update
  250-262 s), peak resident 10.64 GiB, BC KL 2.86 / 2.83. In ship-ticks a second: 608 and
  768.

## Packed games (queue items Q1/Q2, 2026-12-08; off by default)

`LearnConfig.size_mix` (pairs of team size and row weight, equal teams, the largest size
`team_size_maximum`) and `LearnConfig.packing` ("off", "fixed_row", "row_per_size"; both
class "both" in the run-code settings map, baseline `[]` and "off"). A row is one network
row of N = 2 x team_size_maximum ship slots.

- **Without packing** a size mix draws each environment's size by the weights at every deal
  (`rollout.draw_team_sizes`); the slots past it stay empty, as with the range.
- **With packing** (`src/bnb/learn/packing.py`) each size is its own batch of games (a *part*:
  its own state, deals, scripted agent, league games and re-deals, the rollout's functions at
  the part's sizes, `part_config`). Its environments come in groups of g = team_size_maximum
  / size games, one learner row per group and one more per self-play group (the other team).
  Before the live policy's forward the seats are gathered into the packed rows
  (`packed_act`: `slot_rows`, `packed_observation`, `game_rows`), after it the actions,
  log-probabilities and values are split back per seat (each part's Decision); the records go
  to the store in the packed rows (`packed_records`). `--envs` counts environment groups
  (network rows of learner seats): 2,048 groups at 1:1:2 of 1v1/2v2/4v4 are 512 x 4 1v1 games,
  512 x 2 2v2 games and 1,024 4v4 games, 4,096 games, every slot occupied. Agent steps are
  environment steps x `packing.ships_per_environment` (exact: 4 at that mix, 32 ships per 8
  games' ticks; without a mix 2 x team_size_maximum as before).
- **Each game its own subset of the row's fields** (author's decision 2026-12-08, replacing
  "a group keeps its map for the run"): a row keeps F = field_count slots (no extra rows),
  and each of its games uses a subset of them by whole point-symmetric pairs (and the centre
  slot for an odd count), its count drawn as `draw_fields` draws counts (uniform
  field_count_minimum..field_count), the pairs chosen uniformly (`game.core.pair_subsets`;
  `field_pool`, every slot drawn; `parked_fields`). A game's own state parks the slots outside
  its subset, so its physics and sight never see them; a slot several games use holds the same
  field in each. Every game is point-symmetric about the row's arena centre (it uses whole
  pairs of a symmetric pool).
- **Re-deals stay per game and immediate**: a finished game is dealt on the tick it ends
  (`rollout.grouped_deal`, inside the part's advance, drawn every tick for static shapes;
  `NextEpisodes.group_games`, no pre-dealt state): first the row's field pairs no live game
  uses are redrawn (`game.core.regroup_fields`: new position, radius, band and level by
  `draw_fields`' distributions), then the game draws a fresh subset of the row's pairs. Fields
  a live game uses never change mid-game, and no game waits for the rest of its row. The
  start (`start_part`) deals each group from one pool the same way. The largest size (g = 1)
  deals a fresh map per game as before (`draw_next_episodes`).
- **One frame a row (unchanged)**: a row's games share the learner team and the position
  offset (one observation frame a row): they are drawn per group at the start and a re-dealt
  game keeps its row's.
- **Attention**: the packed observation holds the row's F field slots once (each slot as a
  game using it sees it, `packed_observation`) and a field mask per game, (rows, G, F); a
  ship attends only its own game's field slots, and with game_token "cross" the map memory
  holds one cross game-token row per game (G rows, then the F field slots), each a key only
  for its own game's ships (`Policy._forward`'s block-diagonal mask). A packed call given a
  row-wide (..., F) field mask raises.
- **League opponents are not packed**: each part's league games play their member's network
  at the part's size (rows of 2 x size slots) through `pool.PartLeague`, a view of the league
  with the part's capacities (`League.prepare_parts`), so every game draws its own member
  (PFSP unchanged). Only the live policy's rows are packed.
- **Storage and losses per game**: `done` is per slot (T, V + 1, N), its game's;
  `reset`, the globals and the field mask are per game token (T, V + 1, G, ...); the deal
  row is the row's first seat's (its games share the offset). A packed run's store keeps the
  fields per tick (`RolloutStore.observation_names`: a row's fields change within a segment
  when a re-deal redraws unused pairs) and its deal table only the position offset
  (`packing.packed_table`): +208 bytes per row-tick at F = 13, G = 4 (field 52, field_pos
  104, mask 52), about +16% of the per-tick records (a CPU collect, carry excluded). GAE takes the per-slot `done`
  (`returns.generalised_advantages`), a fallen ship's team value is its own game's living
  ships' mean (`fallen_team_values`' `slot_game`), the teacher's record is the row's own
  ships in slot order (`packed_teacher`, as the loss's `own_slots` reads it). The store adds
  `Packing` to every micro-batch.
- **Layouts**: "fixed_row" every row G = team_size_maximum / smallest size game tokens (one
  shape: one compiled act and one loss graph); "row_per_size" each part's rows only their
  own g game tokens in the forward (one act call per part inside the act graph, and one loss
  and values graph per g, `compiled.PerShape`); its micro-batches each hold one part's views
  (`RolloutStore.batch_index`, `chain_index`) and are cut to g tokens (`RolloutStore._packed`).
- **Compiled**: the packed act is one static graph; each part's advance, scripted call and
  league networks one static graph per part's sizes (`compiled.PerShape`).
- **Rejected, with an error**: the privileged, state and opponent-win-rate critics (`Policy._check_packing`), the lopsided
  league, a data-parallel run, `--auto-size`, a size that does not divide team_size_maximum,
  and environment groups that do not split into whole groups by the weights
  (`config.check_size_mix`, `packing.packed_layout`, bnb.train).
- **Supported**: every game_token mode: "full", "register", "cross" (default; one map
  memory row per game) and "none" (a game with no living ship and no field in use keys its own
  ship slots); `globals_in_ships`, no temporal sublayer, GRU, body frame, key-count scaling,
  longer next-state horizons.
- **The Q2 recipe** as settings: `{"learn": {"team_size_minimum": 1, "team_size_maximum": 4,
  "size_mix": [[1, 1], [2, 1], [4, 2]], "packing": "fixed_row"}, "model": {"game_token":
  "cross"}}` (or "row_per_size"), BC and RL from scratch ("cross" is the default).
- **Bench**: `data/queue/jobs/015-packing-bench.sh` (plain 4v4, padded 1:1:2, packed
  fixed_row and row_per_size: real agent steps/s collecting and learning, peak memory) writes
  `data/queue/packing-bench.md`.

Tests: `src/bnb/model/tests/test_packing.py` (packed 1v1 and 2v2 rows, each game its own field
subset, equal the unpacked games given the same subset for every output, the carry and the
gradients within rounding, across the model options including "cross" and "none", resets at
different ticks, a row of fewer game tokens, no attention between a row's games, to another
game's token or to fields outside a game's subset, a row-wide field mask and the critics
rejected) and `src/bnb/learn/tests/test_packing.py` (the layout, agent steps, the mix checks,
the unpacked mix's draws, a group's games on subsets of one pool with one learner team and
offset, subsets by symmetric pairs with counts from minimum to maximum, unused pairs redrawn
and used ones kept at a re-deal with a fresh subset for the re-dealt game, a finished game
dealt at once with the others untouched, the packed observation's fields and masks, the
gather/split round trip, the teacher's row order, per-slot GAE and per-game team values
equal to per-game, a two-segment collect's static shapes and the micro-batches of both
layouts, the CPU smoke run of both layouts with game_token "full" and "cross"; slow:
compiled collect and update for both layouts).

## Horizon event heads (branch `feat/horizon-event-heads`, 2026-12-12; off by default)

The learner's side of src/bnb/model/NOTES.md "Horizon event heads": the targets, rows, counts,
loss terms and measures of the five `ModelConfig` options (`angle_column`,
`enemy_action_head`, `horizon_fate`, `horizon_incoming`, `horizon_shield`). With every
option off the rollout's records, the store, the counts, the loss, the metric names and the
checkpoints are as before. Tested on the CPU only (the quick tier, the smoke run with every
option on, unpacked and packed): not run on a GPU, compiled, on several GPUs or in a
training run, and the compile tripwire has not been run on them.

**The record.** `next_state` (float16 in the store) per ship row, L the longer horizons, C
the motion columns (`ModelConfig.motion_columns`: the `next_state_columns` field, 5, and the
angle with `angle_column`, 6; the switch does not change the field):

| Columns | Count | When |
|---|---|---|
| the one-tick next-state columns | C | always |
| the step's bullet damage, collision damage, seen label | 3 | always |
| the joint action the ship chose on the tick | 1 | `enemy_action_head` |
| each longer horizon's next-state columns | C x L | a longer horizon |
| per longer horizon: the shield's change | 1 x L | `horizon_shield` |
| per longer horizon: the fate class, the incoming class, the window's damage | 3 x L | `horizon_fate` or `horizon_incoming` |

`ModelConfig.next_state_step_record_size` is the first three rows' width,
`horizon_extra_start` where the last two begin (`horizon_extra_columns` names them, horizon
by horizon), `next_state_record_size` the whole. Every reader goes through
`bnb.model.policy`'s `incoming_targets`, `seen_targets`, `enemy_action_targets` and
`horizon_extras` and `rollout`'s `next_state_targets` and `horizon_extra_targets`; none
indexes from the record's end. At horizons (1, 4, 16, 32): 23 columns without the options,
40 with all of them.

**The targets** (`rollout.HorizonTargets`, per tick on the host as the horizons' columns
already were; packed runs keep one per part). `advance` also returns, with an event head,
the ships alive after the step and the seat's own rows. A target of tick t at horizon h is
recorded on tick t + h - 1 and moved back by the loss (`horizon_extra_targets`, the roll
`next_state_targets` uses). The events come from running sums per ship (float64, so a
window's difference is exact): steps with a real bullet's damage, steps with a collision's,
and the damage of both; the window's class is "collision" with any collision step, else
"bullet" with any bullet step. The fate reads the ships alive after the window's last step,
the seat's sight of an enemy after it (the one the motion rows use) and, for an own ship,
that step's seen label.

**Rows.** The angle column and the shield keep the motion rule (`next_valid`,
`horizon_valid`: observed at t, alive and visible to the seat at the end, no episode end on
ticks t to t + h - 1, inside the segment). The events have their own rows, a new resident
record `event_valid` (T, S, N, 2 L; bool; the first L each horizon's event rows, the last L
those of them that are the seat's own ships; a slot record under packing): the seat observed
the ship at t, no episode of the seat ended on ticks t to t + h - 2, and tick t + h - 1 is in
the segment. So a ship that dies or leaves the view inside the window has an event row and no
motion row. The window may end on the episode's last tick, and never passes it: the last
step is a real step (the one-tick incoming-hit and seen heads train on it, and a kill that
ends the game is a death), while the motion columns still drop it (their target would read
the state after the redeal). The enemy-action label is one-tick: its rows are the observed rows
that are not the seat's own (the visible living enemies), no later tick needed. The label
is the action the enemy chooses ("locks in") on tick t: the same moment and the same thing
the policy head chooses for the seat's own ships on that tick.

**Counts.** `RolloutStore.counts` appends `event_valid`'s sums after the horizons': columns
4 to 4 + L the horizons' motion rows, 4 + L to 4 + 2 L the event rows, 4 + 2 L to 4 + 3 L the
own-ship event rows (the fate's per-kind measures). `parallel` sums the counts over the
ranks whatever their width. The enemy rows' count is the observed tokens less the own ones.

**The loss.** The rule: everything that predicts future state is inside the next-state
budget, and only the enemy's action, which is not future state, has a weight of its own.
With L the number of longer horizons and C the number of motion columns
(`ModelConfig.motion_columns`):

    next-state term = next_state_coefficient x n(1)
                      + sum over longer h of (next_state_horizon_coefficient / L) x n(h)
    n(1) = (1 / C) x sum over motion columns c of nats(c, 1)
    n(h) = (1 / K) x (sum over motion columns c of nats(c, h)
                      + shield(h) + fate(h) + incoming(h) + damage(h)),  K = C + the heads on
    loss = (the terms before them) + next-state term
           + enemy_action_coefficient x enemy_action

Each summand of n(h) is already a mean over its own rows: nats(c, h) and shield(h) over
the horizon's motion rows (`horizon_valid`), fate(h) (each row on its kind's logits) and
incoming(h) over its event rows, damage(h) the HL-Gauss nats summed over the struck rows
and divided by the event rows (as the one-tick damage is per observed row). A head that is
off is not in the sum or in K (`training.HORIZON_COLUMNS`: shield, fate, incoming, damage;
`horizon_incoming` turns on both incoming and damage). So turning a head on moves weight
inside the horizon's budget, each of its K columns weighing 1 / K of
`next_state_horizon_coefficient` / L, and the whole next-state weight does not change: what
the angle column does at every horizon (C 5 to 6). With everything on, K = 10, so a longer
horizon's five original motion columns weigh 5/10 of what they did. The one-tick horizon
has no head column; the one-tick hit, incoming, damage and seen terms keep their own
coefficients as before (core-decisions.md has the open question). With every option off
the arithmetic is as before, operation for operation (`training.minibatch_loss` takes the old
expression when a horizon has no extra column), and the loss is bitwise the same.

`enemy_action`: nats per visible enemy row of the 42-way head against the action that
enemy chose on the tick, times `enemy_action_coefficient` (0.02; PROVISIONAL, unmeasured:
no run stands behind it; ln 42 = 3.74 nats at the start, a next-state column's scale). It
is the only provisional weight of the branch, and the only `LearnConfig` field it adds.

**Measures.** Each head's nats by its name on the update line and in the logs
(`training.OPTIONAL_MEASURES`: `enemy_action`, and `fate`, `horizon_incoming`,
`horizon_damage`, `horizon_shield`, each the longer horizons' mean of its column, before any
weight). In the gradient decomposition the enemy action is a top-level term
(`gradient/share/<scope>/enemy_action`) and the horizon heads are parts of `next_state`,
one per longer horizon beside its motion columns: `next_state_shield_<h>`,
`next_state_fate_<h>`, `next_state_incoming_<h>`, `next_state_damage_<h>`, each its
column's share of the weighted horizon term (the parts sum to the loss). Against a baseline:
`heads/enemy_action/accuracy` and `uniform_nats` (ln 42); `heads/fate/<kind>_<h>/nats`
against `base_rate_nats` (the measured 4v4 shares as a constant predictor: the head's
initial bias), `predicted_<class>` against `realised_<class>` for out_of_sight and dead,
per kind over that kind's rows; `heads/horizon_incoming/<h>/` the same for bullet and
collision; `heads/horizon_damage/<h>/nats` and `heads/horizon_shield/<h>/nats` against
`prior_nats` (the recorded marginal as a constant predictor; uniform where there is none);
`heads/next_state/angle` and `angle_<h>` with the other columns. The diagnostics pass adds
`heads/horizon_damage/error/damage_<h>_points` against `baseline/...` (the struck rows' mean)
and `heads/horizon_shield/error/shield_<h>_points` against a zero change, and the angle's
error with the next-state columns'. No W&B panel shows them (`wandb_views.py` is unchanged:
its panels are checked against a default run's series).

**Starting from a checkpoint.** `enemy_action_head`, `horizon_fate`, `horizon_incoming` and
`horizon_shield` may change from `--start` (bnb.train `START_MODEL_FIELDS`: the group is
fresh whenever its heads change; the horizon heads need a checkpoint that has the longer
horizons). `angle_column` and `next_state_horizons` are a fresh model's. `--resume` keeps
its checkpoint's model. An arm with everything on, against a control with the same
horizons:

    {"model": {"next_state_horizons": [1, 4, 16, 32], "angle_column": true,
               "enemy_action_head": true, "horizon_fate": true,
               "horizon_incoming": true, "horizon_shield": true}}

Cost: 0.32M parameters (13%) on the heads, 17 float16 columns more per ship row in the
store at these horizons (23 to 40) and 6 bool columns of `event_valid` on the device.
Measured 2026-12-13 on the laptop's RTX 4070 (performance profile; 2048 environments x 512
ticks, bf16, CUDA graphs, steady updates; agent steps per second): the default model (B16's
settings) BC 76.1k, RL 73.5k; with horizons (1, 4, 16, 32) alone BC 70.7k (-7%); with them
and every option on BC 61.3k, RL 59.5k (-19%). Nearly all of it is the learn step (collect
+0.7 to 0.9 s of ~12 to 16 s an update). A profile of the compiled update (64 environments)
finds no hotspot: the extra time is the heads' own work, spread over their first
projections, norms and gelus (5 heads x `head_hidden` 256 features per token, ten times the
trunk's width), their output layers (widths 93, 189, 42, 18 and 9 take unaligned GEMM
kernels) and the log-softmaxes. A narrower hidden layer for this group would be the lever
(a model choice, not made). Peak allocated memory in RL 1.74 to 2.89 GiB.

Tests: `test_horizon_events.py`.

## Gradient decomposition (item 11, 2026-11-28)

`bnb.learn.gradients`, ported from v2 (v2-final:src/bnb/learn/gradients.py), on by default at N = 16:
`LearnConfig.gradient_diagnostics_every` N > 0 (0 turns it off) (or `bnb.train --gradient-diagnostics-every N`)
runs it on updates 0, N, 2N, ... of each stage. On the update's first minibatch (the views of
its first Adam step), before that step, `minibatch_loss(..., parts=True)` runs eagerly (never
compiled: the training graphs are unchanged) and returns its weighted terms; each basic term's
gradient (coefficient applied, before the clip) is summed over two halves of the minibatch's
micro-batches. Terms: surrogate (0 in BC), the teacher cross-entropy (`bc` in BC, `teacher` in
RL), entropy (the bonus with its sign), value (and `value_<level>`), next_state (and
`next_state_<column>`), hit, incoming, damage, seen (until item 27 also pair and
`pair_<column>`, field, edge). Measures: norm and share
of the step (<g_t, g> / |g|^2, the top-level shares sum to 1) per scope (`model`, `trunk`),
pairwise trunk cosines, group agreement, coherent fraction between the halves, the next-state
columns' coherent shares, actor/critic share in the trunk. The trunk is the
`encoder` and the `blocks` (1,829,952 of the default model's 2,269,524 parameters); the heads,
auxiliary heads are outside it. The trainer prints a table line (trunk share,
norm, cosine with the policy term, coherent fraction) and a `gradients_json` line with every
measure. The pass draws nothing, leaves .grad alone, and the training's results are the same
with it on (tests). Cost: one eager forward per micro-batch of the minibatch and a backward per
non-zero term (about 15). First measurement:
docs/rewrite/sections/gradients-11-progress.md.

## Logging (item 22, 2026-11-29)

The review, the v2 cross-check and the costs: docs/rewrite/sections/logging-22.md. Beside the
loss terms (names kept), every update logs (all defaults on):

- `critic/`: per level `explained_variance` (1 - Var(G - V) / Var(G), V the values stored at
  collection, so out of sample; v2's), `value_bias`, `return_mean`, `return_std`,
  `calibration_error` and `calibration/<level>/{predicted,realised,share}_<bin>` (8 bins of V,
  equal in the support's bin space), `value_loss/<level>`, `advantage_mean_absolute`. From
  float64 sums in the target pass (eager, epoch 0); free.
- `policy/`: `entropy/{flight,fire}` (the 42-way joint's marginals), `fire_probability`,
  `fire_rate` (sampled), `usage/stick/<k>`, `usage/power/{coast,dive,climb}`,
  `log_ratio_mean_absolute`, `far_ratio_share` (|r - 1| > 2 clip), `kl_first` (the first
  minibatch before any step: the behaviour-learner mismatch).
- `bc/` (only while the teacher's record is read: BC, RL until the term is off):
  `kl/{flight,fire}`, `agreement/{fire,flight}` (fire above one half alike; flight top-1),
  `fire_probability/{teacher,student}`.
- `heads/`: `next_state/<column>` (nats per column), `hit/{predicted,
  realised}_{enemy,team}`, `incoming/{predicted,realised}_{bullet,collision}` and
  `incoming/base_rate_nats` (the log-loss of the measured class shares, the head's initial
  prediction, against the `incoming` loss; item 25), `seen/{predicted,realised,base_rate_nats}`
  (item 27). Loss terms `incoming`, `damage` and `seen`.
- `optimiser/`: `clip_share` (steps whose norm exceeded the clip), `gradient_norm_max`,
  `parameter_norm/<module>`, `update_ratio/<module>` (|w after - w before| / |w before| over
  the update; one copy of the weights).
- `game/` (the training games, summed in the advance graph each tick, read once per
  update): per ship-minute shots, bullet hits, collision hits, deaths; `hits_per_shot`,
  `tail_share` (bnb.eval.style's rear cone), `death_cause/{bullet,collision,zone}` (the
  largest part of the death tick's damage), `friendly_damage_share`, `length_seconds`,
  `draw_share`, `games_ended` per kind (self_play, league); the same for the league
  opponents' ships as `game/opponent/...`.
- `league/` (RL): per present member by label `win_rate`, `target_share` (PFSP), `games`,
  `slots` (network members' loaded slots), `dealt_share` (since the last update),
  `snapshot_steps`; `share_distance` (total variation between the dealt and target shares),
  `sampling_entropy`. The update's line and W&B also log `closing`, `draining` and
  `unhoused` (members without a slot).
- `perf/`: `update_seconds`, `collect_seconds` (CUDA events on a GPU, read after the
  update's own host read), `learn_seconds`, `peak_allocated_update_gib`, and from nvidia-smi
  between updates `gpu_temperature_c`, `gpu_clock_mhz`, `gpu_power_w`.

On a cadence (`LearnConfig.diagnostics_every`, 16; `--diagnostics-every`), the diagnostics pass
(`diagnostics.diagnose`: eager, no backward through the policy, the first `diagnostics_views`
(64) views of the update's first minibatch before its step): `heads/next_state/error/<column>_
<unit>` and `.../baseline/...` (mean |target|, the zero-change predictor), and the damage
head `heads/damage/{error,baseline}/damage_points` (the hit rows; the baseline their mean
damage). These are RATIO measures (numerator and denominator summed over the pass's
micro-batches, then divided), `representation/{effective_rank,dormant_share,activation_rms}/
block_<i>` (hooks on each block's last sublayer, live tokens, up to 4,096), and
`perf/diagnostics_seconds`. The trainer prints a `detail` line per update (DETAIL in
src/bnb/train.py), a `diagnostics_json` line on the cadence, and a WARNING when a level's
explained variance is below 0 from update 8 of a stage. The compiled loss and advance gain
reductions only (same graphs, static); the training's results are the same
(test_diagnostics.py).

## Live snapshots for post-hoc averaging (2026-12-16; off by default)

`LearnConfig.live_snapshots` writes the live state dict after every RL update to
`RUN/snapshots/live_<steps>.pt` (with `steps` and the update's index; ~8.9 MB each, ~0.85 GB
per 96 updates), so other averages than the trainer's EMA (0.95 per update) can be built
after the run and rated beside it. Training is unchanged: the write comes after the averages'
update, one blocking copy to the CPU per update, nothing in the compiled graphs; rank 0 only.
The league's snapshots are named by steps alone, so the files never enter the league, and a
fork does not copy them.

Switching it on: `--live-snapshots` on a fresh run, a `--fork` or a `--resume` (the
checkpoints' LearnConfig keeps it, so later resumes go on writing; `--no-live-snapshots`
stops it; the plan records the flag). It is also a `--settings` learn field and a
`FORK_FIELDS` one. The averages are built with `python -m bnb.tool.average_snapshots`
(`src/bnb/tool/NOTES.md`). `bnb.tool.hf_offload` keeps every `snapshots` file locally, these
included: delete them by hand once the averages are built and rated.

## Single critic (2026-12-16; off by default)

`LearnConfig.single_critic` replaces the per-level critic (one categorical value head per
rewarded level: the damage and kill halves, outcome) with one value head on the summed reward. It
ablates the reward decomposition of van Seijen et al. 2017's Hybrid Reward Architecture
(separate heads that share one discount, their advantages summed) against the usual single
critic on the weighted sum of the same rewards. Each tick's reward is the sum of the rewarded
levels' weighted rewards (`reward_weights`, the same as per level), so the objective, the
discount, lambda, the value coefficient and the advantage scaling are unchanged; the critic's
one level is `"total"` (`bnb.contract.SINGLE_CRITIC_LEVEL`): one return, one advantage, one
head of `value_bins`. With linear rewards and one discount the summed per-level returns equal
the summed return, so the two differ in what the critic must fit (one head against three
simpler ones) and in how its errors reach the advantage.

- Support: +-`single_critic_bound` (21) in return units, linear (`single_critic_knee` 0), in
  place of `value_low` / `value_high` / `value_knee` (`LearnConfig.value_range`). Measured as
  the per-level ranges were: returns-28's per-row Monte Carlo returns (data/returns-28,
  docs/rewrite/sections/returns-28.md section 1) summed at the weights: 0.1% / 99.9% 4v4
  -14.50 / 19.49, 1v1 +-14.89, 16v16 -13.94 / 20.07, rounded out to +-21 (clamped at most
  0.02%; the per-level bounds' sum would be +-25.1). Linear spreads the sum best (perplexity
  30.6 / 24.0 / 31.8 of 63 bins at 4v4 / 1v1 / 16v16; 20.2 / 14.3 / 23.6 at the kill's knee
  0.82; 12.9 / 9.2 / 15.3 at the hit's 0.067): the sum is the outcome's bimodal shape widened
  by the damage and kills. One bin is 0.75 return units.
- Fallen ships: the summed level is handled as team-wide (`LearnConfig.own_levels` 0), so a
  fallen row's value is its living team-mates' mean (`returns.fallen_team_values`). The per-
  level critic zeroes a fallen ship's own levels and fills only the outcome; one head cannot
  split them, and zero would drop the outcome from a dying ship's last target, so the fill
  over-counts the team-mates' own future damage and kills instead.
- The BC stage trains the critic too, so the switch changes BC: a run code class "both", and
  an arm needs its own BC. A per-level BC
  checkpoint cannot start a single-critic RL stage (the head's shape differs; `bnb.train`
  refuses it). The policy head and every other output are unchanged, so rating and the league
  load such a checkpoint as any other.
- Metrics: the critic's, range monitoring's and advantage share's measures under `total`
  (`critic/explained_variance/total`, `range_clamped_total`, `advantage_share_total` = 1).
  `bnb.wandb_views` lays out the default levels' panels.
- Turn it on for a fresh run: `--settings F` with `{"learn": {"single_critic": true}}`.

## Five reward levels and the aggression dial (author 2026-12-19)

**Five levels.** v2's damage and kill_death levels are each split into the half a team gains
and the half it pays, so the rewarded levels are damage_dealt, damage_taken, kill, death and
outcome (`bnb.contract.LEVEL_NAMES`, the objective levels between death and outcome when on),
each with its own return, advantage and value head (`ModelConfig.value_levels` 5). Every term
of the two old levels lands in exactly one half (`bnb.learn.rewards` docstring):

| Term (v2's event) | Half | Sign |
|---|---|---|
| damage applied to an enemy (by raw impact) | damage_dealt | + |
| charge-back when that enemy recharges | damage_dealt | - |
| the opposing team's friendly fire, paid to this team twice | damage_dealt | + |
| the opposing team's boundary damage, paid to this team | damage_dealt | + |
| its refunds: twice the recharge of friendly-fire damage, recharge of boundary damage | damage_dealt | - |
| damage the ship takes (hits and the boundary) | damage_taken | - |
| blame for damage the ship deals to a team-mate | damage_taken | - |
| the ship's own recharge | damage_taken | + |
| refund of the blame when the team-mate recharges | damage_taken | + |
| a dead enemy's share held by the ship (half the final hits, half the outstanding damage) | kill | + |
| the opposing team's boundary death, paid to this team | kill | + |
| twice the share of a kill of an opposing ship by its team-mate, paid to this team | kill | + |
| the ship's own death (combat or boundary) | death | -1 |
| the share the ship holds of a dead team-mate (blame) | death | - |
| win / loss on the last tick | outcome | +1 / -1 |

The halves pair across the teams: summed over a team's ships, its damage_dealt is the other
team's damage_taken with the sign flipped, and its kill the other team's death, every tick. The
weights keep each parent's (damage_dealt and damage_taken 2.74 per 100 points, kill and death
2.67, outcome 10), so the weighted sum of the halves is the old level's reward and the training
is the old one but for the critic's decomposition (three value heads become five; the
advantage is the same sum of per-level advantages). `test_rewards.py` checks the sum against
the old levels on real game ticks and the zero sum per pair.

Value supports of the halves: no measurement of the halves' returns exists; each half takes its
parent's support (damage_dealt and damage_taken +-5.1 with the knee 0.067, kill and death +-10
with the knee 0.82). The knee follows the event rule, which is the same for each half (one hit
of 8 points, one kill or death); the range keeps the parent's because a half's return is
one-signed but for refunds (dealt and kill mostly above 0, taken and death mostly below) and
its magnitude is the parent's net plus the other half's, which within one ship's discounted
future is of the parent's order (a ship rarely both deals and takes several kills' worth).
A one-signed half uses the half of its 63 bins on its side; the symlog knee keeps their
resolution where the mass is. The range monitoring (`range_clamped_<level>`,
`range_bins_<level>`, the warnings) runs per half as it ran per level and tells whether the
measured ends are passed; measure the halves' returns before the dial arms are compared on
calibration (bnb.train's CALIBRATED_TEAM_SIZE note).

**The aggression dial** (`LearnConfig.aggression_dial`, off by default: the first runs are an
ablation arm judged against the existing controls, an exception to the rule that features go
in on). Each ship plays with its own dial a > 0. Its levels' advantages are scaled before they
are summed (`training.mixed_advantages`, `rewards.aggression_scales`): damage_dealt and kill by
sqrt(a), damage_taken and death by 1 / sqrt(a), the outcome by 1. a = 1 is the five-level
training exactly. The rewards, returns and value targets stay unscaled (static targets for the
critic; the critic and the policy see ln a as an input, `ModelConfig.aggression_input`), so
breaking the zero sum costs the critic nothing: the dial only changes how the advantage weighs
the levels. Under `single_critic` (no levels to weigh later) the summed reward is scaled per
ship instead (`reward_step`'s `aggression`), so its value target depends on the dial.
`aggression_scales_rewards` (off by default) does the same with a critic per level: each
level's reward is scaled by its ship's dial in `reward_step`, so each critic learns the scaled
return (its target depends on a, which it reads as an input) and `mixed_advantages` leaves the
advantages as they are (`LearnConfig.rewards_scaled_by_aggression`: the switch or the single
critic). The scaled returns reach up to sqrt(a_max) times the unscaled ones; the value
supports keep their ranges, so watch the range monitoring.

- Weights per level (`aggression_mode` "levels", default "dial"): each ship draws one weight
  per level of `aggression_varied_levels` (default the five: damage_dealt, damage_taken, kill,
  death, outcome; without outcome the four own levels vary and the outcome stays at 1), by
  the same neutral share and team or ship rule, each ln w uniform in [ln
  `aggression_minimum`, ln `aggression_maximum`], then the ship's logs less their mean
  (geometric mean 1; so a single weight can reach past the range: with five levels and the
  range 0.5-2, ln w within +-(4/5) ln 4, w in [0.33, 3.0]). Each varied level's advantage (or
  reward, with `aggression_scales_rewards`) is multiplied by its weight, the others by 1
  (`rewards.aggression_scales`). The carry, deals and record hold (..., K) weights; the views
  K columns of ln w; the model `ModelConfig.aggression_level_inputs` K
  (`LearnConfig.aggression_model_fields`). `aggression/mean_log` logs the mean |ln w| over the
  levels in this mode (the mean ln w is 0 by construction). Neither the mode nor the varied
  levels may change by `--fork` (the model's input differs); an RL stage may `--start` from a
  dial run's BC checkpoint (its per-level encoder starts at zero).
- Draws, per deal (`rollout.draw_aggression`, drawn with each segment's deals after
  everything else, so the deals without the dial are unchanged): with probability
  `aggression_both_neutral_share` 0.25 every ship of the deal plays at 1; otherwise log-uniform
  in [`aggression_minimum` 0.5, `aggression_maximum` 2.0], one draw per team shared by its
  ships (`aggression_sampling` "team", the default) or one per ship ("ship"). A ship keeps its
  dial for the episode.
- Self-play: each team its own draws, both teams trained. League games: the live side and the
  league member's side each get their draws; a network member of this run is conditioned and
  reads its own ships' dials (the views carry them); scripted members ignore them.
- BC stage: every ship at 1 (`collect`'s and `start`'s `aggression_draws` False; ln 1 = 0 is
  fed), nothing drawn, so the dial's input gets no gradient in BC. `aggression_in_bc` (off by
  default) draws the dials in BC too, by the same rule; BC's policy targets (the scripted
  actions) do not depend on a, its value targets do with `aggression_scales_rewards`. Both
  switches need `aggression_dial`.
- The input: each own-team ship's ln a in one more Obs.ship column (`rollout.with_aggression`),
  0 on the other team's rows; the model reads it as one more own-team ship feature at the
  ship token's input, so team-mates see each other's dials through attention; the other
  team's tokens carry none (src/bnb/model/NOTES.md "Aggression dial input").
- The rollout keeps each row's dial (`Rollout.aggression`, (T, S, N) float32, the store's
  "aggression" record); the target pass mixes each row with its ship's own scales.
- Resume and fork: the dials live in `CollectCarry.aggression` (saved with the carry; the
  segment's deals are redrawn). A carry without them (a run without the dial) plays its
  current games at 1. A run's model must have the input exactly when the dial is on
  (bnb.train refuses otherwise); `--start` from a checkpoint without it gets a fresh zero one.
- Packed games (`packing`) are refused with the dial (not implemented).
- Logs per update: `reward/<level>` (each level's weighted reward per own row-tick, unscaled by
  the dial unless `aggression_scales_rewards`), `aggression/neutral_share` (the share of own row-ticks at a = 1; 1.0 in BC and
  with the dial off) and `aggression/mean_log` (their mean ln a).
- Evaluation: `net:...:aggression=A` plays every ship of the agent's team at A
  (src/bnb/eval/NOTES.md).

Tests: `tests/test_rewards.py` (every half by event; the pairs zero-sum with a ledger and with
unequal teams; the halves' sum equals the old two levels on real ticks; the scales; the single
critic's scaled sum) and `tests/test_aggression.py` (the draws' shares and range in both
samplings; BC draws nothing; each view carries only its own team's dials; a = 1 changes no
output; own-team tokens carry their ships' ln a and enemy tokens nothing; the mix; the rollout's record and the target pass with
it; the dial off records nothing).

## Tests

`test_autosize.py`: the layout from probes of known cost (a layout that fits is kept; less
memory gives fewer environments and as many more segments, nothing else changed, and no size
the line puts beyond the budget is tried; the largest micro-batch that fits; no layout is an
error), the real probes at smoke size, and `bnb.train --auto-size --team-size` end to end.

All run the real game, scripted agent and model at tiny sizes (`tests/setting.py`).
`test_recipe.py` (the teacher's compact record, its BC loss equal to the whole joint record's
within float16 rounding, the scripted calls without the teacher and the weight-0 update, soft cross-entropy, BC ignores the advantages, the teacher
term's decay and gate, averages, checkpoints, optimiser, warm-up, KL monitor, advantage shares),
`test_train.py` (BC then RL, checkpoints, an exact resume with the league's slots and routes,
SIGTERM in a subprocess: the update finished, a checkpoint, exit 0, the resume equal to a run
that never stopped, a second signal exits at once; W&B offline keeps one run id through a resume),
`test_league.py` (level 2's member draws by share within capacity and the routes, PFSP,
level 1's slots by share, a new snapshot dealt games on its first ticks and its share within
one longest game, dealt shares converging to the targets, surplus slots closing, shapes
static as members join and leave, drain, personas per row, routing, state round trip,
schedule and retention), `test_learn.py` (also the chunked live-policy step equals one call, the critic's
support built once), `test_hit_head.py`, `test_observed_rows.py` (the trained rows are the
visible ships in a fogged rollout, the seen label),
`test_schedule_free.py` (the three sequences against the paper's recurrences written out,
the weights inside and outside an update, the skipped step, the state a resume needs, a BC
update that learns), `test_horizons.py` (each horizon's targets and rows against the recorded
game with and without fog, across episode ends and the segment's end; the store's counts; the
coefficient split evenly; every horizon measured and trained; a horizon longer than the
segment; streamed equal to unstreamed), `test_horizon_events.py` (the optional heads: a
hand-built run with a death, a ship leaving the view, a bullet then a collision and an
episode end, by horizon; the events, the enemy-action label under the one-tick delay and
the counts against the recorded game; each term at its own coefficient and reaching its
head; a fresh head at its base rate; an update with every option, unpacked and packed;
nothing recorded or measured with the options off; the heads from `--start`), `test_recipe.py` also the two decays; `test_train.py`'s
exact resume also with every option on,
`test_rewards.py` (also the single critic's reward is the levels' weighted sum), `test_store.py`, `test_privileged_critic.py` (off: no record built or
stored; on: the record and the values it gave, float32 in the store, chunks, every pass of the
update, stop-gradient in the decomposition, a fresh encoder collects what the fogged critic
does; slow: the compiled path), `test_state_critic.py` (the stored record gives back the
rollout's values, with and without the trunk features; the update trains the critic and the
value term's trunk gradient is 0; a record of no or another critic raises; slow: the compiled
path), `test_opponent_win_rate_critic.py` (off: nothing collected;
on: self-play seats 0.5 and league seats their member's rate, read once per segment, the
values the rollout stored recomputed from the stored rates, float32 per view in the store, the
loss's value term alone reads it, an update trains the encoder, a fresh encoder collects what
the plain critic does; slow: the compiled path), `test_diagnostics.py` (explained variance and calibration
on constructed data, decoding against known targets, factor and teacher measures,
representation, game sums against the rollout's own rows, league per member, the training
unchanged with the pass on), `test_wandb_views.py` (every panel's series logged by a smoke
run), `test_gradients.py` (shares sum to 1 and parts to their
term, a zero-coefficient term has zero share, the training unchanged with the diagnostic on,
the weighted terms sum to the loss, the trunk's parameters, BC applies the entropy bonus); slow, `test_compiled.py` (compiled collect and update, loss
equal to eager, the league tick fullgraph, and static for the whole run: one compile at RL's
start through loads, closings, several slots per member and a retention drop).

## Open

- Packed games: league opponents play unpacked per part (each game its own member) rather
  than in packed rows per member. The per-tick field storage of a packed run (+16% of the
  per-tick records) could shrink (a bit-packed mask, or a per-row field table versioned at
  re-deals) if memory binds. The packed compiled graphs (the advance now deals on every
  tick) are not re-run on a GPU since the per-game fields (CPU only, 2026-12-08).

- 16v16 and 64v64 on a GPU: peak memory, steps per second, the probe's layout and the compile
  tripwire are not measured (the work of 2026-11-30 had no GPU): on the node,
  `python -m bnb.train --team-size 16 --auto-size --stage bc --bc-updates 3 --wandb off`
  (and 64) prints them. `micro_batch_views` and `policy_step_chunks` are still the 4070's.
- The seen head's coefficient (0.05) is provisional, as hit's.
- The league's personas are placeholders (round 1's strongest four) until the persona study
  picks them; the cheese agents (step C) would join the same way, as scripted members with
  their own parameter rows.
- Early in RL the PFSP targets themselves are mostly scripted (yardstick + 4 personas against
  the EMA and few snapshots, the learner losing to the scripted ones): whether the personas
  should share one member's share is the author's call.
- The teacher term's numbers (0.5, 0.95, cut-off 0.005) and the BC length are defaults with
  reasons, not measured; v2's BC ran 8x the Adam steps per update.
- The KL warning fired on every update after the first in the first BC check (3 updates, GPU,
  2026-11-23); if it fires routinely in a longer run, make 0.02 a stop checked after each epoch
  (for the author).
- Steady loop speed with league networks playing is not measured (option 3: up to S = 18
  network calls a tick of C rows).
- Entropy stays on during the teacher phase (VPT dropped it there). The uniform average in BC
  includes the stage's early weights; the hand-off uses the EMA.
- Checkpoints repeat the games in progress and Adam's moments (43 MB at smoke size).
