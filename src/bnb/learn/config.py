"""Settings of the learner: the BC stage, PPO, the optimiser, weight averages, reward
levels, the hit head, team-size draws, self-play and the league."""

import math
from dataclasses import dataclass

from bnb.contract import LEVEL_NAMES, OWN_LEVEL_NAMES, SINGLE_CRITIC_LEVEL, level_names

# Placeholder league personas (LearnConfig.league_personas): round 1's spread-1 personas by
# label, every sampled row (skill.json's values to 4 significant figures).
# fmt: off
PLACEHOLDER_PERSONAS: tuple = (
    ("persona14", (
        ("threat_weight", 0.8996), ("angles_weight", 0.3918), ("energy_weight", 0.2691),
        ("aggression", 0.6698), ("speed_weight", 0.3253), ("collision_weight", 2.245),
        ("boundary_weight", 1.675), ("field_weight", 0.3781), ("horizon", 1.649),
        ("preferred_speed", 0.7812), ("reply_temperature", 0.1839), ("caution", 0.6477),
        ("temperature", 0.0496), ("stickiness", 0.04844), ("store_weight", 0.6157),
        ("power_horizon", 3.786), ("power_temperature", 0.03979), ("power_stickiness", 0.2119),
        ("disengaged_energy_weight", 0.7228), ("seek_weight", 0.09279), ("fire_tolerance", 0.9744),
    )),
    ("persona21", (
        ("threat_weight", 1.073), ("angles_weight", 0.3343), ("energy_weight", 0.2875),
        ("aggression", 0.5946), ("speed_weight", 0.4091), ("collision_weight", 2.304),
        ("boundary_weight", 2.002), ("field_weight", 0.4414), ("horizon", 1.231),
        ("preferred_speed", 0.9202), ("reply_temperature", 0.2821), ("caution", -1.672),
        ("temperature", 0.03741), ("stickiness", 0.06428), ("store_weight", 0.6364),
        ("power_horizon", 3.544), ("power_temperature", 0.03567), ("power_stickiness", 0.3877),
        ("disengaged_energy_weight", 0.5387), ("seek_weight", 0.07699), ("fire_tolerance", 1.109),
    )),
    ("persona27", (
        ("threat_weight", 0.8968), ("angles_weight", 0.3951), ("energy_weight", 0.2277),
        ("aggression", 0.3064), ("speed_weight", 0.2856), ("collision_weight", 2.485),
        ("boundary_weight", 1.716), ("field_weight", 0.3017), ("horizon", 1.227),
        ("preferred_speed", 0.917), ("reply_temperature", 0.1228), ("caution", -1.611),
        ("temperature", 0.0495), ("stickiness", 0.05535), ("store_weight", 0.6149),
        ("power_horizon", 3.437), ("power_temperature", 0.06214), ("power_stickiness", 0.2195),
        ("disengaged_energy_weight", 0.3051), ("seek_weight", 0.1704), ("fire_tolerance", 1.242),
    )),
    ("persona09", (
        ("threat_weight", 0.7911), ("angles_weight", 0.4138), ("energy_weight", 0.2779),
        ("aggression", 0.7431), ("speed_weight", 0.3778), ("collision_weight", 2.505),
        ("boundary_weight", 1.744), ("field_weight", 0.3421), ("horizon", 1.207),
        ("preferred_speed", 0.9899), ("reply_temperature", 0.3288), ("caution", -0.7859),
        ("temperature", 0.0345), ("stickiness", 0.04401), ("store_weight", 0.6504),
        ("power_horizon", 3.741), ("power_temperature", 0.04244), ("power_stickiness", 0.224),
        ("disengaged_energy_weight", 0.4842), ("seek_weight", 0.1532), ("fire_tolerance", 0.7681),
    )),
)
# fmt: on


@dataclass
class LearnConfig:
    """Every number the learner uses.

    The discount is per tick (30 Hz, one decision per tick); a different tick rate `f` would
    use `discount ** (30 / f)`.
    """

    # The objective levels (bnb.contract.OBJECTIVE_LEVEL_NAMES) in training: their value
    # bins, value loss, returns, rewards and store rows. Off (author 2026-11-28): no mode pays
    # them yet, so they cost work and train nothing (with them, the value loss averaged over
    # two zero-target levels too); on for zones later. Every per-level setting below holds
    # all seven levels in LEVEL_NAMES order; `per_level` picks the levels that train
    # (`level_names`), and the model's value head has that many (ModelConfig.value_levels).
    objective_levels: bool = False
    # One critic on the summed reward (an ablation of the per-level heads; src/bnb/learn/NOTES.md
    # "Single critic"): each tick's reward is the weighted sum of the rewarded levels' rewards
    # (reward_weights), with one return, one advantage and one value head, the level
    # SINGLE_CRITIC_LEVEL ("total"). Its support is +-single_critic_bound in return units with
    # the knee single_critic_knee (0 linear) in place of value_low / value_high / value_knee;
    # a fallen ship's value is its living team-mates' mean (the summed level is handled as a
    # team-wide one, returns.fallen_team_values). The discount, lambda, value coefficient and
    # advantage scaling are unchanged. Off: one head per rewarded level.
    single_critic: bool = False
    # The summed return's support: the per-row Monte Carlo returns of the per-level ranges'
    # measurement (docs/rewrite/sections/returns-28.md section 1, data/returns-28) summed at
    # the weights below: 0.1% / 99.9% 4v4 -14.50 / 19.49, 1v1 +-14.89, 16v16 -13.94 / 20.07,
    # so +-21 by the same rule (the largest, rounded out to two significant figures); clamped
    # at most 0.02%. Linear: the sum is the outcome's bimodal shape widened by the damage and
    # kills, so a linear support spreads it best (perplexity at 4v4 / 1v1 / 16v16 30.6 / 24.0 /
    # 31.8 of 63 bins against 20.2 / 14.3 / 23.6 at the kill's knee 0.82 and 12.9 / 9.2 / 15.3
    # at the hit's 0.067).
    single_critic_bound: float = 21.0
    single_critic_knee: float = 0.0

    # Returns: one discount and one GAE lambda for every level (queue item 28, author
    # 2026-11-29; docs/rewrite/sections/returns-28.md). The discount defines the objective:
    # every level asks the same long-run question (the value is the long-run expected return,
    # the advantage how much an action changed it), so damage and kill_death no longer stop
    # at 1.9 s and 3.3 s (v2's per-level 0.982 / 0.990 / 0.995 / 0.999 / 0.9997 with lambdas
    # 0.81 / 0.90 / 0.95 / 0.97 / 0.97, v2-final:src/bnb/learn/ppo.py:172-173, until 2026-11-29).
    # 0.9997: a 3,333-tick (111 s) horizon against the longest game's 3,934 ticks (an event
    # that far ahead keeps 0.31 of its size). The levels keep separate value heads (van
    # Seijen et al. 2017's Hybrid Reward Architecture, one discount for every head). Under one
    # discount the damage and kill rewards are close to potential-based shaping of the
    # outcome by the material balance, which leaves the optimal policy unchanged only at the
    # objective's own discount (Ng, Harada and Russell 1999). Lambda stays the bias-variance
    # lever: gamma lambda's horizon is 33 ticks (1.1 s) on every level (4.9 and 9.2 ticks on
    # damage and kill_death before).
    discount: float = 0.9997
    gae_lambda: float = 0.97
    # Advantages are summed over levels and divided by their standard deviation over the
    # update, the mean not subtracted (docs/rewrite/literature-recipe-1.md section 4).

    # PPO.
    clip: float = 0.2
    epochs: int = 4
    # False (author 2026-11-23, after the literature review,
    # docs/rewrite/literature-ppo-targets-minibatches.md): advantages and value targets once
    # per update from the values stored at collection, as v2 (ppo.py). True: recomputed from
    # the current critic at every epoch (a streamed target pass over the rollout per epoch).
    targets_every_epoch: bool = False
    # The update's size, at parity with v2 (author 2026-11-23): `environments` x
    # `segments_per_update` x `segment_ticks` environment ticks (2,048 x 1 x 512 = 1,048,576).
    # Arm 3 (author 2026-11-29): one 512-tick segment instead of 4 x 128, so the recurrence
    # trains over 512 ticks (bullet awareness: who fired when, seconds back) with one stored
    # start state per view instead of four; the league no longer depends on the shape (item 24).
    # A view is one seat's segment (1.5 seats per environment with half self-play: 12,288
    # views); `minibatches` split the views, one optimizer step each.
    environments: int = 2048
    segments_per_update: int = 1
    segment_ticks: int = 512
    minibatches: int = 32
    # Views per micro-batch: memory follows this, not the minibatch (gradients accumulate
    # over a minibatch's micro-batches; every loss term is divided by its whole-minibatch
    # denominator). Also the batch of the critic's target pass. Speed only (the same recipe
    # to rounding), and per GPU: on the laptop's 4070 smaller is faster (smaller kernels stay
    # in its 32 MB L2; docs/rewrite/sections/training-review-2.md section 2): a whole BC update
    # 124.8 s at 64, 111.2 at 16, 107.4 at 8 (2026-11-28, speed-5-progress.md), peak 5.1 ->
    # 1.3 GiB. Below 8 the host's ~6 ms per micro-batch binds. Re-measure on another GPU
    # (the 5090: 96 MB of L2, faster kernels, so the host binds at a larger size). 2 at 512
    # ticks (arm 3) keeps 8 x 128's rows per micro-batch (1,024 view-ticks).
    micro_batch_views: int = 2
    # The rollout's large records in pinned host memory, streamed (bnb.learn.store); False
    # keeps everything on the device. Ignored on the CPU.
    stream_rollout: bool = True
    # Optimiser (docs/rewrite/literature-recipe-2.md section 4): Adam without weight decay,
    # fused, global gradient clip; a step whose gradient norm is not finite is skipped. The
    # learning rate rises linearly over the stage's warm-up, then stays constant (or decays, or
    # cools down, below): `warmup_steps` Adam steps in RL (2 / (1 - beta2) at beta2 0.999: about
    # 16 updates at 128 steps each), `bc_warmup_steps` in the BC stage (4 updates at 128 steps
    # each).
    learning_rate: float = 3e-4
    warmup_steps: int = 2000
    bc_warmup_steps: int = 512
    # The learning rate after the warm-up: "constant" (the default), or "cosine" or "linear":
    # a fall from learning_rate at the warm-up's end to learning_rate_floor x learning_rate at
    # the stage's last Adam step (the stage's planned updates x epochs x minibatches).
    learning_rate_decay: str = "constant"
    learning_rate_floor: float = 0.0
    # A cool-down on top of the schedule above: "off" (the default), or "linear" or "cosine": a
    # fall of the rate by the factor 1 -> learning_rate_cooldown_floor over a window of updates
    # (bnb.train: a fresh stage's whole plan; a `--fork` that sets it, from the checkpoint's
    # update to the fork's planned total), kept in the checkpoint (`cooldown_updates`) so a
    # resume continues the same window. Both are `--fork` fields (bnb.train.FORK_FIELDS).
    learning_rate_cooldown: str = "off"
    learning_rate_cooldown_floor: float = 0.1
    adam_epsilon: float = 1e-5
    # The optimiser: "adam" (the default: the fused Adam above) or "schedule_free_adamw"
    # (bnb.learn.schedule_free; Defazio et al. 2024): AdamW whose gradient is taken at an
    # interpolation (schedule_free_momentum) between the stepped weights and their running
    # average; the rollout acts with that interpolation (the PPO ratio starts at 1) and the
    # policy's weights everywhere else are the average. It takes the same
    # learning rate, warm-up, epsilon and clip, with weight_decay (decoupled; Adam has none).
    optimiser: str = "adam"
    schedule_free_momentum: float = 0.9
    weight_decay: float = 0.0
    # 2.0 (author 2026-11-29, after arm 3; 3.0 in arm 3, 1.0 before): at 1.0 the clip bound on
    # 97-99% of RL steps (norms 1.4-2.7), acting as a normaliser; at 3.0 it never bound (arm 3's
    # BC peaked at a norm of 2.6); 2.0 catches the rare spikes.
    gradient_clip: float = 2.0
    # Loss coefficients, fixed: every term is scale-free (the surrogate on normalised
    # advantages, every other term a cross-entropy or entropy in nats).
    # On the joint 42-way entropy, in both stages (author 2026-11-24, "on for the whole run,
    # teacher phase included", core-decisions.md; applied in BC since 2026-11-28).
    entropy_coefficient: float = 0.003
    # 0.25 (author 2026-11-28 ~18:15; 0.05 before): the MuZero family's weight for a
    # categorical critic on a shared trunk (MuZero Reanalyse, Muesli, EfficientZero;
    # docs/rewrite/literature-loss-balance.md item 2). 0.05 (author 2026-11-29, arm 3): in arm
    # 2's RL the value term took 0.38 of the trunk gradient with the teacher on and 0.78 after,
    # mostly incoherent (two-halves agreement 0.34), leaving the policy 0.23. 0.1 (author
    # 2026-11-29, queue item 28, with one discount for every level).
    value_coefficient: float = 0.1
    # 0.02 (review 2026-11-30, C6; 0.1 before; arm 5 rates it).
    next_state_coefficient: float = 0.02
    # The next-state horizons beyond one tick (ModelConfig.next_state_horizons): their mean
    # nats per column at this weight, the one-tick horizon keeping next_state_coefficient, so
    # horizons (1,) is the single-horizon term (PROVISIONAL: the one-tick weight; no
    # measurement behind it).
    next_state_horizon_coefficient: float = 0.02
    hit_coefficient: float = 0.05  # cross-entropy of the hit head, nats per labelled row
    # The incoming-hit and damage heads (queue item 25, bnb.model.policy INCOMING_CLASSES),
    # both nats per observed row (PROVISIONAL, as hit: the target's view of the same events;
    # the damage's cross-entropy is summed over the rows with a hit, so each such row weighs
    # as a row of any other per-ship head).
    incoming_coefficient: float = 0.05
    damage_coefficient: float = 0.05
    # The seen head (queue item 27, author 2026-11-29; bnb.model.policy SEEN_RATE): nats per
    # own living row (PROVISIONAL, as hit).
    seen_coefficient: float = 0.05
    # The enemy-action head (branch feat/horizon-event-heads; ModelConfig.enemy_action_head:
    # in the loss only with its head, off by default): nats per visible enemy row of a 42-way
    # categorical, the action that enemy chose on the tick. It predicts no future state, so
    # it is outside the next-state budget. PROVISIONAL (unmeasured: no run behind it; ln 42 =
    # 3.7 nats at the start, a next-state column's scale: next_state_coefficient).
    # The other optional heads (the fate, the hits and their damage over a window, the
    # shield's change; ModelConfig.horizon_*) have no coefficient: each is one more column of
    # its longer horizon's next-state term (next_state_horizon_coefficient;
    # bnb.learn.training HORIZON_COLUMNS).
    enemy_action_coefficient: float = 0.02
    # A warning in RL when an epoch's mean approximate KL to the collecting policy exceeds
    # this (a monitor: no early stop; not printed in BC, whose updates move the policy toward
    # the teacher; the metric is logged in both stages).
    kl_warning: float = 0.02
    # The gradient decomposition (bnb.learn.gradients: each loss term's share of the step,
    # cosines, coherence) on every this many updates of a stage (from its first), one
    # minibatch, eager (about 30 s per measured update); 0 never. A diagnostic: the training's
    # results are the same with it on.
    gradient_diagnostics_every: int = 16
    # The diagnostics pass (bnb.learn.diagnostics.diagnose: the heads' errors in game units,
    # the trunk's effective rank, dormant share and activation RMS) on every this many updates
    # of a stage (from its first), on the first `diagnostics_views` views of the first
    # minibatch, eager, no backward; 0 never. A diagnostic: the training's results are the
    # same with it on (logging-22).
    diagnostics_every: int = 16
    diagnostics_views: int = 64

    # The BC stage (bnb.train --stage bc): the student plays its own games (the same
    # rollouts as RL, the league holding only the scripted agent) and every head learns:
    # the policy by the cross-entropy to the scripted teacher's full distribution
    # (bnb.scripted.decide's joint over the 42 actions) with weight bc_coefficient, no
    # surrogate; the entropy bonus, the critics and the auxiliary heads as in RL.
    # 96 updates at 2,048 x 1 x 512 is 100.7M environment ticks (author 2026-11-30).
    bc_updates: int = 96
    bc_coefficient: float = 1.0
    # The averaged weights the BC stage hands to RL: "ema", "uniform" or "live".
    handoff: str = "ema"
    # RL's length in updates (bnb.train --stage rl or all; --updates overrides it).
    rl_updates: int = 1000
    # RL's teacher term: the same cross-entropy with weight teacher_coefficient *
    # teacher_decay ** k at RL update k (a reverse warm-up, as VPT's KL to the cloned
    # policy), switched off for good once the win rate in the decided games against the
    # yardstick (wins over wins and losses, draws left out; League.yardstick_win_rate)
    # reaches teacher_gate with at least teacher_gate_games decided games against it, or once
    # the weight falls below teacher_cutoff.
    teacher_coefficient: float = 0.5
    teacher_decay: float = 0.95
    teacher_gate: float = 0.45
    teacher_gate_games: int = 100
    teacher_cutoff: float = 0.005

    # Weight averages kept beside the live weights, never fed back into training
    # (bnb.learn.weights): an EMA with this decay per update and a uniform average of every
    # update's weights, both started from the live weights at the end of the stage's
    # learning-rate warm-up.
    ema_decay: float = 0.95
    # A diagnostic, off by default: after every RL update the live weights are written to
    # RUN/snapshots/live_<steps>.pt (bnb.learn.weights.save_live_snapshot), for averages
    # rebuilt after the run (python -m bnb.tool.average_snapshots). Training is unchanged.
    # A `--fork` field (bnb.train.FORK_FIELDS); `--live-snapshots` sets it on any start.
    live_snapshots: bool = False
    # The policy's forward passes (rollout, update, and evaluation of its checkpoints) under
    # bf16 autocast on a GPU (bnb.model.agent.precision); the model keeps its position phases
    # and recurrence in float32. Ignored on the CPU.
    bf16: bool = True
    # How the compiled path (bnb.learn.compiled) compiles: "static" specialises every graph
    # to the run's sizes (environments, ships, fields, league rows, micro-batch: all fixed in a
    # run) and makes a second compile an error, so a stray dynamic shape fails loudly;
    # "dynamic" compiles once for every size (duck sizing off), for runs whose sizes change.
    compile_shapes: str = "static"
    # The loss micro-batch's compiled forward and backward (training.minibatch_loss) replayed
    # as CUDA graphs (torch.compile mode "reduce-overhead"; compile_shapes "static" on a GPU
    # only). Speed only: the same kernels, without the host's per-kernel launches, which
    # bound the micro-batch at 2 views (RTX 5060 Ti, RL at 2,048 environments: the loss
    # loop 134 s -> 78 s per update).
    loss_cuda_graphs: bool = True
    # The rollout's compiled tick (act, the scripted agent, the league networks, advance; a
    # packed run's every part) captured as one CUDA graph per segment and replayed every tick
    # (bnb.learn.tick_graph; compile_shapes "static" on a GPU only). Speed only: the same
    # kernels, one host call a tick in place of one launch per kernel, which bound the tick on
    # a slow host.
    collect_cuda_graphs: bool = True
    # The rollout's live-policy step (rollout.act) runs its seats in this many equal chunks
    # (rollout.chunked_step; the league networks' slot tables stay whole; one call under
    # compile_shapes "dynamic"). Speed only: the rows
    # are independent, so the outputs equal one call's to rounding. Per GPU: on the laptop's
    # 4070 6 chunks (512 seats at 2,048 environments) made the BC tick 12% faster than 1
    # (smaller kernels stay in its 32 MB L2; docs/rewrite/sections/training-review-2.md);
    # re-measure on another GPU (the 5090's L2 is 96 MB).
    policy_step_chunks: int = 6

    # Categorical critic: the measured range of each level's returns, in return units
    # (LEVEL_NAMES order); the support adds the buffer columns beyond both ends
    # (bnb.model.value.buffered_centres), 63 bins uniform in each level's bin space
    # (bnb.model.value.symlog with value_knee; 0 linear). The learner owns the support.
    # Measured 2026-11-29 under one discount, 0.9997 (queue item 28,
    # docs/rewrite/sections/returns-28.md; the game of queue items 12-13: nose armour,
    # circle deflector, sight egg, the shrinking zone, no clock): the default scripted agent
    # against itself under the training game, each living ship's discounted Monte Carlo
    # return to its episode's end, by the learner's reward and return code, at the weights
    # below; 4v4 (256 environments x 7,000 ticks on the CPU, 1,235 episodes, 9.4M
    # ship-ticks), 1v1 (5.0M) and 16v16 (4.1M). With no clock every game ends, so this is a
    # perfect critic's target; the training targets are bootstrapped lambda-returns, which a
    # converged critic keeps inside the same range. Each range is symmetric (an untrained,
    # uniform critic reads 0), +-the largest |0.1st| or |99.9th| percentile over the three
    # team sizes rounded out (the rest, at most 0.1%, lies in the buffer columns; none beyond
    # the outermost centres): damage 0.1% / 99.9% 4v4 -2.67 / 4.99, 1v1 +-2.64, 16v16
    # -2.73 / 5.00 (extremes -3.93 / 8.35); kill_death -3.69 / 7.79, +-2.67, -3.98 / 9.93
    # (-5.26 / 13.3); outcome +-10 (its bound; |x| >= 10 x 0.9997^3,934 = 3.1 except draws).
    # At 4v4 99% of the returns lie in 50 / 41 / 31 of the 63 bins, the largest bin 6.8% /
    # 15.3% / 6.2%. Until 2026-11-29 (damage 0.982, kill_death 0.990; item 15): +-5.6 and
    # +-8.2, the largest bin 35% (quiet ticks, every discounted event far off). Objective
    # levels: placeholders, no mode pays them yet.
    # The ranges above are the levels damage and kill_death, the halves' sums until
    # 2026-12-19; each half takes its parent's range and knee (src/bnb/learn/NOTES.md "Five
    # reward levels and the aggression dial": not measured per half yet; the range
    # monitoring below watches them).
    value_low: tuple[float, ...] = (-5.1, -5.1, -10.0, -10.0, -1.0, -1.0, -10.0)
    value_high: tuple[float, ...] = (5.1, 5.1, 10.0, 10.0, 1.0, 1.0, 10.0)
    # Symlog knees by the event rule (queue item 28): one reward event's size x 0.9997^3,934
    # = 0.307, the least a single event can weigh in any return (the event at the longest
    # game's distance), so the bins resolve one event's smallest contribution. A hit: 8
    # points / damage_unit x 2.74 = 0.219 damage units, so 0.067; a kill or a death: 2.67
    # units, so 0.82. Innermost bins 0.011 and 0.079, outermost 1.18 and 1.26. Until
    # 2026-11-29: size x e^-3 (three discount horizons, author 2026-11-25), 0.0109 and 0.141,
    # which under the long discount leave fewer effective bins (perplexity at 4v4 36.9 / 28.1
    # against 43.5 / 29.5). The objective placeholders and the outcome (bimodal at its
    # bounds) stay linear.
    value_knee: tuple[float, ...] = (0.067, 0.067, 0.82, 0.82, 0.0, 0.0, 0.0)
    value_sigma_ratio: float = 0.75  # Gaussian width of a target, in bin widths
    # Range monitoring (per level, per epoch's targets): a warning when more than this share
    # of the valued targets lies beyond the outermost centres (clamped), and when the
    # targets occupy fewer than this many bins (a bin counts when it holds at least
    # range_bin_share of them). A level that paid no reward in the rollout is not warned narrow.
    range_clamped_warning: float = 0.01
    range_narrow_bins: int = 8
    range_bin_share: float = 0.001

    # Rewards: level weights in LEVEL_NAMES order: damage_dealt and damage_taken per
    # damage_unit points, kill, death, objective_progress, objective, outcome. Each half of a
    # pair keeps its parent level's weight (damage 2.74, kill_death 2.67), so the weighted sum
    # of the halves is the parent level's reward. The outcome is the anchor (10 a
    # win, v2's). Damage and kill_death are priced at what they are worth to the outcome
    # (queue item 28, docs/rewrite/sections/returns-28.md section 2): a logistic fit of the
    # win on the material balance (alive difference, shield difference) over the default
    # scripted agent's 4v4 games, turned into the outcome's discounted value 10 (2P - 1)
    # 0.9997^(ticks to the end); a kill is paid the mean change of that value when the enemy
    # count drops by one (2.67), 100 damage points its mean derivative in the shield
    # difference (2.74). Under the one discount these levels are then close to potential-based
    # shaping of the outcome (Ng et al. 1999): a ship's damage and kills add, in expectation,
    # what they already add to its win chance (one win = 3.7 kills = 46 hits of 8 points).
    # Until 2026-11-29 v2's (v2-final:src/bnb/learn/rewards.py:74-79, v1's times 10): 2.74, 2.83;
    # the rule confirms the damage weight and moves the kill's by -6%. The objective
    # placeholders keep v2's 20.
    reward_weights: tuple[float, ...] = (2.74, 2.74, 2.67, 2.67, 20.0, 20.0, 10.0)
    damage_unit: float = 100.0  # points, for every ship type
    # The aggression dial (src/bnb/learn/NOTES.md "Aggression dial"): each ship plays with its own
    # dial a > 0, which scales its gains (damage_dealt, kill) by sqrt(a) and its payments
    # (damage_taken, death) by 1 / sqrt(a), the outcome unchanged (rewards.aggression_scales);
    # a = 1 is the plain reward. The rewards and the value heads stay unscaled: the learner
    # mixes each row's per-level advantages with its ship's scales (under single_critic the
    # summed reward is scaled instead). Each ship's ln a is an input feature of its own-team
    # ship token, none on the other team's (ModelConfig.aggression_input, which a run sets
    # from this switch). Drawn per deal in RL,
    # in self-play and league games alike (a league network gets its own draws as input); the
    # BC stage plays every ship at a = 1 unless aggression_in_bc. Off by default (an ablation
    # arm judged against the existing controls; the project's rule is features on by default).
    aggression_dial: bool = False
    # With the dial: True scales each level's reward by its ship's dial before the critics
    # (rewards.reward_step), so each critic learns the scaled return and the advantages are
    # not scaled again; False (the default) keeps the rewards and the critics unscaled and
    # scales the advantages (training.mixed_advantages). The single critic always takes the
    # scaled reward.
    aggression_scales_rewards: bool = False
    # With the dial: True draws the dials in the BC stage too, by the same rule as in RL, so
    # BC's value targets (with aggression_scales_rewards) depend on the dial and the dial's
    # input gets a gradient; False (the default): BC plays every dial at 1.
    aggression_in_bc: bool = False
    # How a deal's dials are drawn: with probability aggression_both_neutral_share every ship
    # of the deal plays at a = 1; otherwise "team": each team draws one a, log-uniform in
    # [aggression_minimum, aggression_maximum], shared by its ships, or "ship": every ship
    # draws its own.
    aggression_sampling: str = "team"
    aggression_both_neutral_share: float = 0.25
    aggression_minimum: float = 0.5
    aggression_maximum: float = 2.0
    # What the dial is: "dial" (the default) one a per ship as above; "levels" a weight per
    # level of aggression_varied_levels per ship, drawn by the same team, ship and neutral
    # rules, each ln w uniform in [ln aggression_minimum, ln aggression_maximum], then the
    # ship's logs less their mean (geometric mean 1). Each varied level's advantage (or reward,
    # with aggression_scales_rewards) is multiplied by its weight, the other levels by 1; the
    # model reads the ln w as one column each (ModelConfig.aggression_level_inputs).
    aggression_mode: str = "dial"
    aggression_varied_levels: tuple[str, ...] = (
        "damage_dealt",
        "damage_taken",
        "kill",
        "death",
        "outcome",
    )

    # Scenario draws at reset.
    team_size_minimum: int = 4
    team_size_maximum: int = 4
    equal_teams: bool = True
    # The share of environments dealt at team_size_maximum on both teams (drawn per deal from
    # the generator); the rest follow the range and equal_teams. 0 draws every environment so.
    fixed_size_share: float = 0.0
    # A size mix by rows (src/bnb/learn/NOTES.md "Packed games"): (team size, row weight) pairs,
    # equal teams, team_size_maximum the largest size. A row is one network row of
    # 2 x team_size_maximum ship slots. Without packing each environment is a row: its size is
    # drawn per deal with probability by the weights, the slots past it empty. With packing
    # each size is its own batch of games and team_size_maximum / size games share a row, so
    # the weights are the rows' shares (each size's compute and agent steps). Empty: the deal
    # follows the range above.
    size_mix: tuple = ()
    # How a size mix's small games fill the network's rows (PACKING_LAYOUTS): "off" (each game
    # its own row, empty slots padded), "fixed_row" (every row 2 x team_size_maximum ship
    # slots and team_size_maximum game tokens, a row of larger games leaving the spare game
    # tokens unused: one row shape for every size) or "row_per_size" (each size's rows with
    # only their own games' tokens: one row shape per size, so more compiled graphs).
    packing: str = "off"
    # The scripted agent's personas, drawn per ship at every deal (bnb.scripted.personas):
    # the spread of the persona box around the yardstick; 0 plays the yardstick itself.
    persona_spread: float = 0.0

    # Self-play and the league (bnb.learn.pool.League). Environments 0 to E/2 - 1 are
    # self-play, the rest league games.
    self_play_share: float = 0.5  # share of environments where the live policy flies both teams
    # League snapshots: v2's league schedule (v2-final:src/bnb/runtime/snapshots.py
    # LEAGUE_SNAPSHOTS, about 100 to 200 Elo apart on rl-v20's curve): these environment steps, then
    # every league_snapshot_period (None: the last gap, 30M).
    league_snapshot_steps: tuple[int, ...] = tuple(
        step * 1_000_000 for step in (5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 110, 130, 160)
    )
    league_snapshot_period: int | None = None
    # Retention (v2's): the newest recent_snapshots, then the one nearest each age 2^k
    # snapshots back for k >= snapshot_history_from, at most snapshot_members (the oldest go
    # past it; on v2's schedule the rule keeps 11 to 500M steps, 12 to about 1.5B).
    recent_snapshots: int = 8
    snapshot_history_from: int = 3
    snapshot_members: int = 12
    # The league's slots (bnb.learn.pool, option 3, author 2026-11-29): every member is
    # resident, so a new one takes games at once and the mix follows the targets within about
    # one average game. A scripted member needs no network slot (its rows take the scripted
    # call); the networks have one slot per network member (the EMA, the uniform average,
    # snapshot_members snapshots) plus league_spare_slots spares (a large share's extra slots,
    # a retired snapshot's draining games, one kept free for a joining snapshot), each of
    # C = ceil(league_capacity_factor * L / slots) rows, fixed for the run (the total
    # capacity_factor * L). Level 2 draws each game's member at its start by the PFSP shares
    # among the members with a free row; level 1 (between updates and segments) gives the
    # spares to the members most short of q L rows.
    league_spare_slots: int = 4
    league_capacity_factor: float = 1.25
    # The scripted personas in the league from RL's start, each (label, ((row, value), ...)):
    # named points of the scripted agent's parameters (bnb.scripted.PARAMETERS; rows not
    # named keep the yardstick's value). Placeholders (2026-11-27): four of round 1's
    # spread-1 personas (docs/rewrite/sections/lookahead-personas/results.md, skill.json),
    # the strongest in 1v1 (persona14, 1319 / 974 Elo 1v1 / 4v4), in 4v4 (persona21,
    # 1079 / 1107), in both (persona27, 1248 / 1046) and persona09 (1284 / 1010), until the
    # persona study picks the league's personas.
    league_personas: tuple = PLACEHOLDER_PERSONAS
    league_floor: float = 0.125  # share of league draws uniform over the members
    league_decay: float = 0.99  # each game decays its member's win tallies by this first
    # The lopsided league (RL; src/bnb/learn/NOTES.md "Lopsided league"): league games dealt as
    # uneven splits, the live policy on the smaller side. Each entry is a rung (live ships,
    # league ships) beyond the run's own deal (rung 0); the rungs' ship ratios league / live
    # must rise. Empty: every league game is the run's own deal (the feature off). A per-member
    # handicap in doublings of the ship ratio, h, moves after every ended game by
    # lopsided_step x (score - lopsided_target) (score 1 a win, 1/2 a draw, 0 a loss), within
    # [0, the last rung's log2 ratio]; each game's rung is drawn from h' = h + Normal(0,
    # lopsided_spread) clipped to that range (the two rungs around h', linearly), so its
    # expected log2 ratio is h away from the clips. A member joining starts at h = 0; when the
    # controller starts on a pool that has played (a fork from a checkpoint without it), each
    # member starts at the h its win rate p implies, 400 log10(p / (1 - p)) /
    # lopsided_elo_per_doubling (p within [0.5, 0.995]).
    lopsided_splits: tuple = ()
    lopsided_ratio_maximum: float = 2.0  # the largest league / live ship ratio a rung may have
    lopsided_target: float = 0.5
    lopsided_step: float = 0.005
    lopsided_elo_per_doubling: float = 1100.0
    lopsided_spread: float = 0.25  # each game's handicap spread, doublings (0: h itself)
    # Checkpoints to disk (bnb.train): every this many environment steps, none deleted.
    checkpoint_every: int = 10_000_000

    def __post_init__(self) -> None:
        """Refuses a per-level setting without one value per level of LEVEL_NAMES (a settings
        file written for another layout of the levels)."""
        for name in PER_LEVEL_FIELDS:
            values = getattr(self, name)
            if len(values) != len(LEVEL_NAMES):
                raise ValueError(
                    f"{name} has {len(values)} values; it needs one per level of {LEVEL_NAMES}"
                )
        if self.aggression_sampling not in AGGRESSION_SAMPLINGS:
            raise ValueError(
                f"aggression_sampling is {self.aggression_sampling!r}, not one of "
                f"{AGGRESSION_SAMPLINGS}"
            )
        if not 0.0 < self.aggression_minimum <= self.aggression_maximum:
            raise ValueError(
                f"aggression_minimum {self.aggression_minimum} and aggression_maximum "
                f"{self.aggression_maximum} must satisfy 0 < minimum <= maximum"
            )
        if not 0.0 <= self.aggression_both_neutral_share <= 1.0:
            raise ValueError("aggression_both_neutral_share must lie in [0, 1]")
        if self.aggression_dial and self.packing != "off":
            raise ValueError("the aggression dial does not support packed games (packing)")
        if self.aggression_mode not in AGGRESSION_MODES:
            raise ValueError(
                f"aggression_mode is {self.aggression_mode!r}, not one of {AGGRESSION_MODES}"
            )
        varied = self.aggression_varied_levels
        if self.aggression_mode == "levels" and (
            len(varied) < 2
            or len(set(varied)) != len(varied)
            or not set(varied) <= set(self.reward_level_names)
        ):
            raise ValueError(
                f"aggression_varied_levels {varied} must be two or more distinct rewarded "
                f"levels of {self.reward_level_names}"
            )
        for name in ("aggression_scales_rewards", "aggression_in_bc"):
            if getattr(self, name) and not self.aggression_dial:
                raise ValueError(f"{name} needs the aggression dial (aggression_dial)")

    @property
    def aggression_model_fields(self) -> dict:
        """The ModelConfig fields of the dial's input that this learner needs:
        aggression_input for the dial, aggression_level_inputs (one column per varied level)
        in "levels" mode, neither without the dial."""
        levels = self.aggression_dial and self.aggression_mode == "levels"
        return {
            "aggression_input": self.aggression_dial and not levels,
            "aggression_level_inputs": len(self.aggression_varied_levels) if levels else 0,
        }

    @property
    def rewards_scaled_by_aggression(self) -> bool:
        """Whether the dial scales the rewards themselves (and so the critics' targets): with
        aggression_scales_rewards, and always under single_critic; otherwise the advantages
        are scaled (training.mixed_advantages)."""
        return self.aggression_scales_rewards or self.single_critic

    @property
    def reward_level_names(self) -> tuple[str, ...]:
        """The rewarded levels, in LEVEL_NAMES order (bnb.contract.level_names)."""
        return level_names(self.objective_levels)

    @property
    def level_names(self) -> tuple[str, ...]:
        """The critic's levels (the value head's and the returns' last axis): the rewarded
        levels, or SINGLE_CRITIC_LEVEL alone under single_critic."""
        if self.single_critic:
            return (SINGLE_CRITIC_LEVEL,)
        return self.reward_level_names

    @property
    def own_levels(self) -> int:
        """How many of the critic's levels lead as each ship's own (OWN_LEVEL_NAMES); the rest
        are team-wide (returns.fallen_team_values); 0 under single_critic."""
        return 0 if self.single_critic else len(OWN_LEVEL_NAMES)

    def per_level(self, values: tuple) -> tuple:
        """A per-level setting (all seven levels, LEVEL_NAMES order) on the rewarded levels."""
        return tuple(values[LEVEL_NAMES.index(name)] for name in self.reward_level_names)

    def value_range(self) -> tuple[tuple, tuple, tuple]:
        """The critic levels' supports: (low, high, knee) per level of `level_names`, in
        return units (knee 0 linear)."""
        if self.single_critic:
            bound = self.single_critic_bound
            return (-bound,), (bound,), (self.single_critic_knee,)
        return (
            self.per_level(self.value_low),
            self.per_level(self.value_high),
            self.per_level(self.value_knee),
        )

    def level(self, name: str) -> int:
        """A level's index on the critic's levels (`level_names`: the value head's and the
        returns' last axis)."""
        return self.level_names.index(name)


PER_LEVEL_FIELDS = ("value_low", "value_high", "value_knee", "reward_weights")
AGGRESSION_SAMPLINGS = ("team", "ship")
AGGRESSION_MODES = ("dial", "levels")
LEARNING_RATE_DECAYS = ("constant", "cosine", "linear")
LEARNING_RATE_COOLDOWNS = ("off", "linear", "cosine")
PACKING_LAYOUTS = ("off", "fixed_row", "row_per_size")


def size_mix_sizes(config: LearnConfig) -> tuple[int, ...]:
    """The size mix's team sizes in its order (empty without a mix)."""
    return tuple(int(size) for size, _ in config.size_mix)


def size_mix_weights(config: LearnConfig) -> tuple[float, ...]:
    """The size mix's row weights in its order (empty without a mix)."""
    return tuple(float(weight) for _, weight in config.size_mix)


def check_size_mix(config: LearnConfig) -> None:
    """ValueError for a size mix or packing the deal cannot honour: an unknown layout, packing
    without a mix, a size outside 1 to team_size_maximum, the largest size not
    team_size_maximum, a size twice, a weight not above 0, and with packing the lopsided
    league or a size that does not divide team_size_maximum (its games would not fill a
    row)."""
    if config.packing not in PACKING_LAYOUTS:
        raise ValueError(f"packing is {config.packing!r}, not one of {PACKING_LAYOUTS}")
    if not config.size_mix:
        if config.packing != "off":
            raise ValueError("packing needs a size_mix")
        return
    sizes, weights = size_mix_sizes(config), size_mix_weights(config)
    largest = config.team_size_maximum
    if any(size < 1 or size > largest for size in sizes) or max(sizes) != largest:
        raise ValueError(
            f"size_mix sizes {sizes} must lie in 1 to team_size_maximum ({largest}) and reach it"
        )
    if len(set(sizes)) != len(sizes):
        raise ValueError(f"size_mix names a size twice: {sizes}")
    if any(weight <= 0.0 for weight in weights):
        raise ValueError(f"size_mix weights {weights} must be above 0")
    if config.packing != "off" and config.lopsided_splits:
        raise ValueError("packing does not support the lopsided league (lopsided_splits)")
    if config.packing != "off" and any(largest % size for size in sizes):
        raise ValueError(
            f"packing needs every size_mix size to divide team_size_maximum ({largest}): {sizes}"
        )


def stage_warmup_steps(config: LearnConfig, cloning: bool) -> int:
    """The stage's warm-up in Adam steps: bc_warmup_steps in the BC stage (`cloning`), else
    warmup_steps."""
    return config.bc_warmup_steps if cloning else config.warmup_steps


def learning_rate(
    config: LearnConfig,
    step: int,
    total_steps: int | None = None,
    cloning: bool = False,
    cooldown: tuple[int, int] | None = None,
) -> float:
    """Learning rate of Adam step `step` (from 0, counted from the stage's start): linear
    warm-up over the stage's warm-up steps (stage_warmup_steps; `cloning` the BC stage), then
    config.learning_rate_decay: constant, or a cosine or linear fall to
    config.learning_rate_floor x config.learning_rate at step `total_steps` - 1 (the stage's
    Adam steps; needed by the two decays) and beyond. With config.learning_rate_cooldown and a
    `cooldown` window (its first Adam step and the step after its last), that rate times a
    factor falling (linear or cosine) from 1 at the window's first step to
    config.learning_rate_cooldown_floor at its last and beyond (1 before the window)."""
    if config.learning_rate_decay not in LEARNING_RATE_DECAYS:
        raise ValueError(
            f"learning_rate_decay is {config.learning_rate_decay!r}, not one of "
            f"{LEARNING_RATE_DECAYS}"
        )
    if config.learning_rate_cooldown not in LEARNING_RATE_COOLDOWNS:
        raise ValueError(
            f"learning_rate_cooldown is {config.learning_rate_cooldown!r}, not one of "
            f"{LEARNING_RATE_COOLDOWNS}"
        )
    factor = 1.0
    if config.learning_rate_cooldown != "off" and cooldown is not None:
        begin, end = cooldown
        progress = min(1.0, max(0.0, (step - begin) / max(1, end - 1 - begin)))
        floor = config.learning_rate_cooldown_floor
        factor = falling(config.learning_rate_cooldown, progress, floor)
    return factor * scheduled_rate(config, step, total_steps, cloning)


def falling(shape: str, progress: float, floor: float) -> float:
    """A factor falling from 1 at `progress` 0 to `floor` at 1: "linear" or "cosine"."""
    if shape == "cosine":
        remaining = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        remaining = 1.0 - progress
    return floor + (1.0 - floor) * remaining


def scheduled_rate(config: LearnConfig, step: int, total_steps: int | None, cloning: bool) -> float:
    """learning_rate's warm-up and decay, without the cool-down."""
    warmup = stage_warmup_steps(config, cloning)
    rate = config.learning_rate * min(1.0, (step + 1) / max(1, warmup))
    if config.learning_rate_decay == "constant":
        return rate
    if total_steps is None:
        raise ValueError(f"the {config.learning_rate_decay} decay needs the stage's Adam steps")
    decay_steps = max(1, total_steps - 1 - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
    return rate * falling(config.learning_rate_decay, progress, config.learning_rate_floor)
