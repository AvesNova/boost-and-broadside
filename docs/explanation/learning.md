---
covers: [src/bnb/train.py, src/bnb/learn/rollout.py, src/bnb/learn/rewards.py, src/bnb/learn/returns.py, src/bnb/learn/training.py, src/bnb/learn/store.py, src/bnb/learn/weights.py, src/bnb/learn/config.py]
reviewed: 2026-12-22
---

# Learning

Training has two stages, run by `src/bnb/train.py`. Behaviour cloning teaches the network to
fly like the scripted opponent. Reinforcement learning then improves it by PPO against a
league. Both stages collect games the same way and share one loss function; they differ in
which terms of the loss are on. Every number the learner uses is a field of
`bnb.learn.LearnConfig`. [The league](league.md) has a page of its own.

<!-- generated: update-settings -->

## Seats, views and updates

The rollout steps many environments at once (`bnb.learn.collect`). A share of them
(`LearnConfig.self_play_share`) is self-play: the live policy flies both teams and both
teams train. In the rest the live policy flies one team against a league member, and only
its side trains. In the BC stage the league's only member is the scripted yardstick; the
league opens at the start of RL.

A **seat** is one team of one environment flown by the live policy, so a self-play
environment has two. A **view** is one seat's segment of `LearnConfig.segment_ticks`
ticks: the unit the update shuffles. An **update** collects
`LearnConfig.segments_per_update` segments and then learns from them.

## One tick of the rollout

A tick is these calls, in order (`src/bnb/learn/rollout.py`).

1. `bnb.learn.rollout.act` builds both teams' observations and runs the live policy on
   every seat. It keeps the sampled action, its log-probability and the decoded value.
2. `bnb.learn.rollout.scripted_moves` runs the scripted opponent where it is needed: on
   the league environments for the scripted members' moves, and on every environment while
   the teacher's distribution is still a training target.
3. `bnb.learn.rollout.league_actions` moves the league's networks.
4. `bnb.learn.rollout.advance` puts the actions together, calls `bnb.game.tick`,
   computes the rewards and the auxiliary labels, adds finished league games to the
   league's tallies, and re-deals the environments that ended.

A finished environment gets its next game on the same tick. The deals of a segment are
drawn together at its start (`bnb.learn.rollout.NextEpisodes`), and the next step treats
the recurrent carry of a re-dealt environment as zero.

Each tick's records go to a `bnb.learn.RolloutStore`.

## Rewards

`bnb.learn.reward_step` pays every ship on several levels at once.

<!-- generated: reward-levels -->

The damage and kill levels come in halves: what a ship gains and what it pays. Every gain
of one team is the same amount charged to the other, so each pair of halves is zero-sum
between the teams, as the outcome is. A ledger per environment holds the damage each
attacker has done to each target that has not healed. A shield's recharge charges that
damage back, and a kill is shared by it, so an assist earns part of the kill. Damage to a
team-mate is charged to the shooter.

## Returns and values

The critic has one value output per level that trains. Returns are computed per level by
GAE (`bnb.learn.generalised_advantages`), with one discount and one lambda for every
level. The source's reason is that the discount defines the objective, so every level
should ask the same long-run question, while lambda stays the bias-variance lever.

- **Segments are chained.** The segments of one seat in an update are consecutive in
  time, so GAE runs over all of them and bootstraps only from the last
  (`RolloutStore.chain_index`). An episode's end still cuts the return.
- **A dead ship keeps learning from the outcome.** After its death a ship's value on the
  team-wide levels is the mean value of its living team-mates
  (`bnb.learn.fallen_team_values`). The outcome then reaches the ticks before its death
  at the discount. On its own levels its value is zero.
- **Advantages are summed over the levels** and divided by their standard deviation over
  the update; the mean is not subtracted (`bnb.learn.normalise_advantages`).
- **Targets are computed once per update**, from the values stored at collection
  (`LearnConfig.targets_every_epoch` changes this).

## The loss

`bnb.learn.training.minibatch_loss` is the loss of both stages. Every term is a mean
over its valid rows.

| Term | Rows | In BC | In RL |
|---|---|---|---|
| PPO's clipped surrogate | the seat's living ships | off | on |
| cross-entropy against the teacher's distribution | the seat's living ships | on | shrinking, then off |
| entropy bonus on the joint action | the seat's living ships | on | on |
| value: cross-entropy against the HL-Gauss target, averaged over the levels | the seat's living ships | on | on |
| next state, hit, incoming hit, damage | the rows the seat sees that have a target | on | on |
| seen | the seat's living ships | on | on |

<!-- generated: loss-weights -->

The teacher's target is its full distribution over the joint actions
([The scripted opponent](scripted-opponent.md)), recorded for the seat's own ships.
In RL the term's weight falls by a constant factor every update
(`bnb.learn.TeacherTerm`). It switches off for good once the live policy's win rate in
decided games against the yardstick reaches `LearnConfig.teacher_gate`, with at least
`LearnConfig.teacher_gate_games` such games played, or once the weight is below
`LearnConfig.teacher_cutoff`. From then on the teacher is neither run on the self-play
environments nor stored.

The value and auxiliary terms are cross-entropies in nats and the surrogate uses scaled
advantages, so the coefficients are fixed numbers.
[Lessons: training](../lessons/model-and-training.md#training) has the history of that
choice and of the chained returns.

## One update

`bnb.learn.update` runs `LearnConfig.epochs` passes over the views. Each pass splits
them at random into `LearnConfig.minibatches` minibatches, with one optimiser step each. A
minibatch runs as micro-batches of views through `Policy.sequence`, each from its
stored carry, and the gradients accumulate. The gradient's norm is clipped, and a step
whose norm is not finite is skipped and counted. The learning rate warms up linearly at the
start of each stage (`bnb.learn.learning_rate`).

## From BC to RL

Both stages keep two averages of the weights beside the live ones, an exponential moving
average and a uniform mean (`bnb.learn.WeightAverages`). They are side copies that
training never reads. RL starts from the BC stage's averaged weights
(`LearnConfig.handoff`) with a fresh optimiser, warm-up, teacher term and league.

## What a checkpoint holds

`bnb.learn.save_checkpoint` writes one file through a temporary file, so a failed write
leaves the previous file whole. It holds:

- the model's config and the learner's config;
- the live weights and both averages;
- from the trainer (`bnb.train.save_run`): the stage and its counters, the optimiser's
  state, the teacher term, the league, the games in progress with their carry, the random
  generators' states and the run's plan.

The file holds tensors and plain values only: a config or a game state is written as its
class's name and fields, and `bnb.learn.load_checkpoint` builds the object again. Loading runs
no code from the file, and a class can move to another module without breaking old files.

That is everything a resume needs to continue the run as if it had not stopped.

## Seeds

A run draws from separate generators (`src/bnb/train.py`). The deals have their own, so runs of
one seed that differ in a setting start the same games and are dealt the same pool of
deals each segment, as long as the sizes that shape a deal match.
[Experiments and run codes](experiments-and-run-codes.md) relies on this.
