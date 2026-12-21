"""Train the lean core: the BC stage, then RL from the stage's averaged weights.

    python -m lean.train                       # BC (LearnConfig.bc_updates updates), then RL
    python -m lean.train --stage bc --out DIR  # BC only: DIR/bc.pt
    python -m lean.train --stage rl --start DIR/bc.pt --out DIR  # RL from a BC checkpoint
    python -m lean.train --stage rl --start RUN/rl.pt:ema --out DIR  # from a checkpoint's EMA
    python -m lean.train --resume DIR          # continue from DIR's latest checkpoint
    python -m lean.train --fork CKPT --out NEW --updates N [--settings F]  # CKPT continued in NEW
    python -m lean.train --smoke [--stage ...] # a few tiny updates on the CPU
    python -m lean.train --exploit RUN/rl.pt:ema --out DIR  # RL against one frozen target

The BC stage clones the scripted teacher's full distribution on the student's own games
(half self-play, half against the scripted agent) and trains every head and the critics;
its averaged weights (LearnConfig.handoff, the EMA by default) start RL, with a fresh
optimiser and warm-up. RL is PPO with the teacher term shrinking every update until it
switches off (lean.learn.training.TeacherTerm), against the league (lean.learn.pool.League,
a pool of the yardstick scripted agent, its personas, the EMA and uniform averages and
snapshots on v2's schedule, every member resident; each game draws its member at its start
by PFSP). The league opens at RL's start, so the EMA plays from RL's first tick. Both
stages keep an EMA and a uniform average of the weights (lean.learn.weights), saved with the
live weights in DIR/<stage>.pt at the stage's end. Evaluation (the crossover) is its own
command: python -m lean.eval. `--exploit` (lean.exploit) trains a fresh learner for one RL
stage against one frozen target agent and scores it against the target at every checkpoint.

Progress is counted in environment steps (`steps`: environments x ticks) and in agent steps
(`agent_steps`: steps x the ships an environment deals, both teams, agent_steps: 2 x
LearnConfig.team_size_maximum, or with a size mix its mean, lean.learn.packing
.ships_per_environment). Each update line shows both, cumulative over the stage, and
the rates `steps_per_second` and `agent_steps_per_second`.

Checkpoints: with `--out`, every LearnConfig.checkpoint_every environment steps of a stage
DIR/checkpoints/<stage>_<steps>.pt holds everything a resume needs (none is deleted; each
league snapshot's weights are written once to DIR/snapshots/<steps>.pt, and a checkpoint names
them): the
live weights, both averages, the optimiser's state, the league, the teacher term, the step
counters, the games in progress (game state and carry) and the random generators' states.
`--resume` (a checkpoint, or a directory: its latest) continues the run with its own
settings and plan; `--updates` may extend RL. A resumed run gives the same updates as one
that never stopped (on the CPU eagerly, to rounding; tests/test_train.py).
`--start CKPT[:ema|live|uniform]` starts RL (a fresh RL stage: fresh optimiser, warm-up,
teacher term and league) from a checkpoint's weights, a BC or an RL one: the named weights, or
without a suffix LearnConfig.handoff's (the EMA by default).
`--fork CKPT` is a resume of the checkpoint into a new run directory (`--out`, its
snapshots copied in), with `--settings`' learn fields among FORK_FIELDS (the learning rate and
its cool-down, the lopsided league's, the CUDA-graph switches) over the checkpoint's (any other
setting must equal the checkpoint's) and `--updates` the stage's new total; without settings it
repeats the source run's next updates. A cool-down from any checkpoint of a long run:

    python -m lean.train --fork RUN/checkpoints/rl_N.pt --out NEW --updates M --settings F
    # F: {"learn": {"learning_rate_cooldown": "linear", "learning_rate_cooldown_floor": 0.1}}

falls the rate (the source's, or F's `learning_rate`) linearly (or "cosine") from the fork's
first Adam step to 0.1 x at the last step of update M; the window is kept in the checkpoints
(`cooldown_updates`), so `--resume NEW` continues it (an extension past M runs at the floor).
A fork of a BC stage's last checkpoint (stage all) starts the run's RL stage as the run did
(the same hand-off and generator states) under the fork's settings.

`--live-snapshots` (LearnConfig.live_snapshots, off by default; also a `--settings` and a
FORK_FIELDS field) writes the live weights after every RL update to
DIR/snapshots/live_<steps>.pt, one copy to the CPU per update; training is unchanged. It may be
switched on or off on a fresh run, `--fork` or `--resume`, and later resumes keep it.
`python -m lean.tool.average_snapshots DIR --out AVERAGES` builds averaged checkpoints from them.

`--micro-batch-views N`, `--policy-step-chunks N` and `--stream-rollout / --no-stream-rollout`
(LearnConfig fields, also `--settings` and FORK_FIELDS fields) change only speed and memory,
not the training (to rounding), so they may differ per GPU: a run started on one GPU may be
continued on another with its own best, e.g. a laptop run on a rented GPU with a larger
micro-batch:

    python -m lean.train --resume RUN --micro-batch-views 8 --policy-step-chunks 2
    python -m lean.train --fork CKPT --out NEW --updates M --micro-batch-views 8

The checkpoints of the continued run keep the new values, so later resumes use them.

On a GPU every start applies the speed profile of the GPU model and the run's shape, when one
exists (`python -m lean.tool.speedtune` measures it; lean.learn.speed_profile), to the three
settings the run's settings do not name (the settings file, a fork's settings and the flags
above win; `--auto-size`'s micro-batch too); it prints a `speed:` line and machine.json records
the values, their sources and the profile. `--no-speed-profile` turns it off; the CPU has none.

Stopping: SIGTERM or SIGINT (Ctrl-C) asks the run to stop; it finishes the update in progress
(its collect and learn), writes a checkpoint as the periodic ones (DIR/checkpoints/
<stage>_<steps>.pt, the same contents, so `--resume DIR` continues it exactly; test_train.py),
prints "<stage>: stopped ..." and exits 0. A second signal exits at once (by the signal, no
checkpoint: the last one stays whole, checkpoints are written to a temporary file first).
Pause = stop, then `--resume DIR`. The stop waits for an update boundary (a mid-update
checkpoint would have to keep the partial store), so a laptop update (~120 s at ~8,700
steps/s, more with the gradient diagnostic) plus the write must fit systemd's stop timeout (90 s
by default): start units with `-p TimeoutStopSec=300 -p KillMode=mixed` (mixed: the SIGTERM goes
to the trainer only, not to W&B's service or compile workers, which are killed once it exits).

W&B (`--wandb online|offline|off`, default online; lean.wandb_log): one W&B run per stage in
project boost-and-broadside-v2, named `<DIR>-<stage>` (`<parent>-<stage>` when DIR is named
for the stage), its id kept in DIR/wandb.json so `--resume` continues it; every update's
numbers (all the metrics, the gradient decomposition, the league's) against environment steps;
the config (LearnConfig, ModelConfig, GameConfig, seed, commit, stage, plan). Without
credentials or network it falls back to offline; a W&B failure never stops training. Without
`--out` W&B is off.

Sizes: `--team-size N` plays every game NvN (16 is 16v16, 64 is 64v64; the default is
LearnConfig's 4). Above 4 it prints a warning: the value supports, the reward scales and the
heads' priors were measured at 4v4 and are not rescaled with the team size (no measured
rule ties them to it). `--auto-size` lays the update out for the machine's memory from a
probe (lean.learn.autosize): fewer environments at once with more segments an update (the same
environment ticks and views), and the micro-batch; the update, and every hyperparameter
defined on it, is unchanged. It probes the model the run trains (fresh with `--settings` and
`--recurrence`, `--start`'s or the `--exploit` target's); data-parallel, the main process
probes its share of the environments and every process takes that layout. Each update's line
has `steps_per_second` and the peak memory (`peak_allocated_gib` on a GPU,
`peak_resident_gib` on the CPU). Every stage start (fresh or resumed) appends the machine to
DIR/machine.json (lean.learn.machine: host, GPU, driver, power profile; at the stage's end its
peak GPU memory).

`--seed` fixes the initial weights, the scenario draws and the data order. The explicit
generator (sampling, data order, league draws) is seeded `--seed` + GENERATOR_SEED_OFFSET and
torch's default generators (initial weights; compiled, the rollout's draws) `--seed`, so the
two never replay each other's draws (correctness-review-2026-11-28 finding 8). The deals
(team sizes, spawns and map, learner team, personas, position offset; lean.learn.rollout.start
and NextEpisodes) have a generator of their own, seeded `--seed` + DEAL_SEED_OFFSET: whatever
the policy does, a seed deals the same starting games and, each segment, the same pool of
deals taken in the same order (the k-th game to start takes deal k), so runs of one seed that
differ in a setting see the same stream of deals (lean.experiment) while the environment
count, the segment's length and the team-size range match.

`--settings FILE` (a fresh run): a JSON object {"learn": {...}, "game": {...}, "model": {...}}
of LearnConfig, GameConfig and ModelConfig fields that replace the defaults (lists become
tuples where the default is a tuple). The run's plan keeps it, so `--resume` plays the same
game; with `--start` the model fields must equal the checkpoint's model but for
START_MODEL_FIELDS (a different model needs a fresh run).

`--compile` (the default) compiles the rollout tick and the update's loss. An update
collects LearnConfig.segments_per_update segments of segment_ticks ticks over `--envs`
environments into one RolloutStore (streamed to pinned host memory on a GPU), then learns from them.

Several GPUs (data-parallel, lean.learn.parallel): launch with torchrun, one process per GPU,

    TORCH_ELASTIC_SHUTDOWN_TIMEOUT=600 torchrun --standalone --nproc_per_node N \
        -m lean.train [the same arguments]

`--envs` stays the run's total (split evenly: it must divide by N), and every setting keeps
its meaning on the whole batch: an update is still `--envs` x segments x ticks environment
steps and config.minibatches Adam steps per epoch. Each process (rank) runs its share of the
environments on cuda:LOCAL_RANK (gloo on the CPU) and collects its own rollout; each
minibatch's gradients are summed over the processes before the step, so the weights, the
averages and the league's pool and tallies stay the same on every process. Rank 0 prints,
logs to W&B and writes the checkpoints and snapshots; each other rank k writes its own games,
league slots and random states to DIR/checkpoints/rank<k>/<name>.pt before rank 0 writes
DIR/checkpoints/<name>.pt. `--resume` needs the same N. The random streams differ per rank
(seeded from `--seed` + rank x lean.learn.parallel.RANK_SEED_STRIDE, the deals' likewise;
rank 0's are a single process's). Without torchrun (or with N = 1) nothing changes.
Stopping: a SIGTERM to torchrun reaches every process, and each stops as above at the same
update boundary; torchrun sends SIGKILL TORCH_ELASTIC_SHUTDOWN_TIMEOUT seconds after its SIGTERM
(30 by default, `--shutdown-timeout` likewise), so set it above an update plus the checkpoint
write (600 above), and the unit's TimeoutStopSec above that.

`--recurrence rg_lru|gru` and `--recurrent-width N` set a fresh model's recurrent cell and
recurrent branch width (ModelConfig; kept in the checkpoint, so `--resume` and `--start` take
the checkpoint's). The trainer prints the model's parameter counts at the start.

`--privileged-critic` builds the policy with ModelConfig.privileged_critic: the value head also
reads the true state of each seat's living enemies (lean.model.privileged), collected and stored
with the rollout; `--privileged-stop-gradient` with it sets ModelConfig.privileged_stop_gradient
(the flags, or the same fields in `--settings`, the flags last). They apply to a fresh run and to
one from `--start` (START_MODEL_FIELDS: a BC checkpoint without the encoder gets a fresh one; its
other weights load as they are); `--resume` keeps its checkpoint's model, and `--exploit`
without `--start` the target's. `--opponent-win-rate-critic` (ModelConfig.opponent_win_rate_critic,
lean.model.opponent) likewise: the value head also reads each seat's league win rate against
its game's opponent (0.5 in self-play), collected and stored with the rollout.

ModelConfig.state_critic (no flag: `--settings` with {"model": {"state_critic": true}}, and
`state_critic_width`, `state_critic_trunk_features`) gives the values from a separate FFN on
the true state in each ship's body frame (lean.model.state_critic), sized for the run's
team_size_maximum and field slots (run_sized); the same fields may change from `--start`, a
checkpoint without the network (or with one shaped otherwise) getting a fresh one.

The optional heads (no flags: `--settings` with {"model": {...}}; lean/model/NOTES.md "Horizon
event heads"): `enemy_action_head`, and with a longer next-state horizon `horizon_fate`,
`horizon_incoming` and `horizon_shield`, may change from `--start` (the checkpoint gets a
fresh group of heads); `angle_column`, one more next-state column, is a fresh model's.
"""

import argparse
import dataclasses
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from lean import exploit, game, model, scripted, wandb_log
from lean.game.core import field_slots
from lean.learn import (
    League,
    LearnConfig,
    Opponent,
    RolloutStore,
    TeacherTerm,
    WeightAverages,
    autosize,
    collect,
    load_checkpoint,
    make_optimiser,
    policy_weights,
    save_checkpoint,
    speed_profile,
    start,
    update,
)
from lean.learn import parallel as data_parallel
from lean.learn.config import LEARNING_RATE_DECAYS, check_size_mix
from lean.learn.diagnostics import game_metrics
from lean.learn.machine import MachineRecord, gpu_description
from lean.learn.packing import PackedGames, packed_layout, ships_per_environment
from lean.learn.parallel import RANK_SEED_STRIDE, DataParallel
from lean.learn.pool import SNAPSHOTS, SnapshotSchedule
from lean.learn.schedule_free import ScheduleFreeAdamW
from lean.learn.training import OPTIMISERS, OPTIONAL_MEASURES
from lean.learn.weights import save_live_snapshot
from lean.model.temporal import RECURRENCES

# Shown on each update's line, in this order (the rest of the metrics are not printed).
SHOWN = (
    "loss",
    "surrogate",
    "bc",
    "bc_kl",
    "teacher_weight",
    "value",
    "next_state",
    "hit",
    "incoming",
    "damage",
    "seen",
    "hit_labelled",
    "entropy",
    "entropy_fraction",
    "approximate_kl",
    "clip_fraction",
    "gradient_norm",
    "skipped_steps",
    "advantage_std",
    "learning_rate",
)
# The update's second line ("detail"): the critic, the policy's factors, the optimiser, the
# training games and the time split (logging-22), each shown when present.
DETAIL = (
    "critic/explained_variance/damage_dealt",
    "critic/explained_variance/damage_taken",
    "critic/explained_variance/kill",
    "critic/explained_variance/death",
    "critic/explained_variance/outcome",
    "critic/explained_variance/total",
    "critic/calibration_error/outcome",
    "critic/calibration_error/total",
    "policy/entropy/flight",
    "policy/entropy/fire",
    "policy/fire_probability",
    "bc/kl/flight",
    "bc/kl/fire",
    "bc/agreement/fire",
    "bc/agreement/flight",
    "policy/kl_first",
    "optimiser/clip_share",
    "optimiser/update_ratio/blocks",
    "game/shots_per_ship_minute",
    "game/hits_per_shot",
    "game/tail_share",
    "game/deaths_per_ship_minute",
    "game/death_cause/collision",
    "game/death_cause/zone",
    "game/length_seconds/league",
    "game/opponent/shots_per_ship_minute",
    "game/opponent/hits_per_shot",
    "perf/collect_seconds",
    "perf/learn_seconds",
    "perf/gpu_temperature_c",
    "perf/gpu_clock_mhz",
)
# Updates of a stage before the explained-variance warning (EV below 0 on a level) is printed.
EXPLAINED_VARIANCE_GRACE = 8
CHECKPOINTS = "checkpoints"
# The explicit generator's seed less the default generators' (a large prime: no nearby
# --seed of another run replays this run's other stream).
GENERATOR_SEED_OFFSET = 1_000_003
# The deal generator's seed less the default generators' (another large prime).
DEAL_SEED_OFFSET = 2_000_003
SETTINGS_SECTIONS = ("learn", "game", "model")
# The LearnConfig fields `--fork` may change from its checkpoint's (none changes a shape the
# checkpoint holds): the learning rate and its cool-down, the lopsided league's and the
# speed-only CUDA-graph switches. The learning rate of every Adam step is set from the
# LearnConfig before the step (lean.learn.training.update), so a forked learning rate replaces
# the one the optimiser's restored state holds from the fork's first step. A fork whose settings
# name learning_rate_cooldown starts the cool-down's window at the checkpoint's update
# (forked_run). live_snapshots only writes the live weights after each RL update.
# micro_batch_views, policy_step_chunks and stream_rollout are speed and memory only (the same
# training to rounding): each GPU has its own best, so a run may change them on another one.
# aggression_minimum and aggression_maximum set the RL stage's dial range (BC plays every dial
# at 1 unless aggression_in_bc), so a fork of a BC stage's last checkpoint may start RL with
# another range.
FORK_FIELDS = (
    "learning_rate",
    "learning_rate_cooldown",
    "learning_rate_cooldown_floor",
    "collect_cuda_graphs",
    "loss_cuda_graphs",
    "lopsided_splits",
    "lopsided_ratio_maximum",
    "lopsided_target",
    "lopsided_step",
    "lopsided_elo_per_doubling",
    "lopsided_spread",
    "live_snapshots",
    "micro_batch_views",
    "policy_step_chunks",
    "stream_rollout",
    "aggression_minimum",
    "aggression_maximum",
)
# LearnConfig fields a checkpoint may predate, with the value its run played under (the
# lopsided league's games were dealt at their member's handicap itself, without a spread).
CHECKPOINT_LEARN_ABSENT = {"lopsided_spread": 0.0}


def checkpoint_learn_config(saved: dict) -> LearnConfig:
    """The LearnConfig of a checkpoint's `learn_config`, CHECKPOINT_LEARN_ABSENT's value for a
    field it lacks."""
    return LearnConfig(**{**CHECKPOINT_LEARN_ABSENT, **saved})


# The ModelConfig fields a run from --start may change from the checkpoint's: the privileged
# critic's, the state critic's and the opponent-win-rate critic's (a checkpoint without the
# module, or with it built otherwise, gets a fresh one: OPTIONAL_MODULES), the optional
# heads' (lean.model.policy.OPTIONAL_HEADS: one group of heads, fresh whenever its heads
# change; the horizon heads need a checkpoint with a longer next-state horizon, and
# angle_column is not among them: it widens the next-state head) and the aggression dial's
# inputs (set from LearnConfig.aggression_dial and aggression_mode: a dial checkpoint may start
# a "levels" run, whose per-level encoder starts fresh and the dial's is dropped).
START_MODEL_FIELDS = (
    "privileged_critic",
    "privileged_hidden",
    "privileged_stop_gradient",
    "state_critic",
    "state_critic_width",
    "state_critic_team_size",
    "state_critic_fields",
    "state_critic_trunk_features",
    "opponent_win_rate_critic",
    "enemy_action_head",
    "horizon_fate",
    "horizon_incoming",
    "horizon_shield",
    "aggression_input",
    "aggression_level_inputs",
)
# The policy's optional modules and the ModelConfig fields that shape each: from --start, a
# module whose fields differ from the checkpoint's takes the new policy's fresh weights (or
# none, when the new policy has no such module).
OPTIONAL_MODULES = {
    "privileged_encoder.": ("privileged_critic", "privileged_hidden"),
    "state_critic.": (
        "state_critic",
        "state_critic_width",
        "state_critic_team_size",
        "state_critic_fields",
        "state_critic_trunk_features",
    ),
    "opponent_win_rate_encoder.": ("opponent_win_rate_critic",),
    "optional_heads.": ("enemy_action_head", "horizon_fate", "horizon_incoming", "horizon_shield"),
    "aggression_encoder.": ("aggression_input",),
    "aggression_level_encoder.": ("aggression_level_inputs",),
}


# The team size the value supports, reward scales and head priors were measured at.
CALIBRATED_TEAM_SIZE = 4


class StopRequest:
    """SIGTERM / SIGINT handling (the module's docstring): the first signal sets `requested`,
    checked after each update; the second ends the process by that signal. `restore` puts the
    previous handlers back."""

    SIGNALS = (signal.SIGTERM, signal.SIGINT)

    def __init__(self) -> None:
        self.requested: str | None = None
        self.previous = {number: signal.signal(number, self.handle) for number in self.SIGNALS}

    def handle(self, number, frame) -> None:
        name = signal.Signals(number).name
        if self.requested is not None:
            self.announce(f"{name} again: exiting now, no checkpoint")
            self.restore()
            signal.signal(number, signal.SIG_DFL)
            os.kill(os.getpid(), number)
            return
        self.requested = name
        message = (
            f"{name}: stopping after the update in progress (a checkpoint, then exit); "
            "a second signal exits now"
        )
        self.announce(message)

    @staticmethod
    def announce(message: str) -> None:
        """Print `message`; when the signal came inside a print (stdout's buffer is busy),
        write it to stdout's file on a line of its own."""
        try:
            print(message, flush=True)
        except RuntimeError:
            os.write(sys.stdout.fileno(), f"\n{message}\n".encode())

    @staticmethod
    def say(text: str) -> None:
        """`text` on its own line of stdout, written to the file descriptor directly: the
        signal may arrive inside a print, where a second print raises (reentrant call)."""
        try:
            os.write(sys.stdout.fileno(), f"\n{text}\n".encode())
        except OSError, ValueError:
            pass

    def restore(self) -> None:
        for number, handler in self.previous.items():
            signal.signal(number, handler)


@dataclasses.dataclass
class Stage:
    """A stage in progress: everything a resume needs besides the policy and the generators."""

    name: str
    updates: int  # planned
    index: int  # updates done
    steps: int  # environment steps done
    adam_steps: int
    optimiser: torch.optim.Optimizer
    averages: WeightAverages
    league: League
    teacher: TeacherTerm
    state: object
    carry: object
    # The updates the learning rate's decay falls over: the plan at the stage's start, kept
    # when a resume extends `updates`, so the rate never rises again (past it, the floor).
    decay_updates: int
    # The cool-down's window (LearnConfig.learning_rate_cooldown): its first update and the
    # update after its last; a fresh stage's whole plan, or from a `--fork` that sets the
    # cool-down to the fork's planned total; kept by a resume (past it, the floor). None: none.
    cooldown_updates: tuple[int, int] | None = None


def random_states(generator, device, deals=None) -> dict:
    states = {"generator": generator.get_state(), "torch": torch.get_rng_state()}
    if deals is not None:
        states["deals"] = deals.get_state()
    if device.type == "cuda":
        states["cuda"] = torch.cuda.get_rng_state(device)
    return states


def set_random_states(states: dict, generator, device, deals=None) -> None:
    """The generators' states back; a state is a CPU byte tensor (load_checkpoint maps the
    checkpoint's tensors to the run's device, so a GPU resume reads them there). A checkpoint
    without a deal generator's state leaves `deals` as seeded."""
    generator.set_state(states["generator"].cpu())
    if deals is not None and "deals" in states:
        deals.set_state(states["deals"].cpu())
    torch.set_rng_state(states["torch"].cpu())
    if "cuda" in states:
        torch.cuda.set_rng_state(states["cuda"].cpu(), device)


def rank_path(path: Path, rank: int) -> Path:
    """Where rank `rank` (above 0) keeps its share of checkpoint `path`."""
    return path.parent / f"rank{rank}" / path.name


def save_run(
    path: Path,
    stage: Stage,
    policy,
    config: LearnConfig,
    generator,
    plan: dict,
    parallel: DataParallel | None = None,
    deals=None,
) -> None:
    """A checkpoint a run can resume from (the module's docstring). Data-parallel: every rank
    above 0 writes its games, league and random states to rank_path, then rank 0 the
    checkpoint (so a checkpoint's ranks' files exist once it does)."""
    device = next(policy.parameters()).device
    if parallel is not None and not parallel.main:
        share = rank_path(path, parallel.rank)
        share.parent.mkdir(parents=True, exist_ok=True)
        temporary = share.with_name(share.name + ".tmp")
        torch.save(
            {
                "league": stage.league.state(),
                "game_state": stage.state,
                "carry": stage.carry.without_deals(),
                "random": random_states(generator, device, deals),
            },
            temporary,
        )
        temporary.replace(share)
    if parallel is not None:
        parallel.barrier()
        if not parallel.main:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        path,
        policy,
        stage.averages,
        config,
        stage=stage.name,
        updates=stage.index,
        steps=stage.steps,
        agent_steps=agent_steps(config, stage.steps),
        adam_steps=stage.adam_steps,
        teacher=dataclasses.asdict(stage.teacher),
        planned=stage.updates,
        decay_updates=stage.decay_updates,
        cooldown_updates=stage.cooldown_updates,
        optimiser=stage.optimiser.state_dict(),
        league=stage.league.state(),
        game_state=stage.state,
        # The next segment's deals are drawn afresh when it starts (collect), so they are not kept.
        carry=stage.carry.without_deals(),
        random=random_states(generator, device, deals),
        plan=plan,
    )


def new_league(config: LearnConfig, device, parallel: DataParallel | None) -> League:
    """The stage's league: data-parallel, over this process's share of the games, the
    snapshot files written by rank 0 only."""
    if parallel is None:
        return League(config, device)
    return League(config, device, parallel.processes, writes_snapshots=parallel.main)


def new_stage(
    name: str,
    updates: int,
    config: LearnConfig,
    game_config,
    policy,
    envs: int,
    generator,
    target: dict | None = None,
    parallel: DataParallel | None = None,
    deals=None,
) -> Stage:
    """A fresh optimiser, league, game and averages from the policy's current weights; RL
    opens the league (its personas and the EMA join before the first deal), or with `target`
    (a network's stepper weights, lean.exploit) the league is that one frozen network and the
    teacher term is off. `envs` this process's environments."""
    device = next(policy.parameters()).device
    league = new_league(config, device, parallel)
    averages = WeightAverages(policy, config, cloning=name == "bc")
    scripted_config = scripted.ScriptedConfig()
    if target is not None:
        league.fix(policy, target)
    elif name == "rl":
        league.open(policy, averages, scripted_config)
    tallies = None if parallel is None else league.tallies()
    state, carry = start(
        config,
        game_config,
        policy,
        Opponent(scripted_config, league),
        envs,
        generator,
        deals=deals,
        aggression_draws=name != "bc" or config.aggression_in_bc,
    )
    if parallel is not None:  # the first deals' members, counted over every process
        league.merge(tallies, parallel.sum_many)
    return Stage(
        name,
        updates,
        0,
        0,
        0,
        make_optimiser(config, policy),
        averages,
        league,
        TeacherTerm(off=target is not None),
        state,
        carry,
        updates,
        (0, updates) if config.learning_rate_cooldown != "off" else None,
    )


def restored_stage(
    checkpoint: dict,
    config: LearnConfig,
    policy,
    generator,
    updates: int,
    source: Path,
    out: Path | None,
    parallel: DataParallel | None = None,
    deals=None,
) -> Stage:
    """The stage a checkpoint holds, the policy loaded with its live weights; the league's
    snapshots are read from the `source` directory (copied into out/snapshots if missing).
    Data-parallel, a rank above 0 passes the checkpoint with its own share (rank_path) in
    place of rank 0's."""
    device = next(policy.parameters()).device
    policy.load_state_dict(checkpoint["live"])
    optimiser = make_optimiser(config, policy)
    optimiser.load_state_dict(checkpoint["optimiser"])
    averages = WeightAverages(policy, config, cloning=checkpoint["stage"] == "bc")
    averages.load({key: value for key, value in checkpoint["averages"].items()})
    league = new_league(config, device, parallel)
    if out is not None:
        league.snapshot_directory = out / SNAPSHOTS
    league.load(checkpoint["league"], policy, averages, source)
    set_random_states(checkpoint["random"], generator, device, deals)
    decay_updates = checkpoint.get("decay_updates", checkpoint["planned"])
    if updates > decay_updates and config.learning_rate_decay != "constant":
        print(
            f"warning: {checkpoint['stage']} extended to {updates} updates; the "
            f"{config.learning_rate_decay} learning-rate decay keeps its plan of "
            f"{decay_updates} updates, so the extra updates run at the floor "
            f"({config.learning_rate_floor} x the learning rate)",
            flush=True,
        )
    cooldown_updates = checkpoint.get("cooldown_updates")
    if cooldown_updates is not None:
        cooldown_updates = tuple(cooldown_updates)
        if updates > cooldown_updates[1] and config.learning_rate_cooldown != "off":
            print(
                f"warning: {checkpoint['stage']} extended to {updates} updates; the "
                f"{config.learning_rate_cooldown} cool-down keeps its window of updates "
                f"{cooldown_updates[0]}-{cooldown_updates[1]}, so the extra updates run at its "
                f"floor ({config.learning_rate_cooldown_floor} x the rate)",
                flush=True,
            )
    return Stage(
        checkpoint["stage"],
        updates,
        checkpoint["updates"],
        checkpoint["steps"],
        checkpoint["adam_steps"],
        optimiser,
        averages,
        league,
        TeacherTerm(**checkpoint["teacher"]),
        checkpoint["game_state"],
        checkpoint["carry"],
        decay_updates,
        cooldown_updates,
    )


def agent_steps(config: LearnConfig, steps: int) -> int:
    """The agent steps of `steps` environment steps: one per ship an environment deals, both
    teams (lean.learn.packing.ships_per_environment: 2 x team_size_maximum without a size
    mix)."""
    return int(steps * ships_per_environment(config))


def environments(state) -> int:
    """The environments of a stage's games (a game state, or a packed run's PackedGames)."""
    return state.envs if isinstance(state, PackedGames) else state.exists.shape[0]


def run_stage(
    stage: Stage,
    config: LearnConfig,
    game_config,
    policy,
    generator,
    compiled: bool,
    out: Path | None,
    plan: dict,
    stop: StopRequest | None = None,
    log: wandb_log.WandbLog | None = None,
    score=None,
    parallel: DataParallel | None = None,
    deals=None,
    machine: MachineRecord | None = None,
) -> WeightAverages | None:
    """The stage's remaining updates; saves out/checkpoints/<stage>_<steps>.pt every
    config.checkpoint_every environment steps and out/<stage>.pt at its end when `out`. On a
    `stop` request, after the update in progress: a checkpoint (if none was just written) and
    None. `log` gets every update's record (lean.wandb_log.update_record). `score` (path,
    steps, updates) is called on every periodic checkpoint and on out/<stage>.pt unless the
    last periodic one was at the same steps (lean.exploit.Scoring). `parallel`: this
    process's share of a data-parallel run (the module's docstring); only rank 0 prints.
    `machine` gets the run's peak GPU memory at every update (lean.learn.machine)."""
    device = next(policy.parameters()).device
    ticks = config.segment_ticks
    opponent = Opponent(scripted.ScriptedConfig(), stage.league)
    league = stage.league
    store = RolloutStore(config.segments_per_update, config.stream_rollout)
    checkpoints = SnapshotSchedule((config.checkpoint_every,))
    if out is not None:
        league.snapshot_directory = out / SNAPSHOTS
    envs = environments(stage.state)
    processes = 1 if parallel is None else parallel.processes
    main = parallel is None or parallel.main
    previous_dealt = league.dealt.tolist()
    previous_splits = league.lopsided_snapshot()
    peak_so_far = 0.0
    scored_steps = None
    host_memory = autosize.Memory(device)
    while stage.index < stage.updates:
        index = stage.index
        began = time.perf_counter()
        timing = CollectTiming(device)
        game_sums = None
        # The scripted teacher runs and is recorded only while its term can weigh (BC; RL
        # until the term is off for good): then only the league's scripted games need it.
        teacher = stage.name == "bc" or not stage.teacher.off
        if not teacher:
            store.drop("teacher")
        tallies = None if parallel is None else league.tallies()
        # Under schedule-free AdamW the rollout acts with the gradient point y, the weights
        # the update's first gradient is taken at, so the PPO ratio starts at 1; the policy
        # holds the average x everywhere else (averages, league, checkpoints, evaluation).
        acting_point = isinstance(stage.optimiser, ScheduleFreeAdamW)
        if acting_point:
            stage.optimiser.train()
        for segment in range(config.segments_per_update):
            rollout = collect(
                config,
                game_config,
                policy,
                opponent,
                stage.state,
                stage.carry,
                ticks,
                generator,
                compiled=compiled,
                store=store,
                segment=segment,
                teacher=teacher,
                deals=deals,
                aggression_draws=stage.name != "bc" or config.aggression_in_bc,
            )
            stage.state, stage.carry = rollout.state, rollout.carry
            game_sums = rollout.game_sums if game_sums is None else game_sums + rollout.game_sums
        del rollout
        if acting_point:
            stage.optimiser.eval()
        if parallel is not None:
            league.merge(tallies, parallel.sum_many)
            game_sums = parallel.sum(game_sums)
        timing.collected()
        update_steps = envs * ticks * config.segments_per_update * processes
        before = stage.steps
        stage.steps += update_steps
        win_rate = league.yardstick_win_rate()
        if stage.name == "bc":
            options = dict(cloning=True)
        else:
            options = dict(
                teacher_weight=stage.teacher.weight(
                    config, win_rate, league.yardstick_decided_games()
                )
            )
        every = config.gradient_diagnostics_every
        metrics = update(
            config,
            policy,
            stage.optimiser,
            store,
            step_index=stage.adam_steps,
            total_steps=stage.decay_updates * config.epochs * config.minibatches,
            cooldown=None
            if stage.cooldown_updates is None
            else tuple(
                updates * config.epochs * config.minibatches for updates in stage.cooldown_updates
            ),
            generator=generator,
            compiled=compiled,
            gradients=main and every > 0 and index % every == 0,
            diagnose_heads=main
            and config.diagnostics_every > 0
            and index % config.diagnostics_every == 0,
            parallel=parallel,
            **options,
        )
        # The host reads below come after the update's own (no wait in the hot path).
        metrics.update(game_metrics(game_sums.tolist(), game_config.tick_length))
        stage.adam_steps += metrics["adam_steps"]
        stage.averages.update(policy, stage.adam_steps)
        if config.live_snapshots and stage.name == "rl" and out is not None and main:
            save_live_snapshot(out / SNAPSHOTS, policy, stage.steps, index)
        if stage.name == "rl":
            member = league.after_update(
                policy, stage.averages, before, stage.steps, stage.carry.member, stage.carry.slot
            )
            stage.carry = stage.carry.with_member(member)
        if parallel is not None:
            parallel.agree(
                torch.cat([league.membership().to(device), data_parallel.fingerprint(policy)]),
                "the league's pool and tallies or the live weights",
            )
        stage.index += 1
        elapsed = time.perf_counter() - began
        rate = update_steps / elapsed
        metrics["perf/agent_steps_per_second"] = rate * float(ships_per_environment(config))
        collect_seconds = timing.collect_seconds(began)
        metrics["perf/update_seconds"] = elapsed
        metrics["perf/collect_seconds"] = collect_seconds
        metrics["perf/learn_seconds"] = elapsed - collect_seconds
        metrics.update(league.metrics(previous_dealt))
        previous_dealt = league.dealt.tolist()
        metrics.update(league.lopsided_metrics(previous_splits))
        previous_splits = league.lopsided_snapshot()
        if main:
            metrics.update(gpu_state(device))
        if main:
            shown = " ".join(
                f"{name}={metrics[name]:.4g}"
                for name in SHOWN + tuple(name for name in OPTIONAL_MEASURES if name in metrics)
            )
            shares = " ".join(
                f"{value:.2f}"
                for name, value in metrics.items()
                if name.startswith("advantage_share_")
            )
            rates = " ".join(
                f"{value:.2f}" for value in league.win_rates()[league.present].tolist()
            )
            summary = league.summary()
            loaded = " ".join(
                f"{kind}:{count}" for kind, count in summary["loaded"].items() if count
            )
            memory, peak = "", None
            if device.type == "cuda":
                update_peak = torch.cuda.max_memory_allocated(device) / 2**30
                torch.cuda.reset_peak_memory_stats(device)
                peak_so_far = max(peak_so_far, update_peak)
                peak = peak_so_far  # the run's peak so far (as before), the update's below
                if machine is not None:
                    machine.peak(peak_so_far)
                metrics["perf/peak_allocated_update_gib"] = update_peak
                memory = f" peak_allocated_gib {peak:.2f}"
            else:  # the process's peak resident set so far (the whole run's: never reset)
                metrics["perf/peak_resident_gib"] = host_memory.peak() / 2**30
                memory = f" peak_resident_gib {metrics['perf/peak_resident_gib']:.2f}"
            print(
                f"{stage.name} update {index} steps {stage.steps} agent_steps "
                f"{agent_steps(config, stage.steps)} "
                f"scripted_win_rate {win_rate:.3f} "
                f"league_members {league.present_count()} snapshots {league.snapshots} "
                f"league_slots [{loaded}] closing {summary['closing']} draining "
                f"{summary['draining']} unhoused {summary['unhoused']} scripted_dealt "
                f"{summary['scripted_dealt']:.3f} "
                f"league_win_rates [{rates}] steps_per_second {rate:.0f} "
                f"agent_steps_per_second "
                f"{metrics['perf/agent_steps_per_second']:.0f}{memory} {shown} "
                f"advantage_shares [{shares}]",
                flush=True,
            )
            if league.lopsided:
                # Per member: the ship ratio its handicap deals (league / live) and the live
                # policy's win rate against it; then the update's games by rung.
                rung_shares = " ".join(
                    f"{name}:{metrics.get(f'lopsided/split_share/{name}', 0.0):.2f}"
                    for name in league.rung_names()
                )
                print(
                    f"{stage.name} update {index} lopsided [{league.lopsided_line()}] "
                    f"split_shares [{rung_shares}] occupied_slot_share "
                    f"{metrics.get('lopsided/occupied_slot_share', 1.0):.3f}",
                    flush=True,
                )
            detail = " ".join(f"{name}={metrics[name]:.4g}" for name in DETAIL if name in metrics)
            print(f"{stage.name} update {index} detail {detail}", flush=True)
            if "gradient/actor_share" in metrics:
                print_gradients(stage.name, index, metrics)
            if any(name.startswith("representation/") for name in metrics):
                print_diagnostics(stage.name, index, metrics)
            useless = [
                name.removeprefix("critic/explained_variance/")
                for name, value in metrics.items()
                if name.startswith("critic/explained_variance/") and value < 0.0
            ]
            if index < EXPLAINED_VARIANCE_GRACE:  # a fresh critic explains nothing yet
                useless = []
            if useless:
                print(
                    f"{stage.name} update {index} WARNING critic explained variance below 0: "
                    f"{' '.join(useless)}",
                    flush=True,
                )
            warnings = [
                name.removeprefix("range_warning_")
                for name, value in metrics.items()
                if name.startswith("range_warning_") and value > 0
            ]
            if warnings:
                print(
                    f"{stage.name} update {index} WARNING value support: {' '.join(warnings)}",
                    flush=True,
                )
            if metrics["kl_warning"] > 0 and stage.name == "rl":
                epochs = " ".join(
                    f"{value:.4f}"
                    for name, value in metrics.items()
                    if name.startswith("approximate_kl_epoch_")
                )
                print(
                    f"{stage.name} update {index} WARNING approximate KL above {config.kl_warning} "
                    f"(epochs: {epochs})",
                    flush=True,
                )
            if metrics["skipped_steps"] > 0:
                print(
                    f"{stage.name} update {index} WARNING {metrics['skipped_steps']:.0f} "
                    "steps skipped (gradient norm not finite)",
                    flush=True,
                )
            if log is not None:
                log.log(
                    wandb_log.update_record(
                        stage.name,
                        index,
                        stage.steps,
                        win_rate,
                        league,
                        rate,
                        metrics,
                        peak,
                        agent_steps(config, stage.steps),
                    )
                )
        path = None if out is None else out / CHECKPOINTS / f"{stage.name}_{stage.steps:012d}.pt"
        due = out is not None and checkpoints.due(before, stage.steps)
        if due:
            save_run(path, stage, policy, config, generator, plan, parallel, deals)
            if main:
                print(f"{stage.name}: checkpoint {path}", flush=True)
            if score is not None and main:
                score(path, stage.steps, stage.index)
                scored_steps = stage.steps
        stopping = stop is not None and stop.requested is not None
        if parallel is not None:
            stopping = parallel.any(stopping)
        if stopping:
            if not main:
                if path is not None and not due:
                    save_run(path, stage, policy, config, generator, plan, parallel, deals)
                return None
            if path is None:
                print(
                    f"{stage.name}: stopped after update {index} (no --out: nothing saved)",
                    flush=True,
                )
            else:
                if not due:
                    save_run(path, stage, policy, config, generator, plan, parallel, deals)
                print(
                    f"{stage.name}: stopped after update {index} "
                    f"({stop.requested or 'a stop on another process'}), "
                    f"checkpoint {path}; continue with --resume {out}",
                    flush=True,
                )
            return None
    if out is not None and main:
        out.mkdir(parents=True, exist_ok=True)
        save_checkpoint(
            out / f"{stage.name}.pt",
            policy,
            stage.averages,
            config,
            stage=stage.name,
            updates=stage.index,
            steps=stage.steps,
            agent_steps=agent_steps(config, stage.steps),
            adam_steps=stage.adam_steps,
            teacher=dataclasses.asdict(stage.teacher),
        )
        print(
            f"{stage.name}: saved {out / f'{stage.name}.pt'} ({stage.steps} environment steps, "
            f"{agent_steps(config, stage.steps)} agent steps)",
            flush=True,
        )
        if score is not None and scored_steps != stage.steps:
            score(out / f"{stage.name}.pt", stage.steps, stage.index)
    return stage.averages


class CollectTiming:
    """The collect's time: on a GPU a CUDA event at its start and end (read after the update,
    whose own host read has passed both: no added wait), else the host's clock."""

    def __init__(self, device) -> None:
        self.events = None
        self.host = None
        if device.type == "cuda":
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            self.events[0].record()

    def collected(self) -> None:
        if self.events is not None:
            self.events[1].record()
        else:
            self.host = time.perf_counter()

    def collect_seconds(self, began: float) -> float:
        if self.events is not None:
            return self.events[0].elapsed_time(self.events[1]) / 1000.0
        return self.host - began


GPU_QUERY = "temperature.gpu,clocks.sm,power.draw"


def gpu_state(device) -> dict[str, float]:
    """The GPU's temperature (C), SM clock (MHz) and power draw (W) from nvidia-smi, between
    updates (a host call of a few tens of milliseconds); {} on the CPU or on any failure."""
    if device.type != "cuda":
        return {}
    index = device.index if device.index is not None else torch.cuda.current_device()
    try:
        line = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={GPU_QUERY}",
                "--format=csv,noheader,nounits",
                "-i",
                str(index),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        temperature, clock, power = (float(part) for part in line.split(","))
    except OSError, ValueError, subprocess.SubprocessError:
        return {}
    return {
        "perf/gpu_temperature_c": temperature,
        "perf/gpu_clock_mhz": clock,
        "perf/gpu_power_w": power,
    }


def print_diagnostics(stage: str, index: int, metrics: dict) -> None:
    """The diagnostics pass's line (lean.learn.diagnostics.diagnose): every measure as JSON."""
    everything = {
        name: value
        for name, value in metrics.items()
        if name.startswith(
            (
                "representation/",
                "heads/next_state/error/",
                "heads/next_state/baseline/",
                "heads/damage/error/",
                "heads/damage/baseline/",
                "perf/diagnostics_seconds",
            )
        )
    }
    print(f"{stage} update {index} diagnostics_json {json.dumps(everything)}", flush=True)


def print_gradients(stage: str, index: int, metrics: dict) -> None:
    """The gradient decomposition's line (lean.learn.gradients): per top-level term its trunk
    share, trunk norm, trunk cosine with the policy term (bc in the BC stage, surrogate in RL)
    and coherent fraction, then every measure as JSON."""
    policy_term = "bc" if stage == "bc" else "surrogate"
    terms = [
        name.removeprefix("gradient/share/trunk/")
        for name in metrics
        if name.startswith("gradient/share/trunk/")
    ]

    def cosine(term: str) -> float:
        for key in (
            f"gradient/cosine/trunk/{policy_term}/{term}",
            f"gradient/cosine/trunk/{term}/{policy_term}",
        ):
            if key in metrics:
                return metrics[key]
        return 1.0

    table = " ".join(
        f"{term}=[{metrics[f'gradient/share/trunk/{term}']:.3g} "
        f"{metrics[f'gradient/norm/trunk/{term}']:.3g} {cosine(term):.3g} "
        f"{metrics[f'gradient/coherent_fraction/{term}']:.3g}]"
        for term in terms
    )
    print(
        f"{stage} update {index} gradients [trunk share, norm, cosine with {policy_term}, "
        f"coherent] {table} actor_share={metrics['gradient/actor_share']:.3g}",
        flush=True,
    )
    everything = {name: value for name, value in metrics.items() if name.startswith("gradient/")}
    print(f"{stage} update {index} gradients_json {json.dumps(everything)}", flush=True)


def latest_checkpoint(path: Path) -> Path:
    """`path` itself, or the latest checkpoint under path/checkpoints (RL after BC, then by "
    "steps)."""
    if path.is_file():
        return path
    found = sorted(
        (path / CHECKPOINTS).glob("*.pt"), key=lambda item: (item.name.startswith("rl_"), item.name)
    )
    if not found:
        raise FileNotFoundError(f"no checkpoint in {path / CHECKPOINTS}")
    return found[-1]


def forked_run(arguments, parser, device, rank: int, processes: int):
    """`--fork`: (the checkpoint, its LearnConfig with --settings' learn fields over it, its
    plan with the output in --out, the fork's path and those settings added, --updates
    planned, its source run's snapshot directory)."""
    path = arguments.fork
    resumed = load_checkpoint(path, device)
    settings = (
        {section: {} for section in SETTINGS_SECTIONS}
        if arguments.settings is None
        else read_settings(arguments.settings)
    )
    source_game = resumed["plan"].get("settings", {}).get("game", {})
    own = {
        "learn": checkpoint_learn_config(resumed["learn_config"]),
        "model": resumed["model_config"],
        "game": with_settings(game.GameConfig(training_spawn=True), source_game),
    }
    # A setting equal to the checkpoint's is a restatement, not a change.
    changed = [
        f"{section}.{name}"
        for section in SETTINGS_SECTIONS
        for name in settings[section]
        if with_settings(own[section], {name: settings[section][name]}) != own[section]
        and not (section == "learn" and name in FORK_FIELDS)
    ]
    if changed:
        parser.error(
            f"--fork changes only the learn fields {', '.join(FORK_FIELDS)}: not "
            f"{', '.join(changed)}"
        )
    config = with_settings(own["learn"], settings["learn"])
    plan = resumed_plan(resumed["plan"], arguments.out)
    plan.setdefault("settings", {section: {} for section in SETTINGS_SECTIONS})
    plan["settings"] = {
        **plan["settings"],
        "learn": {
            **plan["settings"].get("learn", {}),
            **{name: value for name, value in settings["learn"].items() if name in FORK_FIELDS},
        },
    }
    plan["fork"] = str(path)
    plan["updates"] = arguments.updates
    if "learning_rate_cooldown" in settings["learn"]:
        # The cool-down falls from the checkpoint's update to the forked stage's planned end.
        planned = arguments.updates if resumed["stage"] == "rl" else plan["bc_updates"]
        resumed = {
            **resumed,
            "cooldown_updates": None
            if config.learning_rate_cooldown == "off"
            else (resumed["updates"], planned),
        }
    if plan.get("processes", 1) != processes:
        parser.error(
            f"{path} is from a run of {plan.get('processes', 1)} processes: fork it with as many"
        )
    if rank > 0:
        resumed = {**resumed, **load_checkpoint(rank_path(path, rank), device)}
    return resumed, config, plan, path.parent.parent / SNAPSHOTS


def resumed_plan(plan: dict, run_directory: Path) -> dict:
    """A checkpoint's plan for a resume from `run_directory`: its output in that directory, and
    an exploit store at the default place (OUT/exploit.sqlite) moved with it."""
    plan = dict(plan)
    previous = plan.get("out")
    plan["out"] = str(run_directory)
    exploiting = plan.get("exploit")
    if (
        exploiting is not None
        and previous is not None
        and exploiting["store"] == str(Path(previous) / exploit.STORE_NAME)
    ):
        plan["exploit"] = {**exploiting, "store": str(run_directory / exploit.STORE_NAME)}
    return plan


def read_settings(path: Path) -> dict:
    """A --settings file: {section: {field: value}} for the sections in SETTINGS_SECTIONS."""
    settings = json.loads(Path(path).read_text())
    unknown = set(settings) - set(SETTINGS_SECTIONS)
    if unknown:
        raise ValueError(f"{path}: unknown sections {sorted(unknown)} (known: {SETTINGS_SECTIONS})")
    return {section: dict(settings.get(section) or {}) for section in SETTINGS_SECTIONS}


def with_settings(config, changes: dict):
    """`config` (a dataclass) with `changes`' fields replaced; a list becomes a tuple where the
    field's current value is a tuple (JSON has no tuples). An unknown field is an error."""
    if not changes:
        return config
    fields = {field.name for field in dataclasses.fields(config)}
    unknown = set(changes) - fields
    if unknown:
        raise ValueError(f"{type(config).__name__} has no fields {sorted(unknown)}")
    converted = {}
    for name, value in changes.items():
        if isinstance(getattr(config, name), tuple) and isinstance(value, list):
            value = tuple(tuple(item) if isinstance(item, list) else item for item in value)
        converted[name] = value
    return dataclasses.replace(config, **converted)


def model_flags(arguments) -> dict:
    """The ModelConfig fields the model flags set (--privileged-critic,
    --privileged-stop-gradient, --opponent-win-rate-critic, --next-state-horizons,
    --attention-scales-with-keys), applied after the model settings; none when not given."""
    flags = {}
    if arguments.next_state_horizons is not None:
        flags["next_state_horizons"] = tuple(arguments.next_state_horizons)
    if arguments.attention_scales_with_keys:
        flags["attention_scales_with_keys"] = True
    if arguments.privileged_critic:
        flags["privileged_critic"] = True
    if arguments.privileged_stop_gradient:
        flags["privileged_stop_gradient"] = True
    if arguments.opponent_win_rate_critic:
        flags["opponent_win_rate_critic"] = True
    return flags


def fresh_model_config(arguments, game_config, config: LearnConfig, model_settings: dict):
    """A fresh model's ModelConfig: the arena's, the critic's levels the learner's
    (LearnConfig.level_names), with --recurrence, --recurrent-width, the model settings and
    then the model flags (model_flags)."""
    architecture = {
        name: value
        for name, value in (
            ("recurrence", arguments.recurrence),
            ("recurrent_width", arguments.recurrent_width),
        )
        if value is not None
    }
    fresh = with_settings(
        model.ModelConfig.for_arena(
            game_config.arena_radius,
            value_level_names=config.level_names,
            **config.aggression_model_fields,
            **architecture,
        ),
        model_settings,
    )
    return run_sized(dataclasses.replace(fresh, **model_flags(arguments)), config, game_config)


def run_sized(model_config, config: LearnConfig, game_config):
    """`model_config` with the state critic (when on) sized for the run: teams of at most
    config.team_size_maximum and the game's field slots (lean.game.core.field_slots)."""
    if not model_config.state_critic:
        return model_config
    return dataclasses.replace(
        model_config,
        state_critic_team_size=config.team_size_maximum,
        state_critic_fields=field_slots(game_config),
    )


def fresh_optional_modules(weights: dict, checkpoint_config, policy) -> dict:
    """`weights` (a checkpoint's, of `checkpoint_config`) for `policy`: each optional module
    (OPTIONAL_MODULES) whose fields differ between the two configs loses the checkpoint's
    weights and takes the policy's own (fresh) ones, if the policy has the module."""
    weights = dict(weights)
    for prefix, fields in OPTIONAL_MODULES.items():
        if all(getattr(checkpoint_config, name) == getattr(policy.config, name) for name in fields):
            continue
        for name in [name for name in weights if name.startswith(prefix)]:
            del weights[name]
        weights.update(
            (name, value) for name, value in policy.state_dict().items() if name.startswith(prefix)
        )
    return weights


def start_model_config(
    start_config, arguments, model_settings: dict, config: LearnConfig, game_config
):
    """The model of a run from --start: the checkpoint's `start_config` with the model
    settings' START_MODEL_FIELDS and then the model flags (model_flags), the state critic
    sized for the run (run_sized); the dial's inputs follow the learner's
    (LearnConfig.aggression_model_fields: a checkpoint without the run's input gets a fresh,
    zero one)."""
    changes = {name: value for name, value in model_settings.items() if name in START_MODEL_FIELDS}
    changes.update(config.aggression_model_fields)
    flags = {
        name: value for name, value in model_flags(arguments).items() if name in START_MODEL_FIELDS
    }
    return run_sized(
        dataclasses.replace(with_settings(start_config, changes), **flags), config, game_config
    )


def auto_layout(
    arguments,
    config: LearnConfig,
    game_config,
    model_settings: dict,
    envs: int,
    parallel: DataParallel | None,
    device,
) -> tuple[LearnConfig, int]:
    """(config, envs) laid out by the memory probe (lean.learn.autosize) for the model the run
    trains (--start's, the --exploit target's or a fresh one). Data-parallel, the main process
    probes its share of the environments and every process takes its layout."""
    processes = 1 if parallel is None else parallel.processes
    main = parallel is None or parallel.main
    chosen = torch.full((3,), -1.0, dtype=torch.float64, device=device)
    failure = None
    if main:
        if arguments.start is not None:
            probed = start_model_config(
                load_checkpoint(start_source(arguments.start)[0], "cpu")["model_config"],
                arguments,
                model_settings,
                config,
                game_config,
            )
        elif arguments.exploit is not None:
            target_path = exploit.parse_target(arguments.exploit)[0]
            probed = load_checkpoint(target_path, "cpu")["model_config"]
        else:
            probed = fresh_model_config(arguments, game_config, config, model_settings)
        try:
            layout = autosize.choose(
                config, game_config, probed, envs // processes, device, arguments.memory_fraction
            )
        except MemoryError as error:
            failure = error
        else:
            print("\n".join(layout.lines()), flush=True)
            chosen = torch.tensor(
                [layout.environments, layout.segments_per_update, layout.micro_batch_views],
                dtype=torch.float64,
                device=device,
            )
    if parallel is not None:
        # The others hold zeros: the sum is the main process's layout.
        chosen = parallel.sum(chosen if main else torch.zeros_like(chosen))
    if failure is not None:
        raise failure
    environments, segments, micro_batch_views = (int(value) for value in chosen.tolist())
    if environments < 0:
        raise MemoryError("the main process's memory probe found no layout (its error above)")
    config = dataclasses.replace(
        config, segments_per_update=segments, micro_batch_views=micro_batch_views
    )
    return config, environments * processes


def start_source(text: str) -> tuple[Path, str | None]:
    """(checkpoint path, weights) of --start's `PATH[:ema|live|uniform]`; without a suffix the
    weights are None (LearnConfig.handoff's)."""
    path, separator, weights = text.rpartition(":")
    if separator and weights in exploit.WEIGHTS:
        return Path(path), weights
    return Path(text), None


def smoke_config() -> LearnConfig:
    """Tiny settings for --smoke: 4 environments x 2 segments x 8 ticks = 64 steps an update,
    a snapshot after every update and a checkpoint every second one."""
    return LearnConfig(
        team_size_minimum=2,
        team_size_maximum=2,
        minibatches=2,
        epochs=1,
        segments_per_update=2,
        segment_ticks=8,
        micro_batch_views=4,
        warmup_steps=2,
        bc_warmup_steps=2,
        bc_updates=2,
        rl_updates=2,
        league_snapshot_steps=(64,),
        checkpoint_every=128,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=("all", "bc", "rl"), default="all")
    parser.add_argument("--smoke", action="store_true", help="a few tiny updates on the CPU")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--envs", type=int, default=None, help="default: LearnConfig.environments")
    parser.add_argument(
        "--segments-per-update",
        type=int,
        default=None,
        help="default: LearnConfig.segments_per_update (with --envs, the update's shape)",
    )
    parser.add_argument(
        "--team-size",
        type=int,
        default=None,
        help=(
            "ships per team, every game (LearnConfig.team_size_minimum and _maximum; "
            "16 is 16v16, 64 is 64v64)"
        ),
    )
    parser.add_argument(
        "--micro-batch-views",
        type=int,
        default=None,
        help=(
            "views a micro-batch (LearnConfig.micro_batch_views; with --auto-size the largest; "
            "speed and memory only: also on --fork or --resume, kept by later resumes)"
        ),
    )
    parser.add_argument(
        "--auto-size",
        action="store_true",
        help=(
            "choose the environments run at once (--envs x --segments-per-update stays the "
            "update) and the micro-batch from a memory probe (lean.learn.autosize)"
        ),
    )
    parser.add_argument(
        "--memory-fraction",
        type=float,
        default=0.8,
        help="--auto-size: the share of the device's free memory a layout may be predicted to use",
    )
    parser.add_argument(
        "--league-spare-slots",
        type=int,
        default=None,
        help="default: LearnConfig.league_spare_slots",
    )
    parser.add_argument(
        "--bc-updates", type=int, default=None, help="default: LearnConfig.bc_updates"
    )
    parser.add_argument(
        "--updates",
        type=int,
        default=None,
        help="RL updates (default LearnConfig.rl_updates; on --resume, the run's)",
    )
    parser.add_argument(
        "--start",
        default=None,
        metavar="CHECKPOINT.pt[:ema|live|uniform]",
        help=(
            "RL: start from this BC or RL checkpoint's weights (without a suffix "
            "LearnConfig.handoff's)"
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="directory for the stages' checkpoints"
    )
    parser.add_argument(
        "--settings",
        type=Path,
        default=None,
        help="a JSON file of LearnConfig / GameConfig / ModelConfig changes (fresh runs)",
    )
    parser.add_argument(
        "--resume", type=Path, default=None, help="a checkpoint, or a run directory (its latest)"
    )
    parser.add_argument(
        "--fork",
        type=Path,
        default=None,
        help=(
            "a checkpoint continued as a new run in --out (a resume into another directory), "
            "with --settings' learn fields among FORK_FIELDS over its own; --updates the total"
        ),
    )
    parser.add_argument(
        "--speed-profile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "on a GPU, apply the speed profile of its model and the run's shape (python -m "
            "lean.tool.speedtune) to the speed-only settings the run's settings do not name "
            "(lean.learn.speed_profile; on by default, on every start)"
        ),
    )
    parser.add_argument(
        "--live-snapshots",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "write the live weights after every RL update to OUT/snapshots/live_<steps>.pt "
            "(LearnConfig.live_snapshots, off by default; on a fresh run, --fork or --resume, "
            "kept by later resumes)"
        ),
    )
    parser.add_argument(
        "--policy-step-chunks",
        type=int,
        default=None,
        help=(
            "equal chunks the rollout's live-policy step runs in (LearnConfig.policy_step_chunks; "
            "speed only; on a fresh run, --fork or --resume, kept by later resumes)"
        ),
    )
    parser.add_argument(
        "--stream-rollout",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "stream the rollout's large records through pinned host memory "
            "(LearnConfig.stream_rollout; speed and memory only; on a fresh run, --fork or "
            "--resume, kept by later resumes)"
        ),
    )
    parser.add_argument(
        "--gradient-diagnostics-every",
        type=int,
        default=None,
        help="the gradient decomposition every N updates (LearnConfig.gradient_diagnostics_every)",
    )
    parser.add_argument(
        "--diagnostics-every",
        type=int,
        default=None,
        help=(
            "the diagnostics pass (heads' errors in game units, representation health) every "
            "N updates; 0 never (LearnConfig.diagnostics_every, default 16)"
        ),
    )
    parser.add_argument(
        "--optimiser",
        choices=OPTIMISERS,
        default=None,
        help="default: LearnConfig.optimiser",
    )
    parser.add_argument(
        "--learning-rate-decay",
        choices=LEARNING_RATE_DECAYS,
        default=None,
        help="the learning rate after the warm-up (default: LearnConfig.learning_rate_decay)",
    )
    parser.add_argument(
        "--next-state-horizons",
        type=int,
        nargs="+",
        default=None,
        help="ticks ahead the next-state head predicts, e.g. 1 4 16 32 (a fresh model's; "
        "default: ModelConfig.next_state_horizons)",
    )
    parser.add_argument(
        "--attention-scales-with-keys",
        action="store_true",
        help="ModelConfig.attention_scales_with_keys (a fresh model's; off by default)",
    )
    parser.add_argument(
        "--wandb",
        choices=wandb_log.MODES,
        default="online",
        help="W&B logging (lean.wandb_log; offline when not logged in; off without --out)",
    )
    parser.add_argument(
        "--recurrence",
        choices=RECURRENCES,
        default=None,
        help="a fresh model's recurrent cell (default: ModelConfig.recurrence)",
    )
    parser.add_argument(
        "--recurrent-width",
        type=int,
        default=None,
        help="a fresh model's recurrent branch width (default: ModelConfig.recurrent_width)",
    )
    parser.add_argument(
        "--privileged-critic",
        action="store_true",
        help="the value head also reads the true enemy state (ModelConfig.privileged_critic)",
    )
    parser.add_argument(
        "--privileged-stop-gradient",
        action="store_true",
        help=(
            "with --privileged-critic: the value head reads the trunk detached "
            "(ModelConfig.privileged_stop_gradient)"
        ),
    )
    parser.add_argument(
        "--opponent-win-rate-critic",
        action="store_true",
        help=(
            "the value head also reads the league's win rate against the game's opponent "
            "(ModelConfig.opponent_win_rate_critic)"
        ),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU threads for torch; 0: torch's default, lowered to the allowed CPUs per process",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "compile the rollout tick and the update's loss (lean.learn.compiled); "
            "--no-compile runs eagerly"
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="environment steps between checkpoints (LearnConfig.checkpoint_every)",
    )
    parser.add_argument(
        "--exploit",
        default=None,
        metavar="TARGET.pt[:ema|live|uniform]",
        help="one RL stage against this frozen target, scored against it (lean.exploit)",
    )
    parser.add_argument(
        "--exploit-store", type=Path, default=None, help="default: OUT/exploit.sqlite"
    )
    parser.add_argument(
        "--exploit-sizes",
        type=int,
        nargs=2,
        default=(4, 4),
        metavar=("LEARNER", "TARGET"),
        help="the scoring games' ships per side (default 4 4)",
    )
    parser.add_argument(
        "--exploit-games", type=int, default=1024, help="scoring games per checkpoint"
    )
    parser.add_argument(
        "--exploit-learner-weights",
        nargs="+",
        choices=exploit.WEIGHTS,
        default=["ema"],
        help="the learner's weights scored (each its own row)",
    )
    arguments = parser.parse_args()
    if arguments.exploit is not None:
        if arguments.stage == "bc":
            parser.error("--exploit is an RL stage: not with --stage bc")
        if arguments.out is None:
            parser.error("--exploit needs --out (its checkpoints and exploit.csv)")
        arguments.stage = "rl"
    if arguments.start is not None and arguments.stage != "rl":
        parser.error("--start is the checkpoint RL starts from: it needs --stage rl")
    if arguments.settings is not None and arguments.resume is not None:
        parser.error("--settings is for a fresh run: a resumed run keeps its own")
    if arguments.fork is not None:
        given = [
            name
            for name, value in (
                ("--resume", arguments.resume),
                ("--start", arguments.start),
                ("--exploit", arguments.exploit),
                ("--team-size", arguments.team_size),
                ("--auto-size", arguments.auto_size or None),
            )
            if value is not None
        ]
        if given:
            parser.error(f"--fork continues its checkpoint: not with {', '.join(given)}")
        if arguments.out is None or arguments.updates is None:
            parser.error("--fork needs --out (a new run directory) and --updates (the total)")
        if not arguments.fork.is_file():
            parser.error(f"--fork {arguments.fork}: a checkpoint file")
        if arguments.out.resolve() == arguments.fork.resolve().parent.parent:
            parser.error("--fork writes into a new run directory, not its checkpoint's")
        if any((arguments.out / "checkpoints").glob("*.pt")):
            parser.error(f"{arguments.out} has checkpoints: continue it with --resume")
    if arguments.auto_size and arguments.resume is not None:
        parser.error("--auto-size is for a fresh run: a resumed run keeps its layout")
    if arguments.privileged_critic and arguments.resume is not None:
        parser.error("--privileged-critic: a resume keeps its checkpoint's model")
    if arguments.opponent_win_rate_critic and arguments.resume is not None:
        parser.error("--opponent-win-rate-critic: a resume keeps its checkpoint's model")
    fresh_only = [
        name
        for name, given in (
            ("--next-state-horizons", arguments.next_state_horizons is not None),
            ("--attention-scales-with-keys", arguments.attention_scales_with_keys),
            ("--recurrence", arguments.recurrence is not None),
            ("--recurrent-width", arguments.recurrent_width is not None),
        )
        if given
    ]
    if fresh_only and (arguments.start is not None or arguments.resume is not None):
        parser.error(
            f"{', '.join(fresh_only)}: a fresh model's; --start and --resume take the checkpoint's"
        )

    parallel, device = data_parallel.start(arguments.device)
    try:
        train(arguments, parser, parallel, device)
    finally:
        if parallel is not None:
            parallel.finish()


def allowed_cpus() -> int:
    """The CPUs this process may use: its affinity, capped by the cgroup's CPU quota (cpu.max)
    when one is set. A rented container can see many more cores than its quota; torch's default
    thread count follows the cores, and the oversubscribed threads are throttled while the GPU
    waits."""
    cpus = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpus = min(cpus, max(1, int(quota) // int(period)))
    except OSError, ValueError:
        pass
    return cpus


def train(arguments, parser, parallel: DataParallel | None, device) -> None:
    """main's run, in this process (one of a data-parallel run's when `parallel`)."""
    rank = 0 if parallel is None else parallel.rank
    processes = 1 if parallel is None else parallel.processes
    main = rank == 0
    threads = arguments.threads or min(torch.get_num_threads(), max(1, allowed_cpus() // processes))
    if threads != torch.get_num_threads():
        torch.set_num_threads(threads)
    # Training deals use the training spawn; evaluation (lean.eval) plays the standard one.
    game_config = game.GameConfig(training_spawn=True)

    resumed = None
    if arguments.fork is not None:
        resumed, config, plan, snapshots = forked_run(arguments, parser, device, rank, processes)
        if main:
            print(
                f"fork: {arguments.fork} ({resumed['stage']} update {resumed['updates']}, "
                f"{resumed['steps']} steps) into {arguments.out}",
                flush=True,
            )
            window = resumed.get("cooldown_updates")
            if window is not None and config.learning_rate_cooldown != "off":
                print(
                    f"fork: {config.learning_rate_cooldown} learning-rate cool-down over "
                    f"{resumed['stage']} updates {window[0]}-{window[1]} to "
                    f"{config.learning_rate_cooldown_floor} x the rate",
                    flush=True,
                )
    elif arguments.resume is not None:
        path = latest_checkpoint(arguments.resume)
        resumed = load_checkpoint(path, device)
        # The run directory holds the checkpoints directory and the snapshots.
        run_directory = path.parent.parent
        snapshots = run_directory / SNAPSHOTS
        config = checkpoint_learn_config(resumed["learn_config"])
        plan = resumed_plan(resumed["plan"], run_directory)
        plan.setdefault("settings", {section: {} for section in SETTINGS_SECTIONS})
        if arguments.updates is not None:
            plan["updates"] = arguments.updates
        if plan.get("processes", 1) != processes:
            parser.error(
                f"{path} is from a run of {plan.get('processes', 1)} processes: resume it with "
                "as many"
            )
        if rank > 0:
            resumed = {**resumed, **load_checkpoint(rank_path(path, rank), device)}
        if main:
            print(
                f"resume: {path} ({resumed['stage']} update {resumed['updates']}, "
                f"{resumed['steps']} steps)",
                flush=True,
            )
    else:
        settings = (
            {section: {} for section in SETTINGS_SECTIONS}
            if arguments.settings is None
            else read_settings(arguments.settings)
        )
        if arguments.exploit is not None and arguments.start is None:
            given = [
                name
                for name, value in (
                    ("--recurrence", arguments.recurrence),
                    ("--recurrent-width", arguments.recurrent_width),
                    ("--privileged-critic", arguments.privileged_critic or None),
                    ("--opponent-win-rate-critic", arguments.opponent_win_rate_critic or None),
                    ("--next-state-horizons", arguments.next_state_horizons),
                    ("--attention-scales-with-keys", arguments.attention_scales_with_keys or None),
                    ("model settings", settings["model"] or None),
                )
                if value is not None
            ]
            if given:
                parser.error(
                    f"--exploit without --start takes the target's architecture: not with "
                    f"{', '.join(given)}"
                )
        if settings["model"] and arguments.start is not None:
            start_model = load_checkpoint(start_source(arguments.start)[0], "cpu")["model_config"]
            kept = {
                name: value
                for name, value in settings["model"].items()
                if name not in START_MODEL_FIELDS
            }
            if with_settings(start_model, kept) != start_model:
                parser.error(
                    "model settings differ from --start's checkpoint model: a different model "
                    f"needs a fresh run (from --start only {', '.join(START_MODEL_FIELDS)} may "
                    "change)"
                )
        config = with_settings(
            smoke_config() if arguments.smoke else LearnConfig(), settings["learn"]
        )
        if arguments.gradient_diagnostics_every is not None:
            config = dataclasses.replace(
                config, gradient_diagnostics_every=arguments.gradient_diagnostics_every
            )
        if arguments.diagnostics_every is not None:
            config = dataclasses.replace(config, diagnostics_every=arguments.diagnostics_every)
        # The update's shape for experiment arms (kept in the checkpoint's LearnConfig, so a
        # resume keeps it): e.g. 8,192 environments x 1 segment = the same 1,048,576 ticks.
        if arguments.segments_per_update is not None:
            config = dataclasses.replace(config, segments_per_update=arguments.segments_per_update)
        if arguments.team_size is not None:
            config = dataclasses.replace(
                config,
                team_size_minimum=arguments.team_size,
                team_size_maximum=arguments.team_size,
            )
            if arguments.team_size > CALIBRATED_TEAM_SIZE:
                print(
                    f"WARNING: --team-size {arguments.team_size}: the value supports "
                    "(LearnConfig.value_low / value_high / value_knee), the reward scales "
                    "(reward_weights, damage_unit) and the heads' priors (lean/model/priors.json) "
                    f"were measured at {CALIBRATED_TEAM_SIZE}v{CALIBRATED_TEAM_SIZE}; returns "
                    "and head targets may fall outside the supports (see the range warnings)",
                    flush=True,
                )
        if arguments.micro_batch_views is not None:
            config = dataclasses.replace(config, micro_batch_views=arguments.micro_batch_views)
        if arguments.league_spare_slots is not None:
            config = dataclasses.replace(config, league_spare_slots=arguments.league_spare_slots)
        if arguments.checkpoint_every is not None:
            config = dataclasses.replace(config, checkpoint_every=arguments.checkpoint_every)
        if arguments.exploit is not None:
            config = exploit.exploit_config(config)
        if arguments.optimiser is not None:
            config = dataclasses.replace(config, optimiser=arguments.optimiser)
        if arguments.learning_rate_decay is not None:
            config = dataclasses.replace(config, learning_rate_decay=arguments.learning_rate_decay)
        envs = arguments.envs or (4 if arguments.smoke else config.environments)
        if envs % processes:
            parser.error(f"--envs {envs} does not split evenly over {processes} processes")
        if arguments.auto_size:
            # The same update (envs x segments x ticks, the same views) laid out for this
            # machine's memory; kept in the checkpoint's LearnConfig and plan, so a resume
            # does not probe again. Before the run's seeding: the probe's draws are its own.
            config, envs = auto_layout(
                arguments,
                config,
                with_settings(game_config, settings["game"]),
                settings["model"],
                envs,
                parallel,
                device,
            )
        try:
            check_size_mix(config)
            if config.packing != "off":
                if processes > 1:
                    raise ValueError("packing does not support a data-parallel run")
                if arguments.auto_size:
                    raise ValueError("packing does not support --auto-size")
                packed_layout(config, envs)
        except ValueError as error:
            parser.error(str(error))
        updates = config.rl_updates if arguments.updates is None else arguments.updates
        if arguments.exploit is not None and arguments.updates is None:
            updates = exploit.default_updates(envs, config)
        bc_updates = config.bc_updates if arguments.bc_updates is None else arguments.bc_updates
        plan = dict(
            stage=arguments.stage,
            envs=envs,
            updates=updates,
            bc_updates=bc_updates,
            seed=arguments.seed,
            # The smoke run stays eager: on the CPU a compile costs more than the run.
            compiled=arguments.compile and not arguments.smoke,
            out=None if arguments.out is None else str(arguments.out),
            start=arguments.start,
            exploit=(
                None
                if arguments.exploit is None
                else exploit.plan_entry(arguments, Path(arguments.out))
            ),
            processes=processes,
            settings=settings,
        )
    if arguments.live_snapshots is not None:
        # A diagnostic that leaves training unchanged, so it may change on any start; the
        # checkpoints' LearnConfig keeps it for later resumes, the plan records it.
        config = dataclasses.replace(config, live_snapshots=arguments.live_snapshots)
        plan["settings"] = {
            **plan["settings"],
            "learn": {
                **plan["settings"].get("learn", {}),
                "live_snapshots": arguments.live_snapshots,
            },
        }
    # Speed-only settings change on any start; the checkpoints' LearnConfig keeps them for
    # later resumes, the plan records them (so a speed profile never overrides them). A fresh
    # run's --micro-batch-views is applied above; --auto-size's choice is recorded as explicit.
    speed = {
        "policy_step_chunks": arguments.policy_step_chunks,
        "stream_rollout": arguments.stream_rollout,
        "micro_batch_views": (
            config.micro_batch_views if arguments.auto_size else arguments.micro_batch_views
        ),
    }
    speed = {name: value for name, value in speed.items() if value is not None}
    for name in ("micro_batch_views", "policy_step_chunks"):
        if name in speed and speed[name] < 1:
            parser.error(f"--{name.replace('_', '-')} is at least 1")
    if speed:
        config = dataclasses.replace(config, **speed)
        plan["settings"] = {
            **plan["settings"],
            "learn": {**plan["settings"].get("learn", {}), **speed},
        }
    out = None if plan["out"] is None else Path(plan["out"])
    compiled = plan["compiled"]
    game_config = with_settings(game_config, plan["settings"]["game"])
    generator = torch.Generator(device=device).manual_seed(
        plan["seed"] + GENERATOR_SEED_OFFSET + rank * RANK_SEED_STRIDE
    )
    deals = torch.Generator(device=device).manual_seed(
        plan["seed"] + DEAL_SEED_OFFSET + rank * RANK_SEED_STRIDE
    )

    torch.manual_seed(plan["seed"])
    fresh = fresh_model_config(arguments, game_config, config, plan["settings"]["model"])
    exploiting = plan.get("exploit")
    target = None
    if exploiting is not None:
        target = exploit.load_target(exploiting["target"], exploiting["weights"], device)
        # From scratch the learner takes the target's architecture.
        fresh = target.config
    policy = model.Policy(fresh if resumed is None else resumed["model_config"]).to(device)
    stages = {"all": ("bc", "rl"), "bc": ("bc",), "rl": ("rl",)}[plan["stage"]]
    planned = {"bc": plan["bc_updates"], "rl": plan["updates"]}
    if resumed is not None:
        stages = stages[stages.index(resumed["stage"]) :]
    elif plan["start"] is not None:
        start_path, start_weights = start_source(plan["start"])
        checkpoint = load_checkpoint(start_path, device)
        start_config = start_model_config(
            checkpoint["model_config"], arguments, plan["settings"]["model"], config, game_config
        )
        policy = model.Policy(start_config).to(device)
        weights = fresh_optional_modules(
            policy_weights(checkpoint, start_weights or config.handoff),
            checkpoint["model_config"],
            policy,
        )
        policy.load_state_dict(weights)
    if policy.config.privileged_stop_gradient and not policy.config.privileged_critic:
        parser.error(
            "privileged_stop_gradient (--privileged-stop-gradient) needs the privileged critic"
        )
    config, speed_entry = applied_speed_profile(
        arguments, config, policy.config, game_config, plan, plan["envs"] // processes, device
    )
    if main and speed_entry is not None:
        print(speed_line(speed_entry), flush=True)
    if parallel is not None:
        # Every process starts from rank 0's weights; the other ranks' default generators (the
        # compiled rollout's draws) then take their own seeds.
        parallel.broadcast_module(policy)
        if rank > 0:
            torch.manual_seed(plan["seed"] + rank * RANK_SEED_STRIDE)
    if policy.config.value_levels != len(config.level_names):
        raise ValueError(
            f"the policy's critic has {policy.config.value_levels} levels, the learner trains "
            f"{config.level_names} (LearnConfig.objective_levels, single_critic): a checkpoint "
            "from before the objective levels were optional has 5; a single critic has 1"
        )
    needed = config.aggression_model_fields
    held = {name: getattr(policy.config, name) for name in needed}
    if held != needed:
        raise ValueError(
            f"the policy's dial inputs are {held} and the learner's dial (aggression_dial "
            f"{config.aggression_dial}, aggression_mode {config.aggression_mode!r}) needs "
            f"{needed} (a checkpoint's model keeps its own; start a fresh run or --start to "
            "change it)"
        )
    target_network = None
    score = None
    if target is not None:
        target_network = exploit.target_weights(target, policy)
        del target
        if main:
            score = exploit.Scoring(exploiting, out, device, plan["seed"], compiled, game_config)
    if main:
        print(
            f"model: recurrence {policy.config.recurrence}, width {policy.config.width}, state "
            f"width {policy.config.state_width}, "
            f"parameters {model.parameter_counts(policy.config)}",
            flush=True,
        )

    stop = StopRequest()
    try:
        for name in stages:
            # A stop between stages ends the run on every process together.
            stopping = stop.requested is not None
            if parallel is not None:
                stopping = parallel.any(stopping)
            if stopping:
                if main:
                    print(f"stopped before the {name} stage", flush=True)
                break
            if resumed is not None and name == resumed["stage"]:
                stage = restored_stage(
                    resumed,
                    config,
                    policy,
                    generator,
                    planned[name],
                    snapshots,
                    out,
                    parallel,
                    deals,
                )
            else:
                stage = new_stage(
                    name,
                    planned[name],
                    config,
                    game_config,
                    policy,
                    plan["envs"] // processes,
                    generator,
                    target_network,
                    parallel,
                    deals,
                )
            log = wandb_log.WandbLog(
                arguments.wandb if main else "off",
                out,
                name,
                run_config(name, config, policy, game_config, plan, out),
            )
            # The machine, power profile and (at the end) peak memory of this start.
            machine = MachineRecord(
                out if main else None, device, name, stage.steps, speed=speed_entry
            )
            try:
                averages = run_stage(
                    stage,
                    config,
                    game_config,
                    policy,
                    generator,
                    compiled,
                    out,
                    plan,
                    stop,
                    log,
                    score,
                    parallel,
                    deals,
                    machine,
                )
            finally:
                log.finish()
                machine.finish(stage.steps)
            if averages is None:
                break
            if name == "bc":
                policy.load_state_dict(averages.weights(config.handoff, policy))
    finally:
        stop.restore()


def applied_speed_profile(
    arguments, config: LearnConfig, model_config, game_config, plan: dict, environments: int, device
) -> tuple[LearnConfig, dict | None]:
    """(config with this GPU's speed profile applied, the machine record's `speed` entry;
    lean.learn.speed_profile). On a GPU the profile of its model and the run's shape key, when
    one exists and --speed-profile is on, sets the speed-only fields the run's settings do not
    name (plan["settings"]["learn"]: the settings file, a fork's settings and the speed flags of
    any start). On the CPU: the config unchanged and no entry."""
    if torch.device(device).type != "cuda":
        return config, None
    key = speed_profile.shape_key(config, model_config, game_config, environments)
    explicit = set(plan["settings"].get("learn", {})) & set(speed_profile.SPEED_FIELDS)
    path, profile = None, None
    if arguments.speed_profile:
        candidate = speed_profile.profile_path(gpu_description(torch.device(device))[0], key)
        profile = speed_profile.read_profile(candidate)
        path = candidate if profile is not None else None
    config, sources = speed_profile.resolve(config, explicit, profile)
    entry = speed_profile.speed_entry(config, key, path, sources)
    entry["enabled"] = bool(arguments.speed_profile)
    return config, entry


def speed_line(entry: dict) -> str:
    """The one line a start prints about its speed-only settings and their profile."""
    values = " ".join(
        f"{name} {entry[name]} ({entry['sources'][name]})" for name in speed_profile.SPEED_FIELDS
    )
    if entry["profile"] is not None:
        where = f"profile {entry['profile']}"
    elif not entry["enabled"]:
        where = "profile off (--no-speed-profile)"
    else:
        where = f"no profile for shape key {entry['shape_key']}"
    return f"speed: {values}; {where}"


def run_config(stage: str, config: LearnConfig, policy, game_config, plan: dict, out) -> dict:
    """The W&B run's config: the three configs, the plan (paths as directory names), the
    stage and the commit."""
    shown = dict(plan)
    for key in ("out", "start"):
        if shown.get(key) is not None:
            shown[key] = Path(shown[key]).name
    return wandb_log.as_config(
        dict(
            stage=stage,
            seed=plan["seed"],
            commit=wandb_log.commit(),
            run_directory=None if out is None else Path(out).resolve().name,
            plan=shown,
            learn=config,
            model=policy.config,
            game=game_config,
        )
    )


if __name__ == "__main__":
    main()
