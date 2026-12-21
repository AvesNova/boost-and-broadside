"""v2's reward levels as lean computes them (v2 src/bnb/learn/rewards.py at 4cfd1e86), split into
the halves a team gains and pays, the aggression dial's scales, and the value supports' range
monitoring."""

import pytest
import torch

from lean import game, scripted
from lean.contract import LEVEL_NAMES, OBJECTIVE_LEVEL_NAMES, OWN_LEVEL_NAMES
from lean.learn import LearnConfig, rewards, value_centres, value_knees
from lean.learn.returns import usage_counts, usage_flags, usage_metrics
from lean.learn.rewards import (
    TickEvents,
    aggression_scales,
    blank_ledger,
    enemy_team_share,
    reward_step,
    tick_events,
)
from lean.model import ModelConfig

CONFIG = LearnConfig()
LEVELS = len(CONFIG.level_names)  # the levels that train (the objective levels off)
# Indices on the rewards' level axis.
DEALT, TAKEN, KILL_LEVEL, DEATH, OUTCOME = (
    CONFIG.level(name) for name in ("damage_dealt", "damage_taken", "kill", "death", "outcome")
)
PAIRS = ((DEALT, TAKEN), (KILL_LEVEL, DEATH))  # each gain with the payment it pairs with
WEIGHT = dict(zip(LEVEL_NAMES, CONFIG.reward_weights, strict=True))
KILL = WEIGHT["kill"]
DAMAGE_POINT = WEIGHT["damage_dealt"] / CONFIG.damage_unit
# 2v2 in one environment: slots 0 and 1 are team 0, slots 2 and 3 team 1.
TEAM = torch.tensor([[0, 0, 1, 1]])


def events(
    raw=None,
    boundary=None,
    lost=None,
    restored=None,
    died=(),
    done=False,
    result=-1,
    present=None,
    fallen=(),
):
    """One tick's events of the 2v2 environment; raw as {(attacker, target): damage};
    `fallen` the slots dead before the tick."""
    matrix = torch.zeros(1, 4, 4)
    for (attacker, target), amount in (raw or {}).items():
        matrix[0, attacker, target] = amount

    def per_ship(values):
        tensor = torch.zeros(1, 4)
        for slot, amount in (values or {}).items():
            tensor[0, slot] = amount
        return tensor

    dead = torch.zeros(1, 4, dtype=torch.bool)
    dead[0, list(died)] = True
    win_loss = torch.tensor([[float(result == 0), float(result == 1)]])
    present = torch.ones(1, 4, dtype=torch.bool) if present is None else present
    living = present.clone()
    living[0, list(fallen)] = False
    return TickEvents(
        raw=matrix,
        boundary=per_ship(boundary),
        shield_lost=per_ship(lost),
        shield_restored=per_ship(restored),
        died=dead,
        done=torch.tensor([done]),
        win_loss=win_loss,
        present=present,
        living=living,
    )


def test_damage_and_kill_death_are_zero_sum_with_the_ledger_and_unequal_teams():
    """Guards v2's pairing: every amount one team earns is charged to the other (damage
    dealt and taken, recharge and charge-back, friendly fire and its refund, boundary
    losses, kills, ally kills, boundary deaths), over ticks that carry the ledger, with a
    benched slot (3v2 in five slots, the fifth out of the match) and dead ships (team payments
    go to the living)."""
    generator = torch.Generator().manual_seed(0)
    envs, slots = 64, 6
    team = torch.tensor([0, 0, 0, 1, 1, 1]).expand(envs, slots)
    present = torch.tensor([True, True, True, True, True, False]).expand(envs, slots)
    ledger = blank_ledger(envs, slots)
    for _ in range(20):
        raw = torch.rand(envs, slots, slots, generator=generator) * (
            torch.rand(envs, slots, slots, generator=generator) < 0.2
        )
        raw = raw * ~torch.eye(slots, dtype=torch.bool) * present[:, :, None] * present[:, None, :]
        boundary = (
            torch.rand(envs, slots, generator=generator)
            * (torch.rand(envs, slots, generator=generator) < 0.2)
            * present
        )
        total = raw.sum(1) + boundary
        lost = total * torch.rand(envs, slots, generator=generator)
        restored = torch.rand(envs, slots, generator=generator) * (total == 0) * present
        died = (torch.rand(envs, slots, generator=generator) < 0.05) & present
        done = torch.rand(envs, generator=generator) < 0.05
        living = present & (torch.rand(envs, slots, generator=generator) < 0.7)
        tick = TickEvents(
            raw * 50,
            boundary * 50,
            lost * 50,
            restored * 20,
            died,
            done,
            torch.zeros(envs, 2),
            present,
            living,
        )
        reward, ledger = reward_step(CONFIG, ledger, tick, team)
        for gain, payment in PAIRS:
            assert (reward[..., gain] + reward[..., payment]).sum(-1).abs().max() < 1e-4
            for side in (0, 1):  # a team's gain is the other team's payment
                gained = (reward[..., gain] * (team == side)).sum(-1)
                paid = (reward[..., payment] * (team == 1 - side)).sum(-1)
                assert (gained + paid).abs().max() < 1e-4
        assert (reward[:, 5] == 0).all()  # the benched slot is rewarded nothing


def test_outcome_pays_every_ship_of_both_teams_on_the_last_tick():
    """Guards v2's outcome: +1 to the winners and -1 to the losers times the weight, the
    dead included, only on the tick the match ends; a draw pays nothing; the teams' sums
    cancel when the teams are equal."""
    ledger = blank_ledger(1, 4)
    won, _ = reward_step(CONFIG, ledger, events(done=True, result=1, died=(3,)), TEAM)
    assert torch.equal(won[0, :, OUTCOME], torch.tensor([-1.0, -1.0, 1.0, 1.0]) * WEIGHT["outcome"])
    assert won[0, :, OUTCOME].sum() == 0
    drawn, _ = reward_step(CONFIG, ledger, events(done=True, result=2), TEAM)
    assert (drawn[..., OUTCOME] == 0).all()
    running, _ = reward_step(CONFIG, ledger, events(done=False, result=-1), TEAM)
    assert (running[..., OUTCOME] == 0).all()
    absent = torch.tensor([[True, True, True, False]])
    benched, _ = reward_step(CONFIG, ledger, events(done=True, result=0, present=absent), TEAM)
    assert benched[0, 3, OUTCOME] == 0 and benched[0, 2, OUTCOME] == -WEIGHT["outcome"]


def test_a_kill_is_shared_by_the_final_hit_and_the_outstanding_damage():
    """Guards v2's kill credit: half by the killing tick's raw hits, half by the ledger's
    outstanding damage, so an earlier attacker gets an assist; the dead ship pays one death."""
    ledger = blank_ledger(1, 4)
    first, ledger = reward_step(CONFIG, ledger, events(raw={(0, 2): 40.0}, lost={2: 40.0}), TEAM)
    assert torch.allclose(first[0, :, DEALT], torch.tensor([40.0, 0.0, 0.0, 0.0]) * DAMAGE_POINT)
    assert torch.allclose(first[0, :, TAKEN], torch.tensor([0.0, 0.0, -40.0, 0.0]) * DAMAGE_POINT)
    assert ledger.ships[0, 0, 2] == 40.0
    # Ship 2's shield is empty: ship 1's hit kills it and takes no shield.
    kill, ledger = reward_step(CONFIG, ledger, events(raw={(1, 2): 30.0}, died=(2,)), TEAM)
    assert torch.allclose(kill[0, :, KILL_LEVEL], torch.tensor([0.5, 0.5, 0.0, 0.0]) * KILL)
    assert torch.allclose(kill[0, :, DEATH], torch.tensor([0.0, 0.0, -1.0, 0.0]) * KILL)
    assert (ledger.ships[0, :, 2] == 0).all()  # the dead ship's column is cleared


def test_the_last_hit_takes_the_whole_kill_when_nothing_is_outstanding():
    ledger = blank_ledger(1, 4)
    kill, _ = reward_step(CONFIG, ledger, events(raw={(1, 2): 30.0}, died=(2,)), TEAM)
    assert torch.allclose(kill[0, :, KILL_LEVEL], torch.tensor([0.0, 1.0, 0.0, 0.0]) * KILL)
    assert torch.allclose(kill[0, :, DEATH], torch.tensor([0.0, 0.0, -1.0, 0.0]) * KILL)


def test_an_ally_kill_blames_the_shooter_and_pays_the_other_team_twice():
    ledger = blank_ledger(1, 4)
    kill, _ = reward_step(CONFIG, ledger, events(raw={(0, 1): 30.0}, died=(1,)), TEAM)
    # Ship 1 dies (-1), ship 0 is blamed (-1), both on death; the other team shares +2 (kill).
    assert torch.allclose(kill[0, :, DEATH], torch.tensor([-1.0, -1.0, 0.0, 0.0]) * KILL)
    assert torch.allclose(kill[0, :, KILL_LEVEL], torch.tensor([0.0, 0.0, 1.0, 1.0]) * KILL)


def test_a_boundary_death_pays_the_other_team():
    ledger = blank_ledger(1, 4)
    death, _ = reward_step(CONFIG, ledger, events(boundary={2: 5.0}, died=(2,)), TEAM)
    assert torch.allclose(death[0, :, KILL_LEVEL], torch.tensor([0.5, 0.5, 0.0, 0.0]) * KILL)
    assert torch.allclose(death[0, :, DEATH], torch.tensor([0.0, 0.0, -1.0, 0.0]) * KILL)


def test_team_payments_go_to_the_living_only():
    """A boundary death and friendly fire pay the other team's living ships only
    (correctness-review-2026-11-28 finding 6): ship 3 died earlier, so ship 2 takes all."""
    ledger = blank_ledger(1, 4)
    death, _ = reward_step(CONFIG, ledger, events(boundary={0: 5.0}, died=(0,), fallen=(3,)), TEAM)
    assert torch.allclose(death[0, :, DEATH], torch.tensor([-1.0, 0.0, 0.0, 0.0]) * KILL)
    assert torch.allclose(death[0, :, KILL_LEVEL], torch.tensor([0.0, 0.0, 1.0, 0.0]) * KILL)
    fire, _ = reward_step(
        CONFIG, ledger, events(raw={(0, 1): 10.0}, lost={1: 10.0}, fallen=(3,)), TEAM
    )
    assert torch.allclose(fire[0, :, TAKEN], torch.tensor([-10.0, -10.0, 0.0, 0.0]) * DAMAGE_POINT)
    assert torch.allclose(fire[0, :, DEALT], torch.tensor([0.0, 0.0, 20.0, 0.0]) * DAMAGE_POINT)


def test_recharge_refunds_the_target_and_charges_back_the_attacker():
    """Guards v2's damage ledger: healed damage is taken back from whoever dealt it."""
    ledger = blank_ledger(1, 4)
    _, ledger = reward_step(CONFIG, ledger, events(raw={(0, 2): 50.0}, lost={2: 50.0}), TEAM)
    heal, ledger = reward_step(CONFIG, ledger, events(restored={2: 20.0}), TEAM)
    assert torch.allclose(heal[0, :, DEALT], torch.tensor([-20.0, 0.0, 0.0, 0.0]) * DAMAGE_POINT)
    assert torch.allclose(heal[0, :, TAKEN], torch.tensor([0.0, 0.0, 20.0, 0.0]) * DAMAGE_POINT)
    assert torch.isclose(ledger.ships[0, 0, 2], torch.tensor(30.0))


def test_friendly_fire_blames_the_shooter_and_pays_the_other_team_twice():
    ledger = blank_ledger(1, 4)
    hit, _ = reward_step(CONFIG, ledger, events(raw={(0, 1): 20.0}, lost={1: 20.0}), TEAM)
    assert torch.allclose(hit[0, :, TAKEN], torch.tensor([-20.0, -20.0, 0.0, 0.0]) * DAMAGE_POINT)
    assert torch.allclose(hit[0, :, DEALT], torch.tensor([0.0, 0.0, 20.0, 20.0]) * DAMAGE_POINT)


@pytest.mark.parametrize("objective_levels", [False, True])
def test_the_objective_levels_exist_only_when_on_and_are_zero_in_elimination(objective_levels):
    """LearnConfig.objective_levels: off (the default), the rewards have the damage and kill
    halves and the outcome; on, all seven, the objective levels zero (no mode pays them yet);
    the other levels the same either way."""
    config = LearnConfig(objective_levels=objective_levels)
    happened = events(raw={(0, 2): 50.0}, lost={2: 50.0}, died=(2,), done=True, result=0)
    reward, _ = reward_step(config, blank_ledger(1, 4), happened, TEAM)
    default, _ = reward_step(CONFIG, blank_ledger(1, 4), happened, TEAM)
    levels = len(LEVEL_NAMES) - (0 if objective_levels else len(OBJECTIVE_LEVEL_NAMES))
    assert reward.shape[-1] == levels == len(config.level_names)
    for name in ("objective_progress", "objective"):
        assert (name in config.level_names) == objective_levels
        if objective_levels:
            assert (reward[..., config.level(name)] == 0).all()
    for name in ("damage_dealt", "damage_taken", "kill", "death", "outcome"):
        assert (reward[..., config.level(name)] != 0).any()
        assert torch.equal(reward[..., config.level(name)], default[..., CONFIG.level(name)])


@pytest.mark.slow
def test_the_real_game_gives_zero_sum_levels():
    """Guards tick_events, the bridge from lean.game's StepOut: with the scripted agent on
    both teams each pair of halves still cancels over the ships every tick."""
    generator = torch.Generator().manual_seed(2)
    game_config = game.GameConfig()
    envs = 8
    state = game.reset(game_config, envs, torch.full((envs, 2), 2), generator, "cpu")
    slots = state.exists.shape[1]
    scripted_config = scripted.ScriptedConfig()
    persona = scripted.personas(scripted_config, envs, slots, generator, "cpu", 0.0)
    ledger = blank_ledger(envs, slots)
    paid = torch.zeros(LEVELS)
    for _ in range(300):
        uniforms = scripted.draw_uniforms(envs, slots, generator, "cpu")
        action = scripted.act(scripted_config, state, None, persona, uniforms)
        next_state, step_out = game.step(
            game_config, state, action, game.draw_noise(game_config, envs, slots, generator, "cpu")
        )
        reward, ledger = reward_step(CONFIG, ledger, tick_events(step_out, state), state.team)
        for gain, payment in PAIRS:
            assert (reward[..., gain] + reward[..., payment]).sum(-1).abs().max() < 1e-4
        paid += reward.abs().sum((0, 1))
        fresh = game.deal(game_config, envs, slots, torch.full((envs, 2), 2), generator, "cpu")
        state = game.take_deal(next_state, step_out.done, fresh)
    assert paid[DEALT] > 0 and paid[TAKEN] > 0  # the scripted agents fought


def test_range_monitoring_flags_clamped_and_narrow_targets():
    """Guards the supports' watch: a target beyond the outermost centres counts as
    clamped and raises the warning; targets in a few middle bins raise the narrow one,
    except on a level that paid no reward."""
    config = LearnConfig(objective_levels=True)  # an objective level that paid nothing
    level = {name: config.level(name) for name in config.level_names}
    low, high = config.per_level(config.value_low), config.per_level(config.value_high)
    centres = value_centres(config, ModelConfig().value_bins)
    mask = torch.ones(8, 2, 3, dtype=torch.bool)
    reward = torch.zeros(8, 2, 3, len(level))
    for name in ("damage_dealt", "damage_taken", "kill", "death", "outcome"):
        reward[..., level[name]] = 1.0
    spread = torch.linspace(0.0, 1.0, 48).view(8, 2, 3)
    target = torch.zeros(8, 2, 3, len(level))
    for name in ("damage_dealt", "damage_taken", "kill", "death"):  # inside the support
        index = level[name]
        target[..., index] = low[index] + spread * (high[index] - low[index])
    kill = level["kill"]
    target[0, 0, 0, kill] = 10 * high[kill]  # one far outside: 1 in 48
    target[..., level["outcome"]] = 0.01 * spread  # all in the middle bin or two
    target[..., level["objective"]] = 0.01 * spread  # narrow, but the level paid nothing
    paid = (reward != 0).flatten(0, -2).any(0)  # as the update reads it from the rollout
    counts = usage_counts(target, mask, centres, value_knees(config))
    usage = usage_metrics(usage_flags(counts, paid, config).tolist(), config.level_names)
    assert usage["range_clamped_kill"] == pytest.approx(1 / 48)
    assert usage["range_warning_clamped_kill"] == 1.0
    assert usage["range_clamped_death"] == 0.0 and usage["range_warning_clamped_death"] == 0.0
    assert usage["range_clamped_damage_dealt"] == 0.0
    assert usage["range_warning_narrow_damage_dealt"] == 0.0
    assert usage["range_warning_narrow_outcome"] == 1.0
    assert usage["range_warning_narrow_objective"] == 0.0


def test_the_single_critic_reward_is_the_weighted_sum_of_the_rewarded_levels():
    """LearnConfig.single_critic: one level ("total"), each tick's reward the sum of the
    default run's weighted damage and kill halves and outcome rewards."""
    config = LearnConfig(single_critic=True)
    assert config.level_names == ("total",) and config.reward_level_names == CONFIG.level_names
    happened = events(raw={(0, 2): 50.0}, lost={2: 50.0}, died=(2,), done=True, result=0)
    reward, ledger = reward_step(config, blank_ledger(1, 4), happened, TEAM)
    default, default_ledger = reward_step(CONFIG, blank_ledger(1, 4), happened, TEAM)
    assert reward.shape == default.shape[:-1] + (1,)
    assert (default != 0).any(-1).all()  # every level paid something on some ship
    assert torch.allclose(reward[..., 0], default.sum(-1))
    assert torch.equal(ledger.ships, default_ledger.ships)


# The damage and kill_death levels as one level each, before their split into halves (core at
# eefff2b8): the reference the halves' weighted sum must reproduce. Built on the module's own
# helpers; only the two levels' sums are written out here.
def reference_levels(ledger, events, team):
    """(damage in points, kill_death, the next ledger's ships) of one tick, v2's two levels."""
    raw, present, living = events.raw, events.present, events.living
    hit = rewards._column_total(raw)[..., 0, :]
    total = hit + events.boundary
    lost = torch.where(total > 0.0, events.shield_lost / torch.where(total > 0.0, total, 1.0), 0.0)
    combat_applied, boundary_applied = hit * lost, events.boundary * lost
    ships = ledger.ships + rewards._shares(raw) * combat_applied[..., None, :]
    boundary_row = (ledger.boundary + boundary_applied)[..., None, :]
    combat_death = events.died & (hit > 0.0)
    boundary_death = events.died & ~combat_death
    raw_share = rewards._shares(raw)
    ledger_total = rewards._column_total(ships)
    held = torch.where(ledger_total > 0.0, rewards._shares(ships, ledger_total), raw_share)
    share = combat_death[..., None, :] * (0.5 * raw_share + 0.5 * held)
    enemies = rewards._enemies(team)
    ally_share = torch.where(enemies, 0.0, share)
    kill = torch.where(enemies, share, 0.0).sum(-1)
    unforced = enemy_team_share(boundary_death + 2.0 * ally_share.sum(-2), team, present, living)
    death = (combat_death | boundary_death).to(share.dtype)
    kill_death = kill - death - ally_share.sum(-1) + unforced
    restored = events.shield_restored
    deficit = (rewards._column_total(ships) + boundary_row)[..., 0, :]
    attributed, unattributed, _ = rewards.attribute_recharge(ships, restored, deficit)
    applied = rewards._shares(raw) * combat_applied[..., None, :]
    ally_applied = torch.where(enemies, 0.0, applied).sum(-1)
    ally_attributed = torch.where(enemies, 0.0, attributed).sum(-1)
    enemy_attributed = torch.where(enemies, attributed, 0.0).sum(-1)
    unforced = 2.0 * ally_applied + boundary_applied - unattributed - 2.0 * ally_attributed
    damage = (
        -(combat_applied + boundary_applied)
        + torch.where(enemies, applied, 0.0).sum(-1)
        - ally_applied
        + restored
        - enemy_attributed
        + ally_attributed
        + enemy_team_share(unforced, team, present, living)
    )
    return damage, kill_death


@pytest.mark.slow
@pytest.mark.parametrize("size", [1, 2])
def test_the_halves_sum_to_the_levels_they_split_on_real_game_ticks(size):
    """Guards the split: on real game ticks (the scripted agent on both teams, finished games
    re-dealt) the weighted halves sum to the weighted damage and
    kill_death levels they replace (to float rounding), each pair at its parent's weight; the
    per-tick weighted sum of every level equals the old one; with equal weights the whole
    reward is zero-sum between the teams but for the outcome's, which is zero-sum too."""
    generator = torch.Generator().manual_seed(size)
    game_config = game.GameConfig()
    envs = 4
    sizes = torch.full((envs, 2), size)
    state = game.reset(game_config, envs, sizes, generator, "cpu")
    slots = state.exists.shape[1]
    scripted_config = scripted.ScriptedConfig()
    persona = scripted.personas(scripted_config, envs, slots, generator, "cpu", 0.5)
    ledger = blank_ledger(envs, slots)
    halves = len(OWN_LEVEL_NAMES)  # the damage and kill halves: the levels that lead
    events_seen = torch.zeros(halves)
    for _ in range(1200):
        uniforms = scripted.draw_uniforms(envs, slots, generator, "cpu")
        action = scripted.act(scripted_config, state, None, persona, uniforms)
        noise = game.draw_noise(game_config, envs, slots, generator, "cpu")
        next_state, step_out = game.step(game_config, state, action, noise)
        events = tick_events(step_out, state)
        damage, kill_death = reference_levels(ledger, events, state.team)
        reward, ledger = reward_step(CONFIG, ledger, events, state.team)
        present = events.present
        damage_weight = WEIGHT["damage_dealt"] / CONFIG.damage_unit
        old_damage = torch.where(present, damage_weight * damage, 0.0)
        old_kill_death = torch.where(present, WEIGHT["kill"] * kill_death, 0.0)
        assert torch.allclose(reward[..., DEALT] + reward[..., TAKEN], old_damage, atol=1e-5)
        assert torch.allclose(
            reward[..., KILL_LEVEL] + reward[..., DEATH], old_kill_death, atol=1e-5
        )
        old_total = old_damage + old_kill_death + reward[..., OUTCOME]
        assert torch.allclose(reward.sum(-1), old_total, atol=1e-5)
        assert reward.sum((-1, -2)).abs().max() < 1e-4  # zero-sum over both teams
        events_seen += (reward[..., :halves] != 0).flatten(0, 1).any(0).float()
        fresh = game.deal(game_config, envs, slots, sizes, generator, "cpu")
        state = game.take_deal(next_state, step_out.done, fresh)
    assert (events_seen > 0).all(), events_seen  # every half paid something


def test_the_aggression_scales_scale_gains_up_and_payments_down():
    """sqrt(a) on damage_dealt and kill, 1 / sqrt(a) on damage_taken and death, 1 on the
    outcome; a = 1 gives ones, so it changes nothing."""
    aggression = torch.tensor([1.0, 4.0, 0.25])
    scales = aggression_scales(CONFIG, aggression)
    assert torch.equal(scales[0], torch.ones(LEVELS))
    assert torch.allclose(
        scales[1, [DEALT, KILL_LEVEL, TAKEN, DEATH, OUTCOME]],
        torch.tensor([2.0, 2.0, 0.5, 0.5, 1.0]),
    )
    assert torch.allclose(
        scales[2, [DEALT, KILL_LEVEL, TAKEN, DEATH, OUTCOME]],
        torch.tensor([0.5, 0.5, 2.0, 2.0, 1.0]),
    )


def test_the_single_critic_scales_each_ship_by_its_own_dial():
    """Under the single critic the dial scales each ship's levels before the sum (the critic
    has no levels to scale later); a dial of 1 everywhere is the plain sum."""
    config = LearnConfig(single_critic=True)
    happened = events(raw={(0, 2): 50.0}, lost={2: 50.0}, died=(2,), done=True, result=0)
    per_level, _ = reward_step(CONFIG, blank_ledger(1, 4), happened, TEAM)
    aggression = torch.tensor([[2.0, 1.0, 0.5, 1.0]])
    scaled, _ = reward_step(config, blank_ledger(1, 4), happened, TEAM, aggression)
    expected = (per_level * aggression_scales(CONFIG, aggression)).sum(-1)
    assert torch.allclose(scaled[..., 0], expected)
    neutral, _ = reward_step(config, blank_ledger(1, 4), happened, TEAM, torch.ones(1, 4))
    assert torch.allclose(neutral[..., 0], per_level.sum(-1))


def test_the_reward_scaling_switch_scales_each_level_by_its_ships_dial():
    """LearnConfig.aggression_scales_rewards: each level of each ship scaled by its own dial
    (aggression_scales), the levels kept apart; a dial of 1 everywhere is the plain reward."""
    config = LearnConfig(aggression_dial=True, aggression_scales_rewards=True)
    happened = events(raw={(0, 2): 50.0}, lost={2: 50.0}, died=(2,), done=True, result=0)
    plain, _ = reward_step(CONFIG, blank_ledger(1, 4), happened, TEAM)
    aggression = torch.tensor([[2.0, 1.0, 0.5, 1.0]])
    scaled, _ = reward_step(config, blank_ledger(1, 4), happened, TEAM, aggression)
    assert torch.allclose(scaled, plain * aggression_scales(config, aggression))
    neutral, _ = reward_step(config, blank_ledger(1, 4), happened, TEAM, torch.ones(1, 4))
    assert torch.allclose(neutral, plain)
    unscaled, _ = reward_step(
        LearnConfig(aggression_dial=True), blank_ledger(1, 4), happened, TEAM, aggression
    )
    assert torch.equal(unscaled, plain)
