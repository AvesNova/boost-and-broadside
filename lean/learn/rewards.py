"""Per-ship rewards on the learner's levels (v2's src/bnb/learn/rewards.py at commit 4cfd1e86,
its damage and kill_death levels each split into the half a team gains and the half it pays).

Levels, in this order (lean.contract.LEVEL_NAMES): damage_dealt, damage_taken, kill, death,
objective_progress, objective, outcome. Every event a team earns pairs with the same amount
charged to the other team, half against half: a team's damage_dealt is the other team's
damage_taken with the sign flipped, its kill the other's death (summed over each team's
ships, every tick), and the outcome is zero-sum on its own. A ledger per environment holds
each attacker's damage to each target that has not healed; recharge charges it back, and a
kill is shared by it (assists). The objective levels are zero until a mode with objectives
exists; they have columns only with LearnConfig.objective_levels (off by default: the
rewards have the levels that train).

Which half each of v2's events lands in (the sign is the reward's):
- damage_dealt: + damage applied to an enemy (by raw impact); - its charge-back when the enemy
  recharges; + the opposing team's unforced damage paid to this team (twice its friendly
  fire, its boundary damage), - its refunds (twice the recharge of friendly-fire damage, the
  recharge of damage no ship holds).
- damage_taken: - damage the ship takes (hits and the boundary); - the blame for damage it
  deals to a team-mate; + its own recharge; + the refund of that blame when the team-mate
  recharges.
- kill: + a dead enemy's share held by the ship (half the final tick's hits, half the
  outstanding damage); + the opposing team's unforced deaths paid to this team (a boundary
  death 1, twice the share of a kill by a team-mate).
- death: - 1 for the ship's own death (in combat or at the boundary); - the share it holds
  of a dead team-mate (the blame).
- outcome: + 1 a win, - 1 a loss, on the episode's last tick.
With equal weights on the two halves of a pair their weighted sum is v2's level.

The components below are v2's functions with the same mathematics; they take any leading
axes and `team` (..., N) broadcasting against them.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from lean.contract import GAIN_LEVEL_NAMES, PAYMENT_LEVEL_NAMES
from lean.learn.config import LearnConfig


@dataclass
class Ledger:
    """Outstanding damage: ships (E, N, N) [attacker, target], each ship's damage to each
    target that has not healed; boundary (E, N), the boundary's. Each living ship's column
    plus its boundary entry is its shield deficit."""

    ships: Tensor
    boundary: Tensor


def blank_ledger(envs: int, slots: int, device=None) -> Ledger:
    """No outstanding damage."""
    return Ledger(
        ships=torch.zeros(envs, slots, slots, device=device),
        boundary=torch.zeros(envs, slots, device=device),
    )


def clear_ledger(ledger: Ledger, chosen: Tensor) -> Ledger:
    """The ledger with the environments in `chosen` (E,) bool emptied (re-dealt games)."""
    return Ledger(
        ships=torch.where(chosen[:, None, None], 0.0, ledger.ships),
        boundary=torch.where(chosen[:, None], 0.0, ledger.boundary),
    )


@dataclass
class TickEvents:
    """One tick's events in the form v2's rewards read (v2's `Events`).

    raw (E, N, N) [attacker, target]: raw hit damage of real bullets. boundary (E, N): raw
    boundary damage. shield_lost, shield_restored (E, N): what the shield lost and regained.
    died (E, N) bool, done (E,) bool, win_loss (E, 2) team 0's win and loss weights (a
    result one-hot, a draw neither). present (E, N) bool: the slot is in the match. living
    (E, N) bool: the ship is alive at the tick's start (the rows that train on the tick).
    """

    raw: Tensor
    boundary: Tensor
    shield_lost: Tensor
    shield_restored: Tensor
    died: Tensor
    done: Tensor
    win_loss: Tensor
    present: Tensor
    living: Tensor


def tick_events(step_out, state) -> TickEvents:
    """v2's events from the game's StepOut and the state at the tick's start: the
    attacker-by-target hit damage, the boundary damage and the shield's restoration come
    straight from the game (exact); the shield lost is the damage up to the shield the ship
    had."""
    alive = state.alive
    total = step_out.damage_taken
    lost = torch.where(alive, torch.minimum(state.shield, total), 0.0)
    result = step_out.result
    win_loss = torch.stack([result == 0, result == 1], -1).to(total.dtype)
    return TickEvents(
        raw=step_out.hit_damage,
        boundary=step_out.boundary_damage,
        shield_lost=lost,
        shield_restored=step_out.shield_restored,
        died=step_out.died,
        done=step_out.done,
        win_loss=win_loss,
        present=state.exists,
        living=state.alive,
    )


def _column_total(values: Tensor) -> Tensor:
    """(..., 1, N): each target's total over the rows."""
    return values.sum(-2, keepdim=True)


def _shares(values: Tensor, total: Tensor | None = None) -> Tensor:
    """values (..., N, N) as fractions of each target's column total (0 for an empty one)."""
    total = _column_total(values) if total is None else total
    return torch.where(total > 0.0, values / torch.where(total > 0.0, total, 1.0), 0.0)


def _enemies(team: Tensor) -> Tensor:
    """(..., N, N) [i, j]: ships i and j are on different teams."""
    return team[..., :, None] != team[..., None, :]


def attribute_recharge(
    ledger: Tensor, recharge: Tensor, deficit: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Recharge (..., N) attributed pro rata over the ledger's rows (..., rows, N), with the
    fraction min(recharge / deficit, 1). Returns (attributed (..., rows, N), unattributed
    (..., N), the ledger less the attributed)."""
    positive = deficit > 0.0
    fraction = torch.where(
        positive, (recharge / torch.where(positive, deficit, 1.0)).clamp_max(1.0), 0.0
    )
    attributed = ledger * fraction[..., None, :]
    return attributed, recharge - _column_total(attributed)[..., 0, :], ledger - attributed


def enemy_team_share(value: Tensor, team: Tensor, present: Tensor, living: Tensor) -> Tensor:
    """Each ship's value (..., N) paid to the opposing team, split over that team's living
    ships (`living`, alive at the tick's start; a dead ship's share would never train): each
    receives the other team's total over its team's living count. A team with no living
    ship (not reached in play: its elimination ended the match) splits over its present
    ships, so the sums stay zero; a slot out of the match receives none."""
    enemies = _enemies(team)
    total = torch.where(enemies, value[..., None, :], 0.0).sum(-1)
    living = living & present
    living_size = (~enemies & living[..., None, :]).sum(-1)
    receives = torch.where(living_size > 0, living, present)
    size = (~enemies & receives[..., None, :]).sum(-1).clamp_min(1)
    return torch.where(receives, total / size, 0.0)


def outcome_reward(team: Tensor, win_loss: Tensor, done: Tensor) -> Tensor:
    """(..., N): on done environments each ship's team's win weight less its loss weight,
    the living and the dead alike (+1 a win, -1 a loss, 0 a draw). win_loss (..., 2) is
    team 0's; team 1's is it flipped."""
    win, loss = torch.where(done[..., None], win_loss, 0.0)[..., None, :].unbind(-1)
    on_team0 = team == 0
    return torch.where(on_team0, win, loss) - torch.where(on_team0, loss, win)


def kill_death_rewards(
    team, combat_death, boundary_death, raw, ledger, present, living
) -> tuple[Tensor, Tensor]:
    """(kill, death), each (..., N): v2's kill, unforced, death and ally kill events, the
    gains in `kill`, the payments in `death` (negative).

    Death -1 (in combat or at the boundary). A dead ship's kill is shared half by the final
    tick's raw hits and half by the ledger's outstanding damage (by the hits alone when
    nothing is outstanding), so assists earn a share. Shares held by enemies are kills;
    shares held by allies blame them (-share, death) and pay the opposing team twice (kill).
    A boundary death pays the opposing team 1 (kill).
    """
    raw_share = _shares(raw)
    ledger_total = _column_total(ledger)
    held = torch.where(ledger_total > 0.0, _shares(ledger, ledger_total), raw_share)
    share = combat_death[..., None, :] * (0.5 * raw_share + 0.5 * held)
    enemies = _enemies(team)
    ally_share = torch.where(enemies, 0.0, share)
    kill = torch.where(enemies, share, 0.0).sum(-1)
    unforced = enemy_team_share(boundary_death + 2.0 * ally_share.sum(-2), team, present, living)
    died = (combat_death | boundary_death).to(share.dtype)
    return kill + unforced, -died - ally_share.sum(-1)


def damage_rewards(
    team,
    combat_applied,
    boundary_applied,
    raw,
    recharge,
    recharge_attributed,
    unattributed,
    present,
    living,
) -> tuple[Tensor, Tensor]:
    """(dealt, taken), each (..., N) in damage points: v2's dealt, charge-back and unforced
    events in `dealt`; its taken, friendly fire, recharge and refund events in `taken`.

    Applied damage is split over its attackers by raw impact. Damage to an enemy pays the
    shooter (dealt); to an ally it blames the shooter (taken) and pays the opposing team twice
    (dealt). Recharge refunds the target (taken), charges back each enemy attacker pro rata
    (dealt) and refunds each ally attacker's blame (taken; the opposing team's double pay is
    taken back, dealt). Boundary damage pays, and its unattributed healing charges, the
    opposing team (dealt).
    """
    applied = _shares(raw) * combat_applied[..., None, :]
    enemies = _enemies(team)
    ally_applied = torch.where(enemies, 0.0, applied).sum(-1)
    ally_attributed = torch.where(enemies, 0.0, recharge_attributed).sum(-1)
    enemy_attributed = torch.where(enemies, recharge_attributed, 0.0).sum(-1)
    unforced = 2.0 * ally_applied + boundary_applied - unattributed - 2.0 * ally_attributed
    dealt = (
        torch.where(enemies, applied, 0.0).sum(-1)
        - enemy_attributed
        + enemy_team_share(unforced, team, present, living)
    )
    taken = -(combat_applied + boundary_applied) - ally_applied + recharge + ally_attributed
    return dealt, taken


def aggression_scales(config: LearnConfig, aggression: Tensor) -> Tensor:
    """(..., LEVELS) the aggression dial's factor on each rewarded level (the levels of
    LearnConfig.reward_level_names) for a dial `aggression` (...,) > 0: sqrt(a) on the gains
    (lean.contract.GAIN_LEVEL_NAMES), 1 / sqrt(a) on the payments (PAYMENT_LEVEL_NAMES), 1 on
    the rest; a = 1 gives ones. In LearnConfig.aggression_mode "levels" `aggression` is
    (..., K), a weight per level of aggression_varied_levels, each varied level's factor its
    weight and 1 on the rest."""
    if config.aggression_mode == "levels":
        varied = config.aggression_varied_levels
        one = torch.ones_like(aggression[..., :1])
        return torch.cat(
            [
                aggression[..., varied.index(name), None] if name in varied else one
                for name in config.reward_level_names
            ],
            -1,
        )
    root = aggression.sqrt()[..., None]
    columns = []
    for name in config.reward_level_names:
        if name in GAIN_LEVEL_NAMES:
            columns.append(root)
        elif name in PAYMENT_LEVEL_NAMES:
            columns.append(1.0 / root)
        else:
            columns.append(torch.ones_like(root))
    return torch.cat(columns, -1)


def reward_step(
    config: LearnConfig,
    ledger: Ledger,
    events: TickEvents,
    team: Tensor,
    aggression: Tensor | None = None,
) -> tuple[Tensor, Ledger]:
    """Rewards of one tick, (E, N, LEVELS) float32 for every ship of both teams on the critic's
    levels (LearnConfig.level_names), weighted (damage per `damage_unit` points): the rewarded
    levels, or under LearnConfig.single_critic their weighted sum as the one level; and the
    ledger after the tick (v2's reward_step). `aggression` (E, N), each ship's dial
    (LearnConfig.aggression_dial; (E, N, K) weights in "levels" mode), or None: with
    LearnConfig.rewards_scaled_by_aggression (aggression_scales_rewards, or the single
    critic) each ship's levels are scaled by its
    own dial (aggression_scales), before the sum under the single critic; otherwise the
    rewards stay unscaled and the learner scales the levels' advantages instead.
    A slot out of the match is rewarded nothing."""
    raw, present = events.raw, events.present
    hit = _column_total(raw)[..., 0, :]
    total = hit + events.boundary
    lost = torch.where(total > 0.0, events.shield_lost / torch.where(total > 0.0, total, 1.0), 0.0)
    combat_applied, boundary_applied = hit * lost, events.boundary * lost

    ships = ledger.ships + _shares(raw) * combat_applied[..., None, :]
    boundary_row = (ledger.boundary + boundary_applied)[..., None, :]

    died = events.died
    combat_death = died & (hit > 0.0)
    kill, death = kill_death_rewards(
        team, combat_death, died & ~combat_death, raw, ships, present, events.living
    )

    restored = events.shield_restored
    deficit = (_column_total(ships) + boundary_row)[..., 0, :]
    ship_attributed, unattributed, ships = attribute_recharge(ships, restored, deficit)
    _, _, boundary_row = attribute_recharge(boundary_row, restored, deficit)
    dealt, taken = damage_rewards(
        team,
        combat_applied,
        boundary_applied,
        raw,
        restored,
        ship_attributed,
        unattributed,
        present,
        events.living,
    )
    outcome = outcome_reward(team, events.win_loss, events.done)

    zero = torch.zeros_like(outcome)
    levels = {
        "damage_dealt": dealt / config.damage_unit,
        "damage_taken": taken / config.damage_unit,
        "kill": kill,
        "death": death,
        "objective_progress": zero,
        "objective": zero,
        "outcome": outcome,
    }
    weights = config.per_level(config.reward_weights)
    reward = torch.stack(
        [
            weight * levels[name]
            for weight, name in zip(weights, config.reward_level_names, strict=True)
        ],
        -1,
    )
    if aggression is not None and config.rewards_scaled_by_aggression:
        reward = reward * aggression_scales(config, aggression)
    if config.single_critic:
        reward = reward.sum(-1, keepdim=True)
    reward = torch.where(present[..., None], reward, 0.0)
    # A death makes the damage done to the ship stick; a finished match starts afresh. A
    # ship's row (its claims on others) survives its own death.
    clear = died[..., None, :] | events.done[..., None, None]
    return reward, Ledger(
        ships=torch.where(clear, 0.0, ships),
        boundary=torch.where(clear[..., 0, :], 0.0, boundary_row[..., 0, :]),
    )
