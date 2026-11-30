"""Item 24's league simulation (league-24/simulate.py) replayed at arm 4's shape and with arm
4's targets (league item 32, 2026-11-30).

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/league-32/simulate.py \
        HISTORY.json [--lengths equal|opponent] [--spare 4] [--capacity-factor 1.25]
        [--floor-rule] [--seed 0]

HISTORY.json from history.py (arm 4's per-update league/* metrics). The real League with
stand-in networks: 2,048 environments (L = 1,024 league games), 512-tick segments, one segment
an update, 1,048,576 steps an update (arm 4's, so the snapshot schedule and retention match
the run's), 96 updates. In update u the PFSP targets are arm 4's logged targets of update u
(`league/target_share/<label>`, renormalised over the members present here), in place of
the pool's own tallies (League.probabilities replaced). Game lengths:
- `equal`: item 24's (uniform 300 to 2,160 ticks, one game in 20 uniform up to 3,934), the
  same against every member;
- `opponent`: arm 4's coupling of length to the opponent, from the checkpoints
  (checkpoints.py: EMA 3,124 ticks at a win rate 0.53, the floor members about 1,100 at
  0.97 or more): mean T(p) = 1,100 + 4,000 (1 - p) at the member's logged win rate p,
  uniform on [0.3 T, 1.7 T], capped at 3,934 (the shrinking zone's longest).
Per update: the total variation between the games dealt over the update and the update's
targets (league/share_distance's measure), the sampling noise alone (as many games drawn
freely from the targets), and over 10-update windows; one line per 8 updates and a summary
over the last 40 updates (the concentrated targets). Options: --spare, --capacity-factor,
--length-aware and --hysteresis (level-1 variants, patched in here only). Writes nothing.
"""

import argparse
import dataclasses
import json

import torch
from torch import nn

from lean.learn import League, LearnConfig, WeightAverages
from lean.learn.pool import CLOSING, DRAINING

PLACEHOLDER = (("a", ()), ("b", ()), ("c", ()), ("d", ()))
PERSONAS = ("persona14", "persona21", "persona27", "persona09")  # arm 4's, in member order
CAP = 3934


class Stand(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = "league-32-simulation"
        self.weight = nn.Parameter(torch.zeros(3))


def equal_lengths(count: int, generator) -> torch.Tensor:
    common = torch.randint(300, 2161, (count,), generator=generator)
    tail = torch.randint(300, CAP + 1, (count,), generator=generator)
    return torch.where(torch.rand(count, generator=generator) < 0.05, tail, common)


def opponent_lengths(rate: torch.Tensor, generator) -> torch.Tensor:
    mean = 1100.0 + 4000.0 * (1.0 - rate)
    spread = 0.3 + 1.4 * torch.rand(rate.shape[0], generator=generator)
    return (mean * spread).clamp(max=CAP).long().clamp(min=8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("history")
    parser.add_argument("--lengths", choices=("equal", "opponent"), default="opponent")
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--segment-ticks", type=int, default=512)
    parser.add_argument("--steps-per-update", type=int, default=1_048_576)
    parser.add_argument("--spare", type=int, default=4)
    parser.add_argument("--capacity-factor", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--hysteresis",
        action="store_true",
        help="level 1 keeps a member's loaded slot while its rows would fill more than half "
        "of it (q L - (n - 1) C > -C/2), in place of closing it as soon as the greedy "
        "allocation gives the slot elsewhere",
    )
    parser.add_argument(
        "--length-aware",
        action="store_true",
        help="level 1 sizes a member's slots by its rows q L T_m / sum(q T) (T_m the mean "
        "length of its games, here the length model's) in place of q L",
    )
    arguments = parser.parse_args()
    history = json.load(open(arguments.history))
    config = dataclasses.replace(
        LearnConfig(),
        league_spare_slots=arguments.spare,
        league_capacity_factor=arguments.capacity_factor,
        league_personas=PLACEHOLDER,
    )
    generator = torch.Generator().manual_seed(arguments.seed)
    policy = Stand()
    averages = WeightAverages(policy, config)
    averages.count = 0
    league = League(config)
    labels = league.labels[: league.first_persona] + list(PERSONAS)
    targets = torch.zeros(league.members)
    rates = torch.full((league.members,), 0.5)

    def load(row: dict) -> None:
        values = torch.zeros(league.members)
        for index, label in enumerate(labels):
            values[index] = row.get(f"league/target_share/{label}", 0.0)
            rates[index] = row.get(f"league/win_rate/{label}", 0.5)
        values = values * league.present
        if values.sum() <= 0:
            values = league.present.float()
        targets.copy_(values / values.sum())

    league.probabilities = lambda: targets.clone()
    if arguments.hysteresis:
        computed = league._desired

        def sticky(network, share):
            desired = computed(network, share)
            for member in network:
                held = len(league._loaded(member))
                # keep a slot the member would still fill to more than half
                if (
                    held > desired[member]
                    and league._short(member, share, held - 1) > -0.5 * league.width
                ):
                    desired[member] = held
            return desired

        league._desired = sticky
    if arguments.length_aware:
        original = league._short

        def short(member, share, slots=None):
            if arguments.lengths == "equal":
                return original(member, share, slots)
            mean = 1100.0 + 4000.0 * (1.0 - rates)
            weight = torch.tensor(share) * mean
            scaled = (weight / weight.sum()).tolist()
            return original(member, scaled, slots)

        league._short = short
    league.open(policy, averages)
    league_envs = arguments.envs // 2

    def lengths(member: torch.Tensor) -> torch.Tensor:
        if arguments.lengths == "equal":
            return equal_lengths(member.shape[0], generator)
        return opponent_lengths(rates[member.clamp(min=0)], generator)

    member = torch.zeros(league_envs, dtype=torch.long)
    slot = torch.full((league_envs,), -1)
    load(history[0])
    league.prepare(league_envs, slot)
    member, slot = league.draw(member, slot, torch.ones(league_envs, dtype=torch.bool), generator)
    remaining = lengths(member)
    distances, noises, windows_games, windows_aimed, rows_at_capacity = [], [], [], [], []
    per_update = arguments.steps_per_update
    for index, row in enumerate(history):
        load(row)
        dealt = league.dealt.clone()
        aimed = torch.zeros(league.members)
        for tick in range(0, arguments.segment_ticks, 8):
            if tick == 0:
                league.prepare(league_envs, slot)
            remaining = remaining - 8
            done = remaining <= 0
            aimed += done.sum() * targets
            member, slot = league.draw(member, slot, done, generator)
            remaining = torch.where(done, lengths(member), remaining)
        games = league.dealt - dealt
        if games.sum() == 0:  # no game ended this update (the first, with long games)
            member = league.after_update(
                policy, averages, index * per_update, (index + 1) * per_update, member, slot
            )
            continue
        aim = aimed / aimed.sum().clamp(min=1)
        distance = 0.5 * float((games / games.sum().clamp(min=1) - aim).abs().sum())
        free = torch.multinomial(aim, max(1, int(games.sum())), True, generator=generator)
        free = torch.bincount(free, minlength=league.members).float()
        noise = 0.5 * float((free / free.sum() - aim).abs().sum())
        distances.append(distance)
        noises.append(noise)
        windows_games.append(games)
        windows_aimed.append(aimed)
        held = torch.bincount(
            member.clamp(min=0), weights=(member >= 0).float(), minlength=league.members
        )
        capped = [
            labels[m]
            for m in league.network_members
            if bool(league.present[m]) and held[m] >= int(league.member_capacity[m])
        ]
        rows_at_capacity.append(capped)
        if not arguments.quiet and (index % 8 == 0 or index == len(history) - 1):
            top = sorted(range(league.members), key=lambda m: -float(targets[m]))[:3]
            share = games / games.sum().clamp(min=1)
            held_slots = league.held()
            print(
                f"update {index} games {int(games.sum())} TV {distance:.3f} (noise {noise:.3f}) "
                + " ".join(
                    f"{labels[m]}:t{float(targets[m]):.2f}/d{float(share[m]):.2f}/s{held_slots[m]}"
                    for m in top
                )
                + f" closing {league.slot_state.count(CLOSING)} draining "
                f"{league.slot_state.count(DRAINING)} capped {capped}",
                flush=True,
            )
        member = league.after_update(
            policy, averages, index * per_update, (index + 1) * per_update, member, slot
        )
        if averages.count == 0 and index >= 15:  # arm 4's uniform average joined at update 16
            averages.count = 1
    last = len(history) - 40
    windows = []
    for start in range(last, len(history) - 9, 10):
        games = torch.stack(windows_games[start : start + 10]).sum(0)
        aimed = torch.stack(windows_aimed[start : start + 10]).sum(0)
        windows.append(0.5 * float((games / games.sum() - aimed / aimed.sum()).abs().sum()))
    tail, noise = distances[last:], noises[last:]
    print(
        f"lengths {arguments.lengths} spare {arguments.spare} capacity_factor "
        f"{arguments.capacity_factor}: S {league.slot_count} C {league.width} (S C = "
        f"{league.slot_count * league.width} rows, {league.slot_count * league.width / league_envs:.2f} L); "
        f"last 40 updates: TV per update mean {sum(tail) / len(tail):.3f} (noise alone "
        f"{sum(noise) / len(noise):.3f}), 10-update windows mean "
        f"{sum(windows) / len(windows):.3f}; updates with a capped member "
        f"{sum(bool(c) for c in rows_at_capacity[last:])} / 40"
    )


if __name__ == "__main__":
    main()
