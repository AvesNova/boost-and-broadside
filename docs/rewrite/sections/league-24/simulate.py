"""Option 3's league (lean.learn.pool) on its own, without a game: how far the games dealt
are from the PFSP targets, and how often a member is held back by its capacity, at a run's
shape (league item 24, 2026-11-29).

    PYTHONPATH=. python docs/rewrite/sections/league-24/simulate.py [--envs 8192]
        [--segments 1] [--updates 300] [--spare 4] [--seed 0]

The real League with stand-in networks (the weights are copied, never run). L = envs / 2
league games, each of a random length (uniform 300 to 2,160 ticks, mean 1,230 = 41 s at
30 Hz, and one game in 20 uniform up to 3,934, the shrinking zone's longest); 128 ticks a
segment, `segments` an update, ticks 8 at a time; the snapshot schedule at the run's steps
per update (envs x segments x 128). Synthetic win rates: the yardstick and the personas 0.8,
the EMA 0.5, the uniform average 0.45, a snapshot 0.5 when new rising to 0.9 with age (its
ordinal distance). Per update: the total variation between the games dealt over the update
and the targets the draws used (weighted by the games ending on each tick), next to the
same measure for as many games drawn freely from those targets (the sampling noise alone),
and over 10-update windows; the loaded,
closing and draining slots, the members without a slot and the members at their capacity on
the update's last tick. Prints one line per 20 updates and a summary; writes nothing.
"""

import argparse
import dataclasses

import torch
from torch import nn

from lean.learn import League, LearnConfig, WeightAverages
from lean.learn.pool import CLOSING, DRAINING, RETIRED

PLACEHOLDER = (("a", ()), ("b", ()), ("c", ()), ("d", ()))


class Stand(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = "league-24-simulation"
        self.weight = nn.Parameter(torch.zeros(3))


def lengths(count: int, generator) -> torch.Tensor:
    common = torch.randint(300, 2161, (count,), generator=generator)
    tail = torch.randint(300, 3935, (count,), generator=generator)
    return torch.where(torch.rand(count, generator=generator) < 0.05, tail, common)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=int, default=8192)
    parser.add_argument("--segments", type=int, default=1)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--spare", type=int, default=4)
    parser.add_argument("--capacity-factor", type=float, default=1.25)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    config = dataclasses.replace(
        LearnConfig(),
        league_spare_slots=arguments.spare,
        league_capacity_factor=arguments.capacity_factor,
        league_personas=PLACEHOLDER,
    )
    generator = torch.Generator().manual_seed(arguments.seed)
    policy = Stand()
    averages = WeightAverages(policy, config)
    averages.count = 1  # the uniform average joins at once
    league = League(config)
    league.open(policy, averages)
    league_envs = arguments.envs // 2
    per_update = arguments.envs * arguments.segments * 128
    member = torch.zeros(league_envs, dtype=torch.long)
    slot = torch.full((league_envs,), -1)
    league.prepare(league_envs, slot)
    member, slot = league.draw(member, slot, torch.ones(league_envs, dtype=torch.bool), generator)
    remaining = lengths(league_envs, generator)
    distances, noises, capped_updates, unhoused_updates = [], [], 0, 0
    window_games, window_aimed, calls = [], [], []
    print(
        f"L {league_envs}, S {league.slot_count} network slots of C {league.width} rows, "
        f"{per_update} steps an update"
    )
    for index in range(arguments.updates):
        rates = torch.full((league.members,), 0.8)
        rates[1], rates[2] = 0.5, 0.45
        newest = league.taken - 1
        for snapshot, ordinal in league.ordinal.items():
            rates[snapshot] = min(0.9, 0.5 + 0.05 * (newest - ordinal))
        dealt, aimed = league.dealt.clone(), torch.zeros(league.members)
        for tick in range(0, 128 * arguments.segments, 8):
            if tick % 128 == 0:
                league.prepare(league_envs, slot)
                calls.append(0 if league.table is None else len(league.table.slots))
            remaining = remaining - 8
            done = remaining <= 0
            won = torch.rand(league_envs, generator=generator) < rates[member.clamp(min=0)]
            league.record(member, done, won, torch.zeros_like(done))
            aimed += done.sum() * league.probabilities()
            member, slot = league.draw(member, slot, done, generator)
            remaining = torch.where(done, lengths(league_envs, generator), remaining)
        games = league.dealt - dealt
        if games.sum() == 0:
            member = league.after_update(
                policy, averages, index * per_update, (index + 1) * per_update, member, slot
            )
            continue
        aim = aimed / aimed.sum()
        distance = 0.5 * float((games / games.sum() - aim).abs().sum())
        # The same count of games drawn freely from the same shares: the sampling noise alone.
        free = torch.multinomial(aim, int(games.sum()), True, generator=generator)
        free = torch.bincount(free, minlength=league.members).float()
        noises.append(0.5 * float((free / free.sum() - aim).abs().sum()))
        window_games.append(games)
        window_aimed.append(aimed)
        rows = torch.bincount(member.clamp(min=0), weights=(member != RETIRED).float(),
                              minlength=league.members)
        network = [m for m in league.network_members if bool(league.present[m])]
        capped = [m for m in network if rows[m] >= int(league.member_capacity[m])]
        summary = league.summary()
        distances.append(distance)
        capped_updates += bool(capped)
        unhoused_updates += summary["unhoused"] > 0
        if index % 20 == 0 or index == arguments.updates - 1:
            print(
                f"update {index} steps {(index + 1) * per_update / 1e6:.0f}M members "
                f"{league.present_count()} snapshots {league.snapshots} TV {distance:.3f} "
                f"loaded {sum(summary['loaded'].values())} closing "
                f"{league.slot_state.count(CLOSING)} draining {league.slot_state.count(DRAINING)} "
                f"unhoused {summary['unhoused']} capped {[league.labels[m] for m in capped]}",
                flush=True,
            )
        member = league.after_update(
            policy, averages, index * per_update, (index + 1) * per_update, member, slot
        )
    tail, noise = distances[len(distances) // 5 :], noises[len(noises) // 5 :]
    windows = []
    first = len(window_games) // 5
    for start in range(first, len(window_games) - 9, 10):
        games = torch.stack(window_games[start : start + 10]).sum(0)
        aimed = torch.stack(window_aimed[start : start + 10]).sum(0)
        windows.append(0.5 * float((games / games.sum() - aimed / aimed.sum()).abs().sum()))
    print(
        f"TV per update: mean {sum(tail) / len(tail):.3f} max {max(tail):.3f}, sampling noise "
        f"alone {sum(noise) / len(noise):.3f}; over 10-update windows mean "
        f"{sum(windows) / len(windows):.3f} max {max(windows):.3f} (past the first fifth); "
        f"updates with a capped member {capped_updates} / {arguments.updates}, with an "
        f"unhoused member {unhoused_updates}; network calls a tick: mean "
        f"{sum(calls) / len(calls):.1f}, rows {sum(calls) * league.width / len(calls) / league_envs:.2f} L"
    )


if __name__ == "__main__":
    main()
