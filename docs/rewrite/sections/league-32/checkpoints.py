"""Arm 4's league from its checkpoints (league item 32): per member at each checkpoint the
rows held (league games in progress), the capacity, the mean age of its games in progress,
and between checkpoints the games dealt and ended, the dealt share against the PFSP target
(the target at the later checkpoint) and the implied mean game length (Little's law: the
mean rows held over the window / the games dealt per tick).

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/league-32/checkpoints.py RUN_DIRECTORY
"""

import sys
from pathlib import Path

import torch

from lean.learn.pool import pfsp

paths = sorted(Path(sys.argv[1], "checkpoints").glob("rl_*.pt"))
labels = None
previous = None
for path in paths:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    league, carry = checkpoint["league"], checkpoint["carry"]
    members = league["present"].shape[0]
    if labels is None:
        config = checkpoint["learn_config"]
        snapshot_members, floor = config["snapshot_members"], config["league_floor"]
        segment_ticks, personas = config["segment_ticks"], config["league_personas"]
        labels = ["yardstick", "ema", "uniform"]
        labels += [f"snap{index}" for index in range(snapshot_members)]
        labels += [label for label, _ in personas]
    member = carry.member
    league_envs = member.shape[0]
    ticks = checkpoint["game_state"].tick[-league_envs:]
    rows = torch.bincount(member.clamp(min=0), weights=(member >= 0).float(), minlength=members)
    age = torch.bincount(
        member.clamp(min=0), weights=ticks.float() * (member >= 0), minlength=members
    ) / rows.clamp(min=1)
    played = league["games"] > 0
    rate = (league["wins"] + 0.5 * league["draws"]) / league["games"].clamp(min=1e-12)
    rate = torch.where(played, rate, torch.full_like(rate, 0.5))
    target = pfsp(rate, league["present"], floor)
    now = {
        "updates": checkpoint["updates"],
        "rows": rows,
        "dealt": league["dealt"].clone(),
        "ended": league["ended"].clone(),
    }
    retired = int((member < 0).sum())
    print(
        f"\n{path.name} updates {checkpoint['updates']} C {league['width']} retired rows "
        f"{retired} slots {league['slot_state'].count('loaded')} loaded "
        f"{league['slot_state'].count('closing')} closing "
        f"{league['slot_state'].count('draining')} draining"
    )
    if previous is not None:
        window_ticks = (now["updates"] - previous["updates"]) * segment_ticks
        dealt = now["dealt"] - previous["dealt"]
        share = dealt / dealt.sum()
        mean_rows = 0.5 * (now["rows"] + previous["rows"])
        length = mean_rows / (dealt / window_ticks).clamp(min=1e-9)
        distance = 0.5 * float((share - target)[league["present"]].abs().sum())
        print(
            f"  window {previous['updates']}..{now['updates']}: {int(dealt.sum())} games "
            f"dealt, TV(dealt over window, target now) {distance:.3f}; all-games mean length "
            f"{float(mean_rows.sum() / (dealt.sum() / window_ticks)):.0f} ticks"
        )
    print("  member     win  target  dealt  rows  capacity  age  length")
    for index in range(members):
        if not bool(league["present"][index]):
            continue
        line = (
            f"  {labels[index]:9s} {float(rate[index]):.2f}  {float(target[index]):.3f}  "
            f"{'' if previous is None else f'{float(share[index]):.3f}':5s}  "
            f"{int(rows[index]):4d}  {int(league['member_capacity'][index]):5d}  "
            f"{float(age[index]):5.0f}"
        )
        if previous is not None:
            line += f"  {float(length[index]):5.0f}"
        print(line)
    previous = now
