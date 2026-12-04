"""The rating-round picker: strongest-first selection, exclusions and the member cap."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "rating_round", Path(__file__).resolve().parents[2] / "scripts" / "rating_round.py"
)
rating_round = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rating_round)


def write_table(path, ratings):
    lines = ["size,agent,name,rating,error,games,unbounded"]
    for name, rating in ratings.items():
        label = "scripted (yardstick)" if name == "yardstick" else f"net {name} (ema)"
        lines.append(f"4v4,x,{label},{rating},10,100,0")
    path.write_text("\n".join(lines) + "\n")


def test_top_excludes_new_anchors_and_rungs(tmp_path):
    ratings = {f"/n/net{i}.pt": 2000 - 10 * i for i in range(10)}
    ratings["yardstick"] = 1000
    write_table(tmp_path / "t.csv", ratings)
    table = rating_round.read_table(tmp_path / "t.csv")
    assert all("yardstick" not in path for path, _ in table)
    members = rating_round.choose_members(
        ["/n/net0.pt"], ["/n/net1.pt"], table, top=3, cap=12, rungs={"/n/net2.pt"}, mode="strongest"
    )
    assert members == ["/n/net0.pt", "/n/net1.pt", "/n/net3.pt", "/n/net4.pt", "/n/net5.pt"]


def test_cap_shrinks_top_and_errors_when_fixed_exceed(tmp_path):
    table = [(f"/n/net{i}.pt", 2000 - i) for i in range(20)]
    members = rating_round.choose_members(["/a.pt", "/b.pt"], ["/c.pt"], table, top=5, cap=6)
    assert len(members) == 6 and members[:3] == ["/a.pt", "/b.pt", "/c.pt"]
    with pytest.raises(ValueError):
        rating_round.choose_members(["/a.pt", "/b.pt"], ["/c.pt"], table, top=5, cap=2)


def test_normalize_and_commands():
    assert rating_round.normalize_path("net:/x/y.pt") == rating_round.normalize_path(
        "net /x/y.pt (ema)"
    )
    commands = rating_round.build_commands("r", {4: ["/x/y.pt"]}, ratings=Path("/d"))
    assert commands[4] == ["/d/rate.sh", "r", "4", "net:/x/y.pt"]


def test_spread_includes_best_and_spans_range():
    table = [(f"/n/net{i}.pt", 3000 - 100 * i) for i in range(21)]  # 3000 down to 1000
    members = rating_round.choose_members([], [], table, top=5, cap=12)
    ratings = dict(table)
    picked = sorted((ratings[path] for path in members), reverse=True)
    assert members[0] == "/n/net0.pt" and picked == [3000, 2600, 2200, 1800, 1400]
    assert "/n/net0.pt" in rating_round.choose_members(["/n/net0.pt"], [], table, 5, 12)
