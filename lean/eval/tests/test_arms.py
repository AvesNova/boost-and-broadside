import json
import math

import pytest

from lean.eval import arms
from lean.eval.arms import (
    Collected,
    Rated,
    Run,
    budget_text,
    collect_rated,
    derived_control,
    difference_words,
    jobs_of,
    open_jobs,
    pooled_sigma,
    report_pairs,
    seed_average,
)
from lean.eval.arms_metrics import RunMeasures
from lean.eval.sd_elo import Pool
from lean.eval.store import file_hash
from lean.runcodes.codes import parse


def run(code: str, directory="/runs/x", status="done") -> Run:
    return Run(parse(code), directory, status, "", "INVALID" in status)


def test_pooled_sigma_two_seeds_matches_the_pair_formula():
    a, sa, b, sb = 120.0, 30.0, 20.0, 40.0
    sigma, freedom = pooled_sigma([[(a, sa), (b, sb)]])
    assert freedom == 1
    assert sigma == pytest.approx(math.sqrt(((a - b) ** 2 - sa**2 - sb**2) / 2))


def test_pooled_sigma_pools_groups_by_degrees_of_freedom():
    groups = [[(10.0, 0.0), (30.0, 0.0), (20.0, 0.0)], [(0.0, 0.0), (10.0, 0.0)], [(5.0, 1.0)]]
    sigma, freedom = pooled_sigma(groups)
    # Sum of squares about each mean: 200 and 50; degrees of freedom 2 + 1 (a single seed adds
    # nothing).
    assert freedom == 3
    assert sigma == pytest.approx(math.sqrt(250 / 3))


def test_pooled_sigma_without_replicates_or_below_the_rating_noise():
    assert pooled_sigma([[(1.0, 1.0)], []]) == (None, 0)
    sigma, freedom = pooled_sigma([[(0.0, 50.0), (1.0, 50.0)]])
    assert (sigma, freedom) == (0.0, 1)


def test_seed_average_adds_training_noise_and_uses_t():
    average = seed_average([(100.0, 30.0), (60.0, 40.0)], sigma=50.0, freedom=4)
    assert average.gap == pytest.approx(80.0)
    assert average.error == pytest.approx(math.sqrt(50.0**2 / 2 + (30.0**2 + 40.0**2) / 4))
    assert average.seeds == 2
    # t(4) at 99% is 4.60: 80 - 4.60 x 43.3 < 0.
    assert average.verdict == "level"
    assert seed_average([(500.0, 10.0)], sigma=None, freedom=0).verdict == "win"
    assert seed_average([(-500.0, 10.0)], sigma=50.0, freedom=30).verdict == "loss"
    assert seed_average([], 10.0, 3) is None


def test_difference_words_names_both_stages_once_and_one_stage_with_its_name():
    control = {"bc:model.game_token": "full", "rl:model.game_token": "full", "rl:learn.clip": 0.2}
    arm = {"bc:model.game_token": "cross", "rl:model.game_token": "cross", "rl:learn.clip": 0.1}
    assert difference_words(arm, control) == [
        "game token cross (control full)",
        "RL clip 0.1 (control 0.2)",
    ]
    assert difference_words({"rl:learn.splits": [[3, 4]]}, {"rl:learn.splits": []}) == [
        "RL splits [[3,4]] (control [])"
    ]


def rated(code: str, steps: int = 100) -> Rated:
    return Rated(run(code), steps, f"id-{code}-{steps}")


def test_derived_control_same_seeds_and_step_earlier_state_fewest_changes():
    base = {"rl:a": 1, "rl:b": 1, "rl:c": 1}
    settings = {
        "B4DR10D": base,
        "B14DR14D": {**base, "rl:a": 2, "rl:b": 2},
        "B16DR16D": {**base, "rl:a": 2},
        "B22DR22D": {**base, "rl:a": 2, "rl:c": 2},
        "B16CR16C": {**base, "rl:a": 2},
        "B4DR13D": base,
        "B4AR4A.2": base,
        "B4AR4A": base,
        "B2AR2A": {**base, "rl:b": 0},
        "B3AR3A": {**base, "rl:b": 5},
    }
    pool = [rated(code) for code in settings] + [rated("B16DR16D", 200)]
    by_code = {item.run.text: item for item in pool if item.steps == 100}

    def control_of(code):
        found = derived_control(by_code[code], pool, settings)
        return None if found is None else found.run.text

    assert control_of("B22DR22D") == "B16DR16D"  # one change, not B4DR10D's two
    assert control_of("B16DR16D") == "B4DR10D"  # seed D only; B14DR14D is two away
    assert control_of("B16CR16C") is None  # no earlier seed-C run
    assert control_of("B4DR13D") is None  # the same settings: a replicate, not a control
    assert control_of("B4AR4A.2") is None  # a repeat is never an arm
    assert control_of("B4AR4A") == "B2AR2A"  # a tie goes to the earliest state
    assert derived_control(rated("B16DR16D", 200), pool, settings) is None  # no step match


def test_open_jobs_and_the_jobs_of_codes(tmp_path):
    for name in ("040-B22BR22B-train", "043a-B22CR22C-extend600", "045-B16BR16B-train", "025-x"):
        (tmp_path / f"{name}.sh").write_text("")
    (tmp_path / "040-B22BR22B-train.sh.done").write_text("")
    (tmp_path / "043a-B22CR22C-extend600.sh.running").write_text("")
    (tmp_path / "025-x.sh.failed").write_text("")
    jobs = open_jobs(tmp_path)
    assert jobs == [("043a-B22CR22C-extend600", "running"), ("045-B16BR16B-train", "pending")]
    assert jobs_of({"B22CR22C", "B16CR16C"}, jobs) == ["043a-B22CR22C-extend600 (running)"]
    assert open_jobs(tmp_path / "missing") == []


def test_collect_rated_places_agents_and_leaves_out_invalid_copies(tmp_path):
    runs_directory = tmp_path / "data" / "runs"
    good = runs_directory / "B16DR16D_x" / "checkpoints" / "rl_000100663296.pt"
    bad = runs_directory / "B16BR16B_x" / "checkpoints" / "rl_000100663296.pt"
    bc = runs_directory / "B16DR16D_x" / "checkpoints" / "bc_000100663296.pt"
    moved = tmp_path / "data" / "runs-invalid-2026-12-10" / "B16BR16B_x" / "checkpoints"
    for path, content in ((good, b"good"), (bad, b"retrained"), (bc, b"bc")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    moved.mkdir(parents=True)
    (moved / "rl_000100663296.pt").write_bytes(b"first attempt")
    invalid_hash = file_hash(str(moved / "rl_000100663296.pt"))

    def spec(path, digest=None, weights="ema"):
        return dict(checkpoint=str(path), weights=weights, file_hash=digest or file_hash(str(path)))

    agents = {
        "good": [spec(good)],
        "good-live": [spec(good, weights="live")],
        "good-again": [spec(good)],
        "invalid": [spec(bad, invalid_hash)],
        "retrained": [spec(bad)],
        "bc": [spec(bc)],
        "nowhere": [spec(tmp_path / "rl_000000000001.pt", "0")],
    }
    pool = Pool(agents, {}, {})
    runs = [
        Run(parse("B16DR16D"), runs_directory / "B16DR16D_x", "done", "", False),
        Run(parse("B16BR16B"), runs_directory / "B16BR16B_x", "INVALID", "", True),
    ]
    collected = collect_rated(pool, runs, {"good": 10, "good-again": 40}, tmp_path)
    assert collected.invalid_agents == 1
    assert collected.unplaced_agents == 1
    assert set(collected.rated) == {("B16DR16D", 100663296), ("B16BR16B", 100663296)}
    assert collected.rated["B16DR16D", 100663296].agent == "good-again"  # the most games
    assert collected.by_agent["good"] == ("B16DR16D", 100663296)
    assert collected.rated["B16BR16B", 100663296].agent == "retrained"

    report = tmp_path / "data" / "ratings" / "rate-B16BR16B" / "report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(dict(decision=["retrained", "good"], dry_run=False)))
    (report.parent.parent / "rate-old").mkdir()
    (report.parent.parent / "rate-old" / "report.json").write_text(json.dumps({"sizes": []}))
    again = report.parent.parent / "rate-B16BR16B-precision" / "report.json"
    again.parent.mkdir()
    again.write_text(report.read_text())  # the same pair rated again counts once
    pairs = report_pairs(report.parent.parent, collected)
    assert [(p.arm.run.text, p.control.agent, p.source) for p in pairs] == [
        ("B16BR16B", "good-again", "rate-B16BR16B")
    ]


def test_refresh_after_rating_skips_other_pools_and_never_raises(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(arms, "write_page", lambda pool: calls.append(pool) or 1 / 0)
    arms.refresh_after_rating(tmp_path, log=calls.append)
    assert calls == []
    lines = []
    monkeypatch.setattr(arms, "DEFAULT_POOL", tmp_path)
    arms.refresh_after_rating(tmp_path, log=lines.append)
    assert lines and "not written" in lines[0]


def test_collected_defaults_are_empty():
    assert Collected().rated == {} and Collected().invalid_agents == 0


def test_budget_text_adds_agent_steps_when_the_log_has_them():
    item = rated("B29DR29D", 25_165_824)
    measures = {item.key: RunMeasures(agent_steps=805_306_368)}
    assert budget_text([item], [], measures) == "RL 25.2M (805M agent steps)"
    assert budget_text([item], [], {item.key: RunMeasures()}) == "RL 25.2M"
    assert budget_text([item], []) == "RL 25.2M"
