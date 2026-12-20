"""lean.experiment on the CPU: the spec, the seed bookkeeping, the plan, the runner with a stand-in
launcher, and the analysis on synthetic ratings."""

import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from lean.experiment import analysis, runner
from lean.experiment.spec import SpecError, parse, read_ledger, record_seeds

REPOSITORY = Path(__file__).resolve().parents[3]
EXAMPLES = REPOSITORY / "experiments"

SPEC = """
name = "{name}"
stage = "{stage}"
root = "{root}"
seeds = {seeds}
{extra}

[primary]
arm = "entropy"
size = 4
measure = "rating_difference"

[budget]
bc_updates = 2
rl_updates = 3

[base.learn]
league_spare_slots = 8

[[arms]]
name = "control"

[[arms]]
name = "entropy"
learn = {{ entropy_coefficient = 0.01 }}

[[arms]]
name = "wide"
bc = "own"
model = {{ width = 256 }}

[rating]
sizes = [{{ size = 4, budget = 100 }}, {{ size = 16, budget = 50 }}, {{ size = 64, budget = 20 }}]
"""


def write_spec(directory: Path, name="screen", stage="screen", seeds=(1,), extra="", body=SPEC):
    path = directory / f"{name}.toml"
    path.write_text(
        body.format(
            name=name,
            stage=stage,
            root=str(directory / name),
            seeds=list(seeds),
            extra=extra,
        )
    )
    return path


def test_the_examples_parse_and_the_confirm_example_has_fresh_seeds():
    screen = parse(EXAMPLES / "example-screen.toml")
    confirm = parse(EXAMPLES / "example-confirm.toml")
    assert screen.stage == "screen" and confirm.stage == "confirm"
    assert not set(screen.seeds) & set(confirm.seeds)
    assert confirm.screened == (EXAMPLES / "example-screen.toml",)


def test_a_spec_merges_the_base_and_each_arm(tmp_path):
    spec = parse(write_spec(tmp_path))
    assert spec.settings(None)["learn"] == {"league_spare_slots": 8}
    entropy = spec.settings(spec.arm("entropy"))
    assert entropy["learn"] == {"league_spare_slots": 8, "entropy_coefficient": 0.01}
    assert spec.settings(spec.arm("wide"))["model"] == {"width": 256}
    assert spec.baseline == "control"
    assert spec.ledger == tmp_path / "seed-ledger.json"


@pytest.mark.parametrize(
    "change, message",
    [
        (("entropy_coefficient = 0.01 }", "no_such_field = 1 }"), "no fields"),
        (('bc = "own"\nmodel', "model"), "own BC"),
        (("entropy_coefficient = 0.01 }", "objective_levels = true }"), "own BC"),
        (("entropy_coefficient = 0.01 }", "single_critic = true }"), "own BC"),
        (('stage = "{stage}"', 'stage = "final"'), "stage"),
        (("seeds = {seeds}", "seeds = [1, 1]"), "repeated"),
        (("rl_updates = 3", "rl_updates = 0"), "positive"),
        (("[budget]", "colour = 1\n[budget]"), "unknown keys"),
    ],
)
def test_a_spec_with_a_mistake_is_refused(tmp_path, change, message):
    with pytest.raises(SpecError, match=message):
        parse(write_spec(tmp_path, body=SPEC.replace(*change)))


def test_confirm_refuses_the_screen_stage_seeds(tmp_path):
    write_spec(tmp_path, "screen", "screen", seeds=(1, 2))
    extra = 'screened = ["screen.toml"]'
    with pytest.raises(SpecError, match="seed 2"):
        parse(write_spec(tmp_path, "confirm", "confirm", seeds=(2, 3), extra=extra))
    assert parse(write_spec(tmp_path, "confirm", "confirm", seeds=(3, 4), extra=extra)).seeds == (
        3,
        4,
    )


def test_confirm_refuses_seeds_the_ledger_has_from_any_screen(tmp_path):
    other = parse(write_spec(tmp_path, "other-screen", "screen", seeds=(7,)))
    record_seeds(other, "now")
    record_seeds(other, "later")  # once per experiment, stage and seed
    assert [entry["seed"] for entry in read_ledger(other.ledger)] == [7]
    write_spec(tmp_path, "screen", "screen", seeds=(1,))
    with pytest.raises(SpecError, match="seed 7"):
        parse(
            write_spec(
                tmp_path, "confirm", "confirm", seeds=(7, 8), extra='screened = ["screen.toml"]'
            )
        )


def test_a_screen_spec_may_not_name_screened_specs(tmp_path):
    with pytest.raises(SpecError, match="screened"):
        parse(write_spec(tmp_path, extra='screened = ["x.toml"]'))


def test_the_plan_runs_seed_by_seed_with_a_shared_bc_and_an_own_bc(tmp_path):
    spec = parse(write_spec(tmp_path, seeds=(1, 2)))
    jobs = runner.plan(spec)
    assert [job.label for job in jobs] == [
        "shared-bc/seed1",
        "control/seed1",
        "entropy/seed1",
        "wide/seed1/bc",
        "wide/seed1",
        "shared-bc/seed2",
        "control/seed2",
        "entropy/seed2",
        "wide/seed2/bc",
        "wide/seed2",
    ]
    by_label = {job.label: job for job in jobs}
    shared = by_label["shared-bc/seed1"]
    assert by_label["control/seed1"].start == shared.final
    assert by_label["entropy/seed1"].start == shared.final
    assert by_label["wide/seed1"].start == by_label["wide/seed1/bc"].final
    assert shared.settings["learn"] == {"league_spare_slots": 8}
    # The RL job starts from its BC checkpoint's model: its settings have no model fields.
    assert by_label["wide/seed1/bc"].settings["model"] == {"width": 256}
    assert by_label["wide/seed1"].settings["model"] == {}
    assert by_label["wide/seed1"].settings["learn"] == {"league_spare_slots": 8}
    hashes = [job.hash for job in jobs]
    assert len(set(hashes)) == len(hashes)
    command = runner.train_command(spec, by_label["entropy/seed1"])
    assert command[:2] == ["-m", "lean.train"]
    assert command[command.index("--seed") + 1] == "1"
    assert command[command.index("--start") + 1] == str(shared.final)
    assert command[command.index("--updates") + 1] == "3"


def fake_launcher(calls, fail=None, partial=None):
    """A launcher that 'trains' by writing the job's final checkpoint (or a checkpoint only,
    for `partial`; nothing and exit 1 for `fail`)."""

    def launch(arguments, log, lock, stop):
        calls.append(arguments)
        if arguments[1] != "lean.train":
            return 0
        directory = Path(
            arguments[arguments.index("--out") + 1]
            if "--out" in arguments
            else arguments[arguments.index("--resume") + 1]
        )
        stage = (
            arguments[arguments.index("--stage") + 1] if "--stage" in arguments else directory.name
        )
        label = f"{directory.parent.name}/{stage}"
        if label == fail:
            return 1
        if label == partial:
            (directory / "checkpoints").mkdir(parents=True, exist_ok=True)
            (directory / "checkpoints" / f"{stage}_000000000064.pt").write_text("")
            return 1
        (directory / f"{stage}.pt").write_text("")
        return 0

    return launch


def test_the_runner_skips_finished_runs_resumes_partial_ones_and_keeps_a_manifest(tmp_path):
    spec = parse(write_spec(tmp_path, seeds=(1,)))
    calls = []
    code = runner.run(spec, launcher=fake_launcher(calls, partial="entropy-seed1/rl"), traced=False)
    assert code == 1  # stopped at the failed (partial) job
    manifest = json.loads((spec.root / "manifest.json").read_text())
    assert manifest["jobs"]["control/seed1"]["status"] == "finished"
    assert manifest["jobs"]["entropy/seed1"]["status"] == "failed"
    assert json.loads((spec.root / "control-seed1" / "rl" / "settings.json").read_text())[
        "learn"
    ] == {"league_spare_slots": 8}
    assert [entry["seed"] for entry in read_ledger(spec.ledger)] == [1]

    calls.clear()
    assert runner.run(spec, launcher=fake_launcher(calls), traced=False) == 0
    trained = [call for call in calls if call[1] == "lean.train"]
    assert trained[0][2:4] == ["--resume", str(spec.root / "entropy-seed1" / "rl")]
    assert len(trained) == 3  # entropy's resume, wide's BC and RL; the rest were finished
    rated = [call for call in calls if call[1] == "lean.eval"]
    assert [call[call.index("--sizes") + 1] for call in rated] == ["4", "16", "64"]
    settings = [call[call.index("--settings") + 1] for call in rated]
    assert settings == [str(runner.rating_settings_path(spec))] * 3
    manifest = json.loads((spec.root / "manifest.json").read_text())
    assert all(record["status"] == "finished" for record in manifest["jobs"].values())
    assert len(manifest["jobs"]["entropy/seed1"]["attempts"]) == 2
    assert manifest["rating"]["status"] == "finished"


def test_the_runner_refuses_a_spec_changed_under_a_started_run(tmp_path):
    path = write_spec(tmp_path, seeds=(1,))
    spec = parse(path)
    runner.run(spec, launcher=fake_launcher([], fail="control-seed1/rl"), traced=False)
    path.write_text(path.read_text().replace("league_spare_slots = 8", "league_spare_slots = 4"))
    calls = []
    assert runner.run(parse(path), launcher=fake_launcher(calls), traced=False) == 2
    assert calls == []


def test_the_dry_run_prints_the_plan_and_runs_nothing(tmp_path):
    path = write_spec(tmp_path, seeds=(1, 2))
    result = subprocess.run(
        [sys.executable, "-m", "lean.experiment", "run", str(path), "--dry-run"],
        capture_output=True,
        text=True,
        cwd=REPOSITORY,
        check=True,
    )
    assert "shared-bc/seed2" in result.stdout and "--resume" not in result.stdout
    assert "lean.eval ladder" in result.stdout
    assert not (tmp_path / "screen").exists()


def test_an_untraced_spec_is_refused(tmp_path, monkeypatch, capsys):
    """A spec outside the repository does not trace to a commit, and the runner (traced, its
    default) refuses it with that reason before anything starts: no job, no experiment
    folder."""
    spec = parse(write_spec(tmp_path, seeds=(1,)))
    problems = runner.traceability_problems(spec)
    assert problems and "not in the repository" in problems[0]
    monkeypatch.setattr(runner, "commit", lambda: "0" * 40)  # no git call: any HEAD
    calls = []
    assert runner.run(spec, launcher=fake_launcher(calls)) == 2
    assert calls == [] and not spec.root.exists()
    assert problems[0] in capsys.readouterr().out


# The analysis on synthetic ratings.

ARMS = {"control": 1500.0, "entropy": 1540.0, "wide": 1480.0}
SEED_OFFSETS = {1: -30.0, 2: 10.0, 3: 25.0, 4: -5.0}


def ratings_csv(path: Path, spec, cells: dict, size: int = 4, names="label"):
    """A ratings CSV of `cells` {(arm, seed): (rating, se)} plus the anchor, agents named by
    label or by lean.eval's agent text."""
    jobs = {(job.arm, job.seed): job for job in runner.plan(spec) if job.kind == "rl"}
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("agent", "size", "rating", "se"))
        writer.writerow(("yardstick", size, 1000.0, 0.0))
        for (arm, seed), (rating, error) in cells.items():
            job = jobs[arm, seed]
            name = job.label if names == "label" else f"net:{job.final}:ema"
            writer.writerow((name, size, rating, error))
    return analysis.read_ratings(path)


def test_additive_ratings_give_exact_differences_and_no_interaction(tmp_path):
    spec = parse(write_spec(tmp_path, seeds=tuple(SEED_OFFSETS)))
    cells = {
        (arm, seed): (base + offset, 5.0)
        for arm, base in ARMS.items()
        for seed, offset in SEED_OFFSETS.items()
    }
    result = analysis.analyse(spec, ratings_csv(tmp_path / "r.csv", spec, cells, names="net"))
    entry = result["sizes"][4]
    assert entry["missing"] == []
    by_arm = {item["arm"]: item for item in entry["differences"]}
    assert by_arm["entropy"]["difference"] == pytest.approx(40.0)
    assert by_arm["entropy"]["standard_error"] == pytest.approx(0.0, abs=1e-9)
    assert by_arm["wide"]["difference"] == pytest.approx(-20.0)
    # Unpaired, the shared seed offsets count against the comparison; paired they cancel.
    assert by_arm["entropy"]["unpaired_standard_error"] > 10.0
    decomposition = entry["two_way"]
    assert decomposition["variance"]["interaction"] == pytest.approx(0.0, abs=1e-9)
    assert decomposition["shared_share"] == pytest.approx(1.0)
    assert decomposition["seed_effects"][1] == pytest.approx(-30.0 - 0.0)
    offsets = list(SEED_OFFSETS.values())
    spread = sum((value - sum(offsets) / 4) ** 2 for value in offsets) / 3
    assert decomposition["variance"]["seed_shared"] == pytest.approx(spread)
    control = next(item for item in entry["arms"] if item["arm"] == "control")
    assert control["mean"] == pytest.approx(1500.0)
    assert control["seed_sd"] == pytest.approx(spread**0.5)
    text = analysis.report(spec, result)
    assert text.startswith("SCREEN STAGE")


def test_the_variance_components_are_recovered_from_many_seeds(tmp_path):
    seeds = tuple(range(1, 201))
    spec = parse(write_spec(tmp_path, seeds=seeds))
    draw = random.Random(0)
    shared, interaction, measurement = 30.0, 15.0, 5.0
    offsets = {seed: draw.gauss(0.0, shared) for seed in seeds}
    cells = {
        (arm, seed): (
            base + offsets[seed] + draw.gauss(0.0, interaction) + draw.gauss(0.0, measurement),
            measurement,
        )
        for arm, base in ARMS.items()
        for seed in seeds
    }
    result = analysis.analyse(spec, ratings_csv(tmp_path / "r.csv", spec, cells))
    decomposition = result["sizes"][4]["two_way"]
    variance = decomposition["variance"]
    assert variance["seed_shared"] ** 0.5 == pytest.approx(shared, rel=0.15)
    assert variance["interaction"] ** 0.5 == pytest.approx(interaction, rel=0.15)
    assert decomposition["interaction_p"] < 1e-6
    expected_share = shared**2 / (shared**2 + interaction**2)
    assert decomposition["shared_share"] == pytest.approx(expected_share, abs=0.08)
    entropy = next(item for item in result["sizes"][4]["differences"] if item["arm"] == "entropy")
    low, high = entropy["interval"]
    assert low < 40.0 < high


def test_one_seed_uses_the_ratings_errors_and_skips_the_interaction(tmp_path):
    spec = parse(write_spec(tmp_path, seeds=(1,)))
    cells = {("control", 1): (1500.0, 6.0), ("entropy", 1): (1530.0, 8.0)}
    result = analysis.analyse(spec, ratings_csv(tmp_path / "r.csv", spec, cells))
    entry = result["sizes"][4]
    entropy = next(item for item in entry["differences"] if item["arm"] == "entropy")
    assert entropy["standard_error"] == pytest.approx(10.0)
    assert "one seed" in entropy["note"]
    assert entry["missing"] == ["wide/seed1"]
    assert "table" not in entry["two_way"]
    assert "needs 2 arms and 2 seeds" in analysis.report(spec, result)


def test_a_ratings_csv_without_its_columns_is_refused(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("agent,size,elo\nx,4,1000\n")
    with pytest.raises(ValueError, match="rating"):
        analysis.read_ratings(path)


def test_the_ratings_csv_is_written_from_the_store_with_run_labels(tmp_path):
    """write_ratings: per rating size a Bradley-Terry fit over the experiment's agents (a run
    with more wins rates higher; the anchor at 1000), agents named by their run labels."""
    from lean import game
    from lean.eval import NetworkAgent, ScriptedAgent, Store

    spec = parse(write_spec(tmp_path, seeds=(1,)))
    jobs = runner.plan(spec)
    spec.rating.store.parent.mkdir(parents=True)
    store = Store(str(spec.rating.store))
    anchor = store.add_agent(ScriptedAgent.of())
    wins = {"control/seed1": 30, "entropy/seed1": 40, "wide/seed1": 20}
    for job in jobs:
        job.final.parent.mkdir(parents=True, exist_ok=True)
        job.final.write_bytes(job.label.encode())  # distinct files, distinct agent ids
    for size in (4, 16, 64):
        conditions = store.add_conditions(game.GameConfig(), (size, size))
        for job in jobs:
            if job.kind != "rl":
                continue
            agent = store.add_agent(NetworkAgent(str(job.final), "ema"))
            results = [0] * wins[job.label] + [1] * (50 - wins[job.label])
            store.add_games(agent, anchor, conditions, [0] * 50, results, [100] * 50)
    runner.write_ratings(spec, jobs)
    rows = analysis.read_ratings(spec.rating.csv)
    assert {row["size"] for row in rows} == {4, 16, 64}
    four = {row["agent"]: row["rating"] for row in rows if row["size"] == 4}
    assert four["yardstick"] == pytest.approx(1000.0)
    assert four["entropy/seed1"] > four["control/seed1"] > four["wide/seed1"]
    assert set(analysis.tables(spec, rows)[4]) == {("control", 1), ("entropy", 1), ("wide", 1)}


def test_an_own_bc_arm_may_change_the_objective_levels(tmp_path):
    body = SPEC.replace("model = {{ width = 256 }}", "learn = {{ objective_levels = true }}")
    spec = parse(write_spec(tmp_path, body=body))
    assert spec.settings(spec.arm("wide"))["learn"]["objective_levels"] is True


# Review C8: the rating's game and sizes, the primary comparison, the screen count, the
# manifest checks, one commit per experiment and shared-BC arms.


@pytest.mark.parametrize(
    "change, message",
    [
        (("{{ size = 64, budget = 20 }}", "{{ size = 32, budget = 20 }}"), r"missing \[64\]"),
        (('arm = "entropy"\nsize = 4', 'arm = "control"\nsize = 4'), "primary.arm"),
        (('arm = "entropy"\nsize = 4', 'arm = "entropy"\nsize = 8'), "primary.size"),
        (('measure = "rating_difference"', 'measure = "wins"'), "primary.measure"),
        (('[primary]\narm = "entropy"\nsize = 4\nmeasure = "rating_difference"\n', ""), "primary"),
        (
            (
                "entropy_coefficient = 0.01 }}",
                "entropy_coefficient = 0.01 }}\ngame = {{ fog = false }}",
            ),
            "game changes need",
        ),
        (("entropy_coefficient = 0.01 }}", "bc_coefficient = 0.5 }}"), "BC settings"),
    ],
)
def test_the_review_rules_refuse_a_spec(tmp_path, change, message):
    with pytest.raises(SpecError, match=message):
        parse(write_spec(tmp_path, body=SPEC.replace(*change)))


def test_a_confirm_spec_must_name_its_screen_and_the_manifest_counts_its_arms(tmp_path):
    write_spec(tmp_path, "screen", "screen", seeds=(1,))
    with pytest.raises(SpecError, match="screened"):
        parse(write_spec(tmp_path, "confirm", "confirm", seeds=(5, 6)))
    spec = parse(
        write_spec(tmp_path, "confirm", "confirm", seeds=(5, 6), extra='screened = ["screen.toml"]')
    )
    assert runner.run(spec, launcher=fake_launcher([]), traced=False) == 0
    manifest = json.loads((spec.root / "manifest.json").read_text())
    assert manifest["screened_arms"] == 3 and manifest["seeds"] == [5, 6]
    assert manifest["primary"] == {"arm": "entropy", "size": 4, "measure": "rating_difference"}
    assert runner.manifest_problems(spec) == []
    cells = {(arm, seed): (1500.0 + seed, 5.0) for arm in ARMS for seed in (5, 6)}
    result = analysis.analyse(
        spec, ratings_csv(tmp_path / "r.csv", spec, cells), screened_arms=manifest["screened_arms"]
    )
    text = analysis.report(spec, result)
    lines = text.splitlines()
    primary = next(index for index, line in enumerate(lines) if line.startswith("PRIMARY"))
    secondary = next(index for index, line in enumerate(lines) if line.startswith("SECONDARY"))
    first_table = next(index for index, line in enumerate(lines) if line.startswith("== "))
    assert primary < secondary < first_table
    assert "screened arms" in text and ": 3" in text
    assert result["primary"]["difference"] == pytest.approx(0.0)


def test_a_started_confirm_takes_no_added_seeds_and_analyse_checks_the_manifest(tmp_path):
    write_spec(tmp_path, "screen", "screen", seeds=(1,))
    extra = 'screened = ["screen.toml"]'
    path = write_spec(tmp_path, "confirm", "confirm", seeds=(5, 6), extra=extra)
    assert (
        runner.run(parse(path), launcher=fake_launcher([], fail="control-seed5/rl"), traced=False)
        == 1
    )
    grown = parse(write_spec(tmp_path, "confirm", "confirm", seeds=(5, 6, 7), extra=extra))
    calls = []
    assert runner.run(grown, launcher=fake_launcher(calls), traced=False) == 2 and calls == []
    assert any("no added seeds" in problem for problem in runner.manifest_problems(grown))


def test_the_baseline_cannot_change_under_a_started_experiment(tmp_path):
    path = write_spec(tmp_path, seeds=(1,))
    runner.run(parse(path), launcher=fake_launcher([], fail="control-seed1/rl"), traced=False)
    text = path.read_text().replace('arm = "entropy"', 'arm = "control"')
    path.write_text(text.replace("seeds = [1]", 'seeds = [1]\nbaseline = "entropy"'))
    problems = runner.manifest_problems(parse(path))
    assert any(problem.startswith("baseline") for problem in problems)


def test_a_commit_other_than_the_experiments_is_refused_unless_allowed(tmp_path):
    spec = parse(write_spec(tmp_path, seeds=(1,)))
    spec.root.mkdir(parents=True)
    (spec.root / "manifest.json").write_text(json.dumps({"commits": ["abc"], "jobs": {}}))
    calls = []
    assert runner.run(spec, launcher=fake_launcher(calls), traced=False) == 2 and calls == []
    assert (
        runner.run(spec, launcher=fake_launcher(calls), traced=False, allow_mixed_commits=True) == 0
    )
    manifest = json.loads((spec.root / "manifest.json").read_text())
    assert manifest["commits"] == ["abc", "untraced"]


def test_the_rating_plays_in_the_specs_game_with_the_standard_spawn(tmp_path):
    from lean import game
    from lean.eval.__main__ import settings_game

    body = SPEC.replace("[base.learn]", "[base.game]\narena_radius = 5000.0\n\n[base.learn]")
    spec = parse(write_spec(tmp_path, body=body))
    rated = runner.rating_game(spec)
    assert rated.arena_radius == 5000.0 and rated.training_spawn is False
    assert rated == game.GameConfig(arena_radius=5000.0)
    assert runner.run(spec, launcher=fake_launcher([]), traced=False) == 0
    settings = runner.rating_settings_path(spec)
    assert json.loads(settings.read_text()) == {"game": {"arena_radius": 5000.0}}
    assert settings_game(str(settings)) == rated
