import dataclasses
import json

import pytest

from lean.game import GameConfig
from lean.learn import LearnConfig
from lean.model import ModelConfig
from lean.runcodes import manifest
from lean.runcodes.codes import RunCode, parse, seed_letter
from lean.runcodes.names import names
from lean.runcodes.register import plan_codes
from lean.runcodes.registry import MissingBaselineError, Registry
from lean.runcodes.resolve import from_settings, read_wandb_record
from lean.runcodes.settings import UnmappedSettingError, flatten, load_map

MAPPING = {
    "run.code_epoch": "both",
    "run.bc_updates": "bc",
    "run.rl_updates": "rl",
    "learn.next_state_coefficient": "both",
    "learn.epochs": "both",
    "learn.minibatches": "both",
    "learn.learning_rate": "both",
    "learn.warmup_steps": "rl",
    "learn.bc_coefficient": "bc",
    "learn.checkpoint_every": "none",
    "model.opponent_win_rate_critic": "rl",
    "model.state_critic": "both",
    "game.arena_radius": "both",
}
BASELINE = {
    "run.code_epoch": 0,
    "run.bc_updates": 96,
    "run.rl_updates": 96,
    "learn.next_state_coefficient": 0.02,
    "learn.epochs": 4,
    "learn.minibatches": 32,
    "learn.learning_rate": 3e-4,
    "learn.warmup_steps": 2000,
    "learn.bc_coefficient": 1.0,
    "model.opponent_win_rate_critic": False,
    "model.state_critic": False,
    "game.arena_radius": 4200.0,
}


def resolved(stage="all", seed=0, **changes) -> dict:
    """A resolved config over BASELINE; `changes` are "section.name" overrides."""
    config = {
        "meta": {"stage": stage, "seed": seed, "start": None},
        "run": {},
        "learn": {"checkpoint_every": 10},
        "model": {},
        "game": {},
    }
    for key, value in {**BASELINE, **changes}.items():
        section, name = key.split(".")
        config[section][name] = value
    return config


@pytest.fixture
def registry() -> Registry:
    return Registry(dict(BASELINE), {}, MAPPING)


def number(registry, config, stage) -> int | None:
    return registry.find(registry.flat(config), stage)


def test_seed_letters():
    assert [seed_letter(seed) for seed in (0, 1, 2, 25)] == ["A", "B", "C", "Z"]
    assert str(RunCode(7, 1, 7, 2)) == "B7BR7C"
    with pytest.raises(ValueError):
        seed_letter(26)


@pytest.mark.parametrize(
    "text", ["B7AR7B", "b7ar7b", "B 7 A R 7 B", "b-7-a, r-7-b", "B7A_R7B", " B7a R7b "]
)
def test_parse_tolerant_input_gives_the_canonical_code(text):
    code = parse(text)
    assert str(code) == "B7AR7B"
    assert (code.bc_number, code.bc_seed, code.rl_number, code.rl_seed) == (7, 0, 7, 1)
    assert code.bc_code == RunCode(7, 0)


def test_parse_a_bc_code_and_rejects_nonsense():
    assert str(parse("b 7 a")) == "B7A"
    for bad in ("", "R7A", "B7", "B7AR7", "B7ARA", "7A"):
        with pytest.raises(ValueError):
            parse(bad)


def test_a_code_outside_the_manifest_is_an_error():
    rows = [manifest.Row(code="B7A")]
    assert manifest.canonical("b 7 a", rows) == "B7A"
    with pytest.raises(KeyError, match="B8A is not in the manifest"):
        manifest.canonical("B8A", rows)


def test_same_state_same_number_different_state_new_number(registry):
    first = registry.assign(*(registry.flat(resolved()),) * 2)
    again = registry.assign(*(registry.flat(resolved(seed=5)),) * 2)
    assert first == again == (1, 1) and len(registry.states) == 1  # both stages share it
    other = registry.assign(
        *(registry.flat(resolved(**{"learn.next_state_coefficient": 0.1})),) * 2
    )
    assert other == (2, 2)
    assert registry.states[1]["learn.next_state_coefficient"] == 0.02


def test_settings_of_class_none_do_not_change_the_number(registry):
    registry.assign(*(registry.flat(resolved()),) * 2)
    config = resolved()
    config["learn"]["checkpoint_every"] = 99
    assert number(registry, config, "bc") == number(registry, config, "rl") == 1


def test_bc_projection_reuses_the_bc_number(registry):
    base = registry.flat(resolved())
    registry.assign(base, base)
    rl_only = registry.flat(resolved(**{"model.opponent_win_rate_critic": True}))
    bc_number, rl_number = registry.assign(None, rl_only)
    assert (bc_number, rl_number) == (None, 2)
    full = registry.flat(resolved(**{"model.opponent_win_rate_critic": True}))
    assert registry.find(full, "bc") == 1
    assert registry.find(full, "rl") == 2


def test_bc_only_change_does_not_reuse_in_bc_but_reuses_in_rl(registry):
    base = registry.flat(resolved())
    registry.assign(base, base)
    changed = registry.flat(resolved(**{"learn.bc_coefficient": 0.5}))
    assert registry.find(changed, "bc") is None
    assert registry.find(changed, "rl") == 1


def test_lowest_matching_number_wins(registry):
    base = registry.flat(resolved())
    registry.assign(base, base)
    other = registry.flat(resolved(**{"model.opponent_win_rate_critic": True}))
    registry.assign(None, other)
    # a third state differs from the first only in RL-only settings
    both = registry.flat(
        resolved(**{"model.opponent_win_rate_critic": True, "learn.warmup_steps": 5})
    )
    registry.assign(None, both)
    assert registry.find(base, "bc") == 1
    assert registry.find(both, "bc") == 1


def test_unmapped_setting_is_refused_by_name(registry):
    config = resolved()
    config["model"]["new_option"] = True
    with pytest.raises(UnmappedSettingError, match="model.new_option"):
        flatten(config, MAPPING)
    with pytest.raises(UnmappedSettingError, match="model.new_option"):
        registry.assign(*(registry.flat(config),) * 2)
    assert registry.states == {}


def test_a_setting_unknown_to_the_baseline_asks_to_extend_it(registry):
    base = registry.flat(resolved())
    registry.assign(base, base)
    registry.mapping["model.extra"] = "both"
    config = resolved()
    config["model"]["extra"] = 1
    with pytest.raises(MissingBaselineError, match="model.extra"):
        registry.find(registry.flat(config), "bc")
    registry.baseline["model.extra"] = 1
    assert registry.find(registry.flat(config), "bc") == 1


def test_the_real_map_covers_every_config_field():
    mapping = load_map()
    fields = {
        f"{section}.{field.name}"
        for section, cls in (("learn", LearnConfig), ("model", ModelConfig), ("game", GameConfig))
        for field in dataclasses.fields(cls)
    }
    assert fields - set(mapping) == set()
    assert mapping["learn.next_state_coefficient"] == "both"
    assert mapping["model.opponent_win_rate_critic"] == "rl"
    assert mapping["model.state_critic"] == "both"


def test_plan_codes_for_a_full_run_and_an_rl_run_from_it(registry):
    rows = []
    full = plan_codes(resolved(seed=0), registry, rows, None)
    assert (str(full.bc), str(full.rl)) == ("B1A", "B1AR1A")
    rows += [manifest.Row(code="B1A"), manifest.Row(code="B1AR1A")]
    opponent = resolved(stage="rl", seed=2, **{"model.opponent_win_rate_critic": True})
    plan = plan_codes(opponent, registry, rows, "b 1 a")
    assert plan.bc is None and str(plan.rl) == "B1AR2C"
    started = dict(opponent, meta=dict(opponent["meta"], start="data/runs/x/step_1"))
    with pytest.raises(ValueError, match="needs the BC run"):
        plan_codes(started, registry, rows, None)
    with pytest.raises(KeyError, match="B5A is not in the manifest"):
        plan_codes(opponent, registry, rows, "B5A")


def test_a_bc_run_whose_bc_settings_match_an_earlier_state_is_that_number(registry):
    plan_codes(resolved(), registry, [], None)
    full_eight = resolved(**{"model.opponent_win_rate_critic": True})
    plan = plan_codes(full_eight, registry, [], None)
    assert (str(plan.bc), str(plan.rl)) == ("B1A", "B1AR2A")
    later = plan_codes(resolved(**{"learn.bc_coefficient": 0.5}), registry, [], None)
    assert str(later.bc) == "B3A"


def test_name_forms_collapse_when_both_stages_share_the_state(registry):
    registry.assign(*(registry.flat(resolved(**{"learn.next_state_coefficient": 0.1})),) * 2)
    same_seed = names(parse("B1AR1A"), registry)
    assert same_seed.medium == "ns010 · bc s0 → rl s0"
    assert same_seed.words == "Next state 010, seed 0"
    other_seed = names(parse("B1AR1B"), registry)
    assert other_seed.medium == "ns010 · bc s0 → rl s1"
    assert other_seed.words == "Next state 010, BC seed 0, RL seed 1"
    bc_only = names(parse("B1A"), registry)
    assert bc_only.medium == "bc:ns010-s0"
    assert bc_only.words == "Next state 010, seed 0"


def test_name_forms_when_the_stages_differ(registry):
    registry.assign(*(registry.flat(resolved(**{"learn.next_state_coefficient": 0.1})),) * 2)
    rl = registry.flat(
        resolved(**{"learn.next_state_coefficient": 0.1, "model.opponent_win_rate_critic": True})
    )
    registry.assign(None, rl)
    generated = names(parse("B1AR2C"), registry)
    assert generated.medium == "bc:ns010-s0 → rl:ns010+opp-s2"
    assert generated.words == "BC: Next state 010, seed 0 · RL: win-rate critic, seed 2"
    assert (generated.directory, generated.unit, generated.rating) == (
        "B1AR2C_ns010-opp",
        "bnb-B1AR2C",
        "out-B1AR2C",
    )
    assert names(parse("B1A"), registry).directory == "B1A_ns010"


@pytest.mark.parametrize(
    ("changes", "tag"),
    [
        ({"learn.next_state_coefficient": 0.0}, "ns000"),
        ({"learn.next_state_coefficient": 0.02}, "ns002"),
        ({"learn.next_state_coefficient": 0.3}, "ns030"),
        ({"learn.next_state_coefficient": 0.1, "model.state_critic": True}, "ns010+ego"),
        (
            {"learn.minibatches": 8, "learn.learning_rate": 6e-4, "learn.warmup_steps": 512},
            "ns002+e4m8",
        ),
        ({"learn.learning_rate": 6e-4}, "ns002+learning_rate=0.0006"),
        ({"run.bc_updates": 48}, "ns002+bc_updates=48"),
    ],
)
def test_tags_come_from_the_settings(registry, changes, tag):
    state = registry.flat(resolved(**changes))
    registry.assign(state, state)
    assert names(parse("B1A"), registry).medium == f"bc:{tag}-s0"


def test_a_16_v_16_specialist_gets_the_v_tag():
    mapping = {**MAPPING, "learn.team_size_minimum": "both", "learn.team_size_maximum": "both"}
    baseline = {**BASELINE, "learn.team_size_minimum": 4, "learn.team_size_maximum": 4}
    registry = Registry(baseline, {}, mapping)
    config = resolved(**{"learn.team_size_minimum": 16, "learn.team_size_maximum": 16})
    state = flatten(config, mapping)
    registry.assign(state, state)
    assert names(parse("B1A"), registry).medium == "bc:ns002+v16-s0"


def test_a_lopsided_league_gets_the_lop_tag_on_its_rl_stage():
    mapping = {**MAPPING, "learn.lopsided_splits": "rl"}
    baseline = {**BASELINE, "learn.lopsided_splits": []}
    registry = Registry(baseline, {}, mapping)
    config = resolved(**{"learn.lopsided_splits": [[3, 4], [3, 5], [2, 4]]})
    plain = flatten(resolved(), mapping)
    registry.assign(plain, plain)
    registry.assign(None, flatten(config, mapping))
    generated = names(parse("B1AR2A"), registry)
    assert generated.medium == "bc:ns002-s0 → rl:ns002+lop3v4-3v5-2v4-s0"
    assert generated.words.endswith("RL: lopsided league 3v4 3v5 2v4, seed 0")
    assert generated.directory == "B1AR2A_ns002-lop3v4-3v5-2v4"


def test_the_lopsided_spread_counts_only_with_the_lopsided_league():
    mapping = {
        **MAPPING,
        "learn.lopsided_splits": "rl",
        "learn.lopsided_ratio_maximum": "rl",
        "learn.lopsided_spread": "rl",
    }
    # Runs from before the spread setting: no value, the baseline's 0.
    baseline = {
        **BASELINE,
        "learn.lopsided_splits": [],
        "learn.lopsided_ratio_maximum": 2.0,
        "learn.lopsided_spread": 0.0,
    }
    registry = Registry(baseline, {}, mapping)
    splits = [[3, 4], [3, 5], [2, 4]]
    old = flatten(resolved(**{"learn.lopsided_splits": splits}), mapping)
    assert "learn.lopsided_spread" not in old
    plain = flatten(resolved(), mapping)
    registry.assign(plain, plain)
    registry.assign(None, old)
    # A run without the league is the old state whatever its spread.
    without = flatten(resolved(**{"learn.lopsided_spread": 0.25}), mapping)
    assert "learn.lopsided_spread" not in without and registry.find(without, "rl") == 1
    # With the league a spread is a new state; 0 is the old one.
    zero = resolved(**{"learn.lopsided_splits": splits})
    assert registry.find(flatten(zero, mapping), "rl") == 2
    wide = resolved(
        **{
            "learn.lopsided_splits": [*splits, [2, 5], [2, 6]],
            "learn.lopsided_ratio_maximum": 3.0,
            "learn.lopsided_spread": 0.25,
        }
    )
    registry.assign(None, flatten(wide, mapping))
    generated = names(parse("B1AR3A"), registry)
    assert generated.medium == (
        "bc:ns002-s0 → rl:ns002+lop3v4-3v5-2v4-2v5-2v6+lopsided_spread=0.25-s0"
    )


def test_manifest_round_trip_and_checks(tmp_path, registry):
    registry.assign(*(registry.flat(resolved()),) * 2)
    path = tmp_path / "runs.md"
    path.write_text(f"# Runs\n\n{manifest.BEGIN}\n{manifest.END}\n\nafter\n")
    rows = [
        manifest.Row(code="B1A", directory="data/runs/a", verdict="v"),
        manifest.Row(code="B1AR1B", directory="data/runs/b", state="unverified: not started"),
    ]
    manifest.write_rows(rows, registry, path)
    text = path.read_text()
    assert text.startswith("# Runs") and text.endswith("after\n")
    assert "ns002 · bc s0 → rl s1" in text
    assert manifest.read_rows(path) == rows
    assert manifest.check(rows, registry) == []
    assert manifest.check([rows[1]], registry) == ["B1AR1B: its BC run B1A has no row"]
    assert manifest.check(rows + [rows[0]], registry) == ["B1A: twice in the manifest"]
    bad = manifest.Row(code="B9A")
    assert "number 9 is not in the registry" in manifest.check([bad], registry)[0]
    with pytest.raises(ValueError, match="pipe"):
        manifest.render_table([manifest.Row(code="B1A", verdict="a|b")], registry)


def test_the_wandb_record_reader_finds_the_configs(tmp_path):
    def entry(key: str, value: dict) -> bytes:
        body = json.dumps(value).encode()
        return (
            b"\n"
            + bytes([len(key)])
            + key.encode()
            + b"\x82\x01"
            + bytes([128 + len(body), 1])
            + body
        )

    commit = b'\n\x06commit\x82\x01\x2a"' + b"a" * 40 + b'"'
    sections = b"".join(entry(key, {key: 1}) for key in ("plan", "learn", "model", "game"))
    path = tmp_path / "run.wandb"
    path.write_bytes(b"\x00junk" + commit + sections)
    record = read_wandb_record(path)
    assert record["plan"] == {"plan": 1}
    assert record["game"] == {"game": 1}
    assert record["commit"] == "a" * 40


def test_the_repository_manifest_is_consistent_and_its_names_are_generated():
    registry = Registry.load()
    rows = manifest.read_rows()
    assert manifest.check(rows, registry) == []
    assert manifest.render_table(rows, registry) in manifest.MANIFEST_PATH.read_text()


def test_repeat_suffix_parses_prints_and_names(registry):
    code = parse("b 1 a r 1 a .2")
    assert str(code) == "B1AR1A.2" and code.repeat == 2
    assert str(parse("B1A.3")) == "B1A.3"
    assert str(parse("B1AR1A")) == "B1AR1A"
    assert str(code.bc_code) == "B1A"
    registry.assign(*(registry.flat(resolved()),) * 2)
    generated = names(code, registry)
    assert generated.medium == "ns002 · bc s0 → rl s0 (repeat 2)"
    assert (generated.directory, generated.unit, generated.rating) == (
        "B1AR1A.2_ns002",
        "bnb-B1AR1A.2",
        "out-B1AR1A.2",
    )
    rows = [manifest.Row(code="B1A"), manifest.Row(code="B1AR1A"), manifest.Row(code="B1AR1A.2")]
    assert manifest.check(rows, registry) == []
    assert manifest.check([rows[0], rows[1], manifest.Row(code="B1AR1A.3")], registry) == []
    assert manifest.check(rows[:1] + rows[2:], registry) == [
        "B1AR1A.2: the run it repeats has no row"
    ]
    assert manifest.canonical("b1ar1a .2", rows) == "B1AR1A.2"


def test_plan_codes_gives_a_repeat_the_same_numbers(registry):
    first = plan_codes(resolved(), registry, [], None)
    again = plan_codes(resolved(), registry, [], None, repeat=2)
    assert str(first.rl) == "B1AR1A" and str(again.rl) == "B1AR1A.2"
    assert str(again.bc) == "B1A.2"
    assert len(registry.states) == 1


def test_a_new_code_epoch_makes_the_same_settings_a_new_state(registry):
    first = plan_codes(resolved(), registry, [], None)
    assert str(first.bc) == "B1A" and registry.states[1]["run.code_epoch"] == 0
    assert registry.bump_epoch("abc1234", "a training rule changed") == 1
    after = plan_codes(resolved(), registry, [], None)
    assert (str(after.bc), str(after.rl)) == ("B2A", "B2AR2A")
    assert registry.epochs[-1] == {
        "epoch": 1,
        "commit": "abc1234",
        "reason": "a training rule changed",
    }
    old = plan_codes(resolved(), registry, [], None, epoch=0)
    assert str(old.bc) == "B1A"


def test_an_exploit_run_not_started_resolves_with_the_exploit_settings():
    """--exploit: the learner's exploit settings (lean.exploit.exploit_config) over the
    defaults, and the target in meta; without it the defaults, which differ."""
    from lean.exploit import exploit_config

    def as_resolved(config):  # the config as a resolved file holds it: JSON's types
        return json.loads(json.dumps(dataclasses.asdict(config)))

    resolved = from_settings(None, stage="rl", seed=2, exploit="run/rl.pt:ema")
    assert resolved["meta"]["exploit"] == "run/rl.pt:ema"
    assert resolved["learn"] == as_resolved(exploit_config(LearnConfig()))
    plain = from_settings(None, stage="rl", seed=2)
    assert plain["meta"]["exploit"] is None and plain["learn"] == as_resolved(LearnConfig())
    assert plain["learn"] != resolved["learn"]


def test_an_rl_run_from_fresh_weights_is_a_b0_code(registry):
    config = resolved(stage="rl", seed=2, **{"model.opponent_win_rate_critic": True})
    plan = plan_codes(config, registry, [], None)
    assert plan.bc is None and str(plan.rl) == "B0CR1C"
    assert plan.rl.is_scratch and plan.rl.bc_number == 0
    started = dict(config, meta=dict(config["meta"], start="data/runs/x/step_1"))
    with pytest.raises(ValueError, match="needs the BC run"):
        plan_codes(started, registry, [], None)


def test_b0_names_and_manifest_checks(registry, tmp_path):
    registry.assign(None, registry.flat(resolved(**{"model.opponent_win_rate_critic": True})))
    generated = names(parse("b0c r1c"), registry)
    assert generated.code == "B0CR1C"
    assert generated.medium == "scratch (no BC) → rl:ns002+opp-s2"
    assert generated.words == "No BC (fresh weights), RL: Next state 002, win-rate critic, seed 2"
    assert generated.directory == "B0CR1C_ns002-opp"
    assert names(parse("B0CR1C.2"), registry).medium.endswith("(repeat 2)")
    with pytest.raises(ValueError, match="needs its RL stage"):
        names(parse("B0C"), registry)
    row = manifest.Row(code="B0CR1C", bc_source="none (fresh weights)")
    assert manifest.check([row], registry) == []
    assert "needs its RL stage" in manifest.check([manifest.Row(code="B0C")], registry)[0]
    path = tmp_path / "runs.md"
    path.write_text(f"{manifest.BEGIN}\n{manifest.END}\n")
    manifest.write_rows([row], registry, path)
    assert manifest.read_rows(path) == [row]
    assert "scratch (no BC)" in path.read_text()
