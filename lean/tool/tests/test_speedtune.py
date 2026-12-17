"""lean.tool.speedtune: candidates, the choice, the output parse and a sweep with fake trials."""

import json

import pytest

from lean.learn import speed_profile
from lean.tool import speedtune
from lean.tool.speedtune import Candidate

DEFAULT = Candidate(2, 6, True)


def test_micro_batch_sizes_must_divide_every_minibatch():
    # 3,072 views in 32 minibatches: 96 each.
    assert speedtune.minibatch_sizes(3072, 32) == {96}
    assert all(speedtune.valid_micro_batch(size, 3072, 32) for size in (1, 2, 4, 8, 16, 32, 96))
    assert not speedtune.valid_micro_batch(64, 3072, 32)
    assert not speedtune.valid_micro_batch(192, 3072, 32)
    # 100 views in 3 minibatches: 34, 33, 33.
    assert speedtune.minibatch_sizes(100, 3) == {34, 33}
    assert speedtune.valid_micro_batch(1, 100, 3) and not speedtune.valid_micro_batch(2, 100, 3)


def test_the_first_stage_varies_the_micro_batch_and_skips_invalid_sizes():
    candidates, invalid = speedtune.first_stage([32, 2, 64, 8], DEFAULT, 3072, 32, 3072)
    assert [candidate.micro_batch_views for candidate in candidates] == [2, 8, 32]
    assert all(candidate.policy_step_chunks == 6 for candidate in candidates)
    assert all(candidate.stream_rollout for candidate in candidates)
    assert [candidate.micro_batch_views for candidate, _ in invalid] == [64]


def test_the_second_stage_skips_measured_and_invalid_combinations():
    measured = [Candidate(8, 6, True), Candidate(2, 6, True)]
    candidates, invalid = speedtune.second_stage(8, [1, 6, 7], [True, False], measured, 3072)
    assert candidates == [Candidate(8, 1, True), Candidate(8, 1, False), Candidate(8, 6, False)]
    assert {candidate for candidate, _ in invalid} == {
        Candidate(8, 7, True),
        Candidate(8, 7, False),
    }


def trial(views, chunks, stream, seconds, peak, status="ok"):
    return dict(
        name=Candidate(views, chunks, stream).name,
        micro_batch_views=views,
        policy_step_chunks=chunks,
        stream_rollout=stream,
        status=status,
        update_seconds=seconds,
        peak_allocated_gib=peak,
    )


def test_choose_takes_the_fastest_that_fits():
    trials = [
        trial(2, 6, True, 37.0, 3.0),
        trial(8, 6, True, 30.0, 5.0),
        trial(32, 6, True, 20.0, 15.0),  # past 85% of 16 GiB
        trial(16, 6, True, None, None, status="oom"),
    ]
    chosen = speedtune.choose(trials, DEFAULT.values(), 16.0, 0.85, 0.03)
    assert chosen["micro_batch_views"] == 8


def test_ties_go_to_the_default_then_to_the_lower_peak():
    trials = [trial(2, 6, True, 30.5, 3.0), trial(8, 6, True, 30.0, 5.0)]
    assert speedtune.choose(trials, DEFAULT.values(), 16.0, 0.85, 0.03)["micro_batch_views"] == 2
    trials = [trial(4, 6, True, 30.5, 3.0), trial(8, 6, True, 30.0, 5.0), trial(2, 6, True, 40, 2)]
    assert speedtune.choose(trials, DEFAULT.values(), 16.0, 0.85, 0.03)["micro_batch_views"] == 4
    # Past the tolerance the faster wins.
    trials = [trial(2, 6, True, 32.0, 3.0), trial(8, 6, True, 30.0, 5.0)]
    assert speedtune.choose(trials, DEFAULT.values(), 16.0, 0.85, 0.03)["micro_batch_views"] == 8
    assert (
        speedtune.choose([trial(2, 6, True, 1.0, 20.0)], DEFAULT.values(), 16, 0.85, 0.03) is None
    )


def test_parse_output_times_the_updates_after_the_warmup():
    lines = [
        "model: recurrence rg_lru",
        *(
            f"bc update {index} steps 1 agent_steps 2 scripted_win_rate 0.5 "
            f"peak_allocated_gib {2.0 + index:.2f} policy/kl=1 perf/collect_seconds={collect} "
            f"perf/learn_seconds={learn} perf/gpu_temperature_c=60"
            for index, (collect, learn) in enumerate([(50, 90), (5, 30), (4, 31), (6, 29)])
        ),
        "bc update 3 detail x=1",
    ]
    measured = speedtune.parse_output("\n".join(lines), warmup=2)
    assert measured["steady_updates"] == 2
    assert measured["collect_seconds"] == pytest.approx(5.0)
    assert measured["learn_seconds"] == pytest.approx(30.0)
    assert measured["update_seconds"] == pytest.approx(35.0)
    assert measured["peak_allocated_gib"] == pytest.approx(5.0)
    assert speedtune.out_of_memory("torch.OutOfMemoryError: CUDA out of memory.")


def test_a_sweep_is_staged_records_every_trial_and_writes_the_profile(monkeypatch, tmp_path):
    """Fake trials: larger micro-batches are faster up to 8, 32 runs out of memory; streaming
    off is 10% faster, one chunk changes nothing."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache" / "inductor"))
    monkeypatch.setattr(speedtune, "card_memory_gib", lambda: ("NVIDIA GeForce RTX 5080", 16.0))
    seconds = {2: 37.0, 4: 33.0, 8: 30.0, 16: 30.5}
    ran = []

    def fake_trial(candidate, arguments, out, timeout):
        ran.append(candidate)
        common = dict(
            name=candidate.name,
            **candidate.values(),
            return_code=0,
            wall_seconds=1.0,
            collect_seconds=1.0,
            learn_seconds=1.0,
            steady_updates=2,
            gpu="NVIDIA GeForce RTX 5080",
            shape_key="0123456789abcdef",
            log="x.log",
        )
        if candidate.micro_batch_views == 32:
            return {**common, "status": "oom", "update_seconds": None, "peak_allocated_gib": None}
        time_taken = seconds[candidate.micro_batch_views] * (
            1.0 if candidate.stream_rollout else 0.9
        )
        return {
            **common,
            "status": "ok",
            "update_seconds": time_taken,
            "peak_allocated_gib": candidate.micro_batch_views / 4.0,
        }

    monkeypatch.setattr(speedtune, "run_trial", fake_trial)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"learn": {}}))
    out = tmp_path / "sweep"
    speedtune.main(["--settings", str(settings), "--out", str(out)])
    assert [candidate.micro_batch_views for candidate in ran[:5]] == [2, 4, 8, 16, 32]
    assert set(ran[5:]) == {Candidate(8, 1, True), Candidate(8, 1, False), Candidate(8, 6, False)}
    lines = [json.loads(line) for line in (out / speedtune.TRIALS_FILE).read_text().splitlines()]
    assert len(lines) == 8
    profile = json.loads((out / speedtune.PROFILE_FILE).read_text())
    # 8 / 1 / device and 8 / 6 / device tie (equal times): the lower peak, then the first.
    assert profile["chosen"]["micro_batch_views"] == 8
    assert profile["chosen"]["stream_rollout"] is False
    assert profile["default_update_seconds"] == 37.0
    cached = speed_profile.profile_path("NVIDIA GeForce RTX 5080", "0123456789abcdef")
    assert speed_profile.read_profile(cached)["chosen"] == profile["chosen"]
