"""lean.learn.speed_profile: the run-shape key, the profile files and their precedence."""

import dataclasses
import json

import pytest

from lean.game.core import GameConfig
from lean.learn import speed_profile
from lean.learn.config import LearnConfig
from lean.model.policy import ModelConfig

GAME = GameConfig()
MODEL = ModelConfig.for_arena(GAME.arena_radius)


def key(config=LearnConfig(), model_config=MODEL, game_config=GAME, environments=2048):
    return speed_profile.shape_key(config, model_config, game_config, environments)


def test_the_same_settings_give_the_same_key():
    assert key() == key(LearnConfig(), dataclasses.replace(MODEL), dataclasses.replace(GAME))
    assert len(key()) == speed_profile.KEY_LENGTH


@pytest.mark.parametrize(
    "changes",
    [
        dict(team_size_minimum=8, team_size_maximum=8),
        dict(environments=4096),
        dict(segment_ticks=256),
        dict(minibatches=16),
        dict(self_play_share=0.25),  # a float, but it changes the seats
    ],
)
def test_a_shape_setting_changes_the_key(changes):
    assert key(dataclasses.replace(LearnConfig(), **changes)) != key()


def test_the_model_the_environments_and_the_game_are_in_the_key():
    assert key(model_config=dataclasses.replace(MODEL, width=256)) != key()
    assert key(model_config=dataclasses.replace(MODEL, blocks=3)) != key()
    assert key(environments=1024) != key()
    assert key(game_config=dataclasses.replace(GAME, field_count=6)) != key()


@pytest.mark.parametrize(
    "changes",
    [
        dict(micro_batch_views=16),
        dict(policy_step_chunks=1),
        dict(stream_rollout=False),
        dict(learning_rate=1e-4),
        dict(rl_updates=96, bc_updates=12, checkpoint_every=5),
        dict(live_snapshots=True, diagnostics_every=0),
    ],
)
def test_speed_settings_and_bookkeeping_keep_the_key(changes):
    assert key(dataclasses.replace(LearnConfig(), **changes)) == key()


def test_profile_path_names_the_gpu_and_the_key_next_to_the_inductor_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache" / "inductor"))
    path = speed_profile.profile_path("NVIDIA GeForce RTX 5080", "abc")
    assert path == tmp_path / "cache" / "speed-profiles" / "nvidia-geforce-rtx-5080-abc.json"


def write(path, chosen):
    path.write_text(json.dumps({"chosen": chosen}))
    return path


def test_read_profile_refuses_a_missing_or_malformed_choice(tmp_path):
    good = dict(micro_batch_views=8, policy_step_chunks=1, stream_rollout=False)
    assert speed_profile.read_profile(write(tmp_path / "good.json", good))["chosen"] == good
    assert speed_profile.read_profile(tmp_path / "missing.json") is None
    assert speed_profile.read_profile(write(tmp_path / "none.json", None)) is None
    bad = {**good, "micro_batch_views": 0}
    assert speed_profile.read_profile(write(tmp_path / "bad.json", bad)) is None
    partial = {"micro_batch_views": 8}
    assert speed_profile.read_profile(write(tmp_path / "partial.json", partial)) is None


def test_explicit_settings_win_over_the_profile_over_the_config():
    profile = {"chosen": dict(micro_batch_views=16, policy_step_chunks=1, stream_rollout=False)}
    config = LearnConfig(micro_batch_views=4)
    resolved, sources = speed_profile.resolve(config, {"micro_batch_views"}, profile)
    assert resolved.micro_batch_views == 4
    assert resolved.policy_step_chunks == 1 and resolved.stream_rollout is False
    assert sources == dict(
        micro_batch_views="settings", policy_step_chunks="profile", stream_rollout="profile"
    )
    unchanged, sources = speed_profile.resolve(config, set(), None)
    assert unchanged == config and set(sources.values()) == {"config"}
