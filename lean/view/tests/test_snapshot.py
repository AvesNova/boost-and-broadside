"""The adaption layer reads lean's state as the game has it (values read from the code)."""

import dataclasses

import numpy as np
import pytest
import torch

from lean import game, scripted
from lean.contract import BULLET_SLOTS, REAL
from lean.game import core
from lean.game.tests.values import game_value
from lean.view.index_map import build
from lean.view.match import MatchSettings, record
from lean.view.snapshot import snapshot, to_v2


def played(config: core.GameConfig, sizes=(2, 2), ticks: int = 40, seed: int = 0):
    """A deal and `ticks` scripted ticks: (states, step outputs)."""
    generator = torch.Generator().manual_seed(seed)
    slots = sum(sizes)
    state = game.deal(config, 1, slots, torch.tensor([list(sizes)]), generator, "cpu")
    agent = scripted.ScriptedConfig()
    states, outs = [state], [None]
    for _ in range(ticks):
        uniforms = scripted.draw_uniforms(1, slots, generator, "cpu")
        action, _ = scripted.decide(agent, state, None, None, uniforms)
        state, out = game.tick(config, state, action, generator)
        states.append(state)
        outs.append(out)
    return states, outs


def test_ships_read_the_card_and_the_state():
    config = core.GameConfig()
    states, outs = played(config)
    frame = snapshot(config, states[-1], step_out=outs[-1], previous=states[-2])
    ships = frame.ships
    assert len(ships.x) == 4 and list(ships.team) == [0, 0, 1, 1]
    np.testing.assert_allclose(ships.hit_radius, game_value("hit_radius", config))
    for name in ("vision_ahead", "vision_side", "vision_behind"):
        np.testing.assert_allclose(getattr(ships, name), game_value(name, config))
    np.testing.assert_allclose(ships.vision_range, game_value("tracking_range", config))
    np.testing.assert_allclose(ships.x, states[-1].x[0].numpy())
    shield = states[-1].shield[0].numpy() / game_value("max_shield", config)
    np.testing.assert_allclose(ships.shield, shield, rtol=1e-6)
    assert ((ships.energy >= 0) & (ships.energy <= 1)).all()
    assert frame.arena_radius == config.arena_radius
    shrunk = config.arena_radius - config.zone_shrink_speed * 40 * config.tick_length
    assert frame.boundary_radius == pytest.approx(shrunk)
    assert frame.tick == 40 and frame.clock == pytest.approx(40 * config.tick_length)
    in_use = int(core.field_mask(states[-1].fields)[0].sum())
    assert len(frame.fields.x) == in_use
    # A team always sees its own ships.
    for team in (0, 1):
        assert ships.visible[team][ships.team == team].all()
        assert not ships.tracked[team][ships.team == team].any()


@pytest.mark.slow
def test_bullets_keep_every_slot_and_only_real_ones_are_active():
    config = core.GameConfig()
    states, outs = played(config, ticks=300)
    # The last tick with a real bullet in flight.
    tick = max(t for t in range(1, len(states)) if (states[t].bullet_state == REAL).any())
    state = states[tick]
    frame = snapshot(config, state, step_out=outs[tick], previous=states[tick - 1])
    bullets = frame.bullets
    assert len(bullets.x) == 4 * BULLET_SLOTS
    real = (state.bullet_state[0] == REAL).reshape(-1).numpy()
    np.testing.assert_array_equal(bullets.active, real)
    # The newest bullet (written on the tick before the state) has its whole life left.
    newest = int(state.tick[0] - 1) % BULLET_SLOTS
    assert (bullets.moves_left.reshape(4, BULLET_SLOTS)[:, newest] == BULLET_SLOTS).all()
    assert (bullets.age[~bullets.active] == 0).all()


def test_fog_off_shows_every_ship_to_both_teams():
    config = dataclasses.replace(core.GameConfig(), fog=False)
    states, _ = played(config, ticks=5)
    frame = snapshot(config, states[-1])
    assert frame.ships.visible.all() and not frame.fogged


def test_v2_snapshot_lines_up():
    config = core.GameConfig()
    states, outs = played(config, ticks=10)
    frame = snapshot(config, states[-1], step_out=outs[-1], previous=states[-2])
    v2 = to_v2(frame)
    assert v2.ships.visible.shape == (2, len(frame.ships.x))
    assert len(v2.bullets.active) == len(frame.bullets.x)
    assert not v2.zones.present.any()
    assert v2.boundary_radius == pytest.approx(frame.boundary_radius)


def test_index_grid_is_the_games_medium():
    config = core.GameConfig()
    states, _ = played(config, ticks=0)
    frame = snapshot(config, states[0])
    grid = build(frame.fields, config.arena_radius)
    rows = np.random.default_rng(0).integers(0, grid.size, (2, 200))
    x = grid.origin + (rows[1] + 0.5) * grid.texel
    y = grid.origin + (rows[0] + 0.5) * grid.texel
    expected, _, _ = core.medium(
        states[0].fields,
        torch.tensor(x[None], dtype=torch.float32),
        torch.tensor(y[None], dtype=torch.float32),
    )
    np.testing.assert_allclose(grid.values[rows[0], rows[1]], expected[0].numpy(), atol=1e-6)


@pytest.mark.slow
def test_a_whole_match_records_its_deaths():
    frames, _ = record(MatchSettings(ships_per_team=(1, 1), seed=0, game={"field_count": 0}))
    deaths = sum(int(frame.events.died.sum()) for frame in frames)
    left = int(frames[-1].ships.alive.sum())
    assert deaths == 2 - left
    assert frames[-1].result >= 0 and all(frame.result == -1 for frame in frames[:-1])


def test_a_network_side_steps_a_match(tmp_path):
    """A `net:` side loads a checkpoint through lean.eval and plays a short match against the
    scripted agent: its ships move by its own actions and its carry is carried."""
    from lean import model
    from lean.learn import LearnConfig, WeightAverages, save_checkpoint
    from lean.view.match import Match

    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    path = tmp_path / "net.pt"
    save_checkpoint(path, policy, WeightAverages(policy, LearnConfig()), LearnConfig())
    settings = MatchSettings(
        ships_per_team=(2, 2),
        seed=0,
        agents=(f"net:{path}:ema", "scripted"),
        game={"field_count": 0},
    )
    match = Match(settings)
    assert match.sides[0] is not None and match.sides[1] is None
    frames = []
    for frame in match.snapshots():
        frames.append(frame)
        if len(frames) == 20:
            break
    assert frames[-1].tick == 19
    assert match.sides[0].carry.abs().sum() > 0 or match.sides[0].config.carry_blocks == 0
    assert np.isfinite(frames[-1].ships.x).all()
