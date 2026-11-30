"""The observation's motion is in the world frame (author 2026-11-23, as v2 observes it)."""

import math

import pytest
import torch

from lean.contract import GLOBAL_COLUMNS
from lean.game import card, core

torch.set_num_threads(1)


def test_observed_speed_is_world_speed_inside_a_field():
    """Inside a field the observed speed and velocity are the proper speed over the refractive
    index, so a field that slows a ship shows as a slower ship."""
    config = core.GameConfig()
    generator = torch.Generator().manual_seed(0)
    state = core.reset(config, 1, torch.tensor([[1, 1]]), generator, torch.device("cpu"))
    # One strong field over the arena's centre: x, y, radius, band, target ln n (2 half-octaves).
    field = torch.tensor([[[0.0], [0.0], [2000.0], [200.0], [2.0 * card.LN_SQRT2]]])
    state = state.replace(fields=field, x=torch.zeros_like(state.x), y=torch.zeros_like(state.y))
    log_index, gradient_x, gradient_y = core.medium(state.fields, state.x, state.y)
    state = state.replace(
        log_index=log_index, gradient_x=gradient_x, gradient_y=gradient_y
    )  # moved: refresh
    assert float(log_index[0, 0]) > 0.1  # the ship really is inside the field
    observation = core.observe(config, state, 0)
    world_speed = state.speed * torch.exp(-log_index)
    unscaled = (
        torch.sign(observation.ship) * torch.expm1(observation.ship.abs()) * core.SPEED_SCALE
    )  # symlog's inverse
    observed_speed = unscaled[..., 2]
    assert torch.allclose(observed_speed[0, 0], world_speed[0, 0], rtol=1e-5)
    observed_velocity = unscaled[..., :2]
    assert math.isclose(
        float(observed_velocity[0, 0].norm()), float(world_speed[0, 0]), rel_tol=1e-4
    )


def test_the_medium_inputs_are_the_physics_medium_at_the_ship():
    """Catches the new medium scalars (queue item 27) off the physics' own medium or frame:
    columns 18-20 are ln n and the world-frame gradient over MEDIUM_GRADIENT_SCALE at the
    ship (lean.game.medium, the value the flight uses), nonzero in a field's band; a field
    row's level is the same ln n units (the field's target). Fog off: every row as it is."""
    config = core.GameConfig(fog=False)
    generator = torch.Generator().manual_seed(0)
    state = core.reset(config, 1, torch.tensor([[1, 1]]), generator, torch.device("cpu"))
    field = torch.tensor([[[0.0], [0.0], [1000.0], [200.0], [2.0 * card.LN_SQRT2]]])
    x = torch.tensor([[950.0, 0.0]])
    y = torch.tensor([[300.0, 0.0]])
    state = state.replace(fields=field, x=x, y=y)
    log_index, gradient_x, gradient_y = core.medium(state.fields, state.x, state.y)
    state = state.replace(log_index=log_index, gradient_x=gradient_x, gradient_y=gradient_y)
    ship = core.observe(config, state, 0).ship
    assert float(gradient_x[0, 0].abs()) > 1e-4  # in the band: a real gradient
    assert torch.allclose(ship[..., 18], log_index)
    assert torch.allclose(ship[..., 19], gradient_x / core.MEDIUM_GRADIENT_SCALE)
    assert torch.allclose(ship[..., 20], gradient_y / core.MEDIUM_GRADIENT_SCALE)
    assert math.isclose(float(ship[0, 1, 18]), 2.0 * card.LN_SQRT2, rel_tol=1e-6)  # the centre
    assert torch.allclose(core.observe(config, state, 0).field[..., 1], field[:, 4])


LOCAL = slice(21, 25)


def placed(config, sizes, x):
    """One environment of `sizes` (team 0, team 1) with the ships at (x, 0), noses along +x."""
    state = core.reset(config, 1, torch.tensor([sizes]), torch.Generator().manual_seed(0), "cpu")
    x = torch.tensor([x], dtype=torch.float32)
    state = state.replace(
        x=x,
        y=torch.zeros_like(x),
        heading_cos=torch.ones_like(x),
        heading_sin=torch.zeros_like(x),
    )
    if config.fog:
        state = core.perceive(state, torch.zeros_like(state.exists))
    return state


def test_the_game_token_reads_alive_fractions_and_their_log_ratio():
    """Rule: the game token holds the own and enemy alive counts as fractions of their teams'
    sizes and ln(own / enemy), so a 3v4 start reads as outnumbered and every team size from
    1v1 to 64v64 stays in range (fractions in [0, 1])."""
    config = core.GameConfig(field_count=0, fog=False)
    names = GLOBAL_COLUMNS
    for sizes in ((3, 4), (1, 1), (4, 4), (64, 64), (64, 32)):
        alive = [slot % 3 != 2 for slot in range(sum(sizes))]  # every third ship dead
        state = placed(config, sizes, [100.0 * slot for slot in range(sum(sizes))])
        state = state.replace(alive=torch.tensor([alive]))
        row = core.observe(config, state, 0).globals[0]
        own_alive, enemy_alive = sum(alive[: sizes[0]]), sum(alive[sizes[0] :])
        own, enemy = own_alive / sizes[0], enemy_alive / sizes[1]
        assert float(row[names.index("own_alive")]) == pytest.approx(own, abs=1e-6)
        assert float(row[names.index("enemy_alive")]) == pytest.approx(enemy, abs=1e-6)
        ratio = math.log(own_alive) - math.log(enemy_alive)
        assert float(row[names.index("alive_log_ratio")]) == pytest.approx(ratio, abs=1e-6)
        assert 0.0 <= own <= 1.0 and 0.0 <= enemy <= 1.0


def test_the_logs_count_encoding_reads_log_counts():
    """The "logs" arm: ln of the alive counts on the game token, ln(1 + n) local counts."""
    config = core.GameConfig(field_count=0, fog=False, count_encoding="logs")
    names = GLOBAL_COLUMNS
    state = placed(config, (3, 4), [100.0 * slot for slot in range(7)])
    row = core.observe(config, state, 0).globals[0]
    assert float(row[names.index("own_alive")]) == pytest.approx(math.log(3), abs=1e-6)
    assert float(row[names.index("enemy_alive")]) == pytest.approx(math.log(4), abs=1e-6)
    state = placed(config, (2, 2), [0.0, 500.0, 600.0, 1500.0])
    counts = core.observe(config, state, 0).ship[0, 0, LOCAL]
    log = math.log
    assert torch.allclose(counts, torch.tensor([log(2), log(2), log(2), log(3)]), atol=1e-6)


def test_each_ship_reads_its_local_counts():
    """Rule: each ship row holds its allies and its enemies within 697 m, then within
    2,000 m, itself left out, as fractions of the alive counts of the teams they count."""
    config = core.GameConfig(field_count=0, fog=False)
    state = placed(config, (2, 2), [0.0, 500.0, 600.0, 1500.0])
    counts = core.observe(config, state, 0).ship[0, :, LOCAL]
    expected = (
        torch.tensor(
            [
                [1, 1, 1, 2],  # ship 0: ally 1 near; enemy 2 near, 3 wide
                [1, 1, 1, 2],  # ship 1: ally 0 near; enemy 2 near, 3 wide
                [0, 2, 1, 2],  # ship 2: ally 3 wide only; enemies 0, 1 near
                [0, 0, 1, 2],  # ship 3: ally 2 wide; enemies 0, 1 wide
            ],
            dtype=torch.float32,
        )
        / 2.0
    )  # each team has 2 alive
    assert torch.allclose(counts, expected, atol=1e-6)


def test_local_counts_stay_in_range_at_every_team_size():
    """The local counts are fractions in [0, 1] at 1v1 and at 64v64 with every ship
    bunched within the inner radius."""
    config = core.GameConfig(field_count=0, fog=False)
    for size in (1, 4, 64):
        state = placed(config, (size, size), [1.0 * slot for slot in range(2 * size)])
        counts = core.observe(config, state, 0).ship[0, :, LOCAL]
        assert float(counts.min()) >= 0.0 and float(counts.max()) <= 1.0
        assert float(counts[0, 1]) == pytest.approx(1.0)  # every enemy within 697 m


def test_local_counts_leave_out_hidden_enemies():
    """Catches hidden information in the local counts: under fog an enemy out of the team's
    sight is not counted around any row."""
    config = core.GameConfig(field_count=0)
    vision = float(core.ship_card(config)["vision_ahead"])
    far = 3.0 * vision
    state = placed(config, (1, 2), [0.0, 400.0, far])  # enemy 1 ahead in sight, enemy 2 far
    observation = core.observe(config, state, 0)
    assert observation.visible[0].tolist() == [True, True, False]
    counts = observation.ship[0, :, LOCAL]
    assert float(counts[0, 3]) == pytest.approx(0.5)  # enemy 1 only of 2 held alive, within 2 km
    assert float(counts[1, 2]) == 0.0  # enemy 1's allies: enemy 2 is hidden (and far)
