"""The observation's motion is in the world frame (author 2026-11-23, as v2 observes it)."""

import math

import torch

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
