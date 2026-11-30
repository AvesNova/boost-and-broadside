"""The relative-geometry functions (lean.game.core "relative geometry"): each reads the game
the way the step and the observation do, so the evaluation and the learner's labels have one
source."""

import math

import torch

from lean.game import core

torch.set_num_threads(1)
CONFIG = core.GameConfig()
DEVICE = torch.device("cpu")


def played(envs=16, ticks=40, seed=0):
    """A state some ticks into random play (2v2), so ships move, turn and see each other."""
    generator = torch.Generator().manual_seed(seed)
    sizes = torch.tensor([[2, 2]]).expand(envs, 2)
    state = core.reset(CONFIG, envs, sizes, generator, DEVICE)
    for _ in range(ticks):
        action = torch.stack(
            [
                torch.randint(0, 7, (envs, 4), generator=generator),
                torch.randint(0, 3, (envs, 4), generator=generator),
                torch.randint(0, 2, (envs, 4), generator=generator),
            ],
            -1,
        )
        state, _ = core.tick(CONFIG, state, action, generator)
    return state


def test_train_angle_is_from_the_nose_to_the_line_of_sight():
    """Catches a train angle measured from the wrong axis or with the wrong sign: dead ahead
    0, a target to the left (counter-clockwise) +90 degrees, astern pi."""
    heading = 0.3
    nose_x, nose_y = torch.tensor(math.cos(heading)), torch.tensor(math.sin(heading))
    for offset, expected in ((0.0, 0.0), (0.5 * math.pi, 0.5 * math.pi), (math.pi, math.pi)):
        angle = heading + offset
        line_x = torch.tensor(500.0 * math.cos(angle))
        line_y = torch.tensor(500.0 * math.sin(angle))
        train = core.train_angle(nose_x, nose_y, line_x, line_y)
        error = math.remainder(float(train) - expected, 2.0 * math.pi)
        assert abs(error) < 1e-5


def test_the_observation_reads_the_velocity_and_the_zone_distance():
    """Catches an observation scalar that drifts from the game: the world velocity is
    symlog(world_velocity / SPEED_SCALE), and the zone-distance scalar is symlog of minus the
    boundary distance over ZONE_DISTANCE_SCALE (queue item 27: unclipped)."""
    state = played()
    observation = core.observe(CONFIG, state, 0)
    own = observation.own
    velocity_x, _ = core.world_velocity(state)
    seen = core.symlog(velocity_x / core.SPEED_SCALE)
    assert torch.allclose(seen[own], observation.ship[..., 0][own], atol=1e-5)
    boundary = observation.ship[..., 12]  # the observation's zone-distance scalar
    distance = core.boundary_distance(state.constants, state.tick, state.x, state.y)
    expected = core.symlog(-distance / core.ZONE_DISTANCE_SCALE)
    assert torch.allclose(boundary[own], expected[own], atol=1e-5)


def test_a_fields_edge_is_the_middle_of_its_band():
    """Catches a field distance measured to the wrong circle: 0 where a lone field's medium is
    half its level (the band's middle), negative inside, positive outside."""
    fields = torch.tensor([[[100.0], [-50.0], [400.0], [160.0], [0.7]]])
    angle = torch.tensor([[0.0, 1.0, 2.0]])
    for radius, sign in ((400.0, 0.0), (300.0, -1.0), (600.0, 1.0)):
        x = 100.0 + radius * torch.cos(angle)
        y = -50.0 + radius * torch.sin(angle)
        distance = core.field_edge_distance(
            fields[:, 0, :1], fields[:, 1, :1], fields[:, 2, :1], x[..., None], y[..., None]
        )[..., 0]
        assert torch.allclose(distance, torch.full_like(distance, radius - 400.0), atol=1e-3)
        if sign == 0.0:
            log_index, _, _ = core.medium(fields, x, y)
            assert torch.allclose(log_index, torch.full_like(log_index, 0.35), atol=1e-5)


def test_visible_rows_are_the_observations():
    """Catches the learner's next-tick visibility differing from what the next view shows."""
    state = played(ticks=60, seed=5)
    for team in (0, 1):
        assert torch.equal(
            core.visible_rows(CONFIG, state, team), core.observe(CONFIG, state, team).visible
        )
    assert not core.visible_rows(CONFIG, state, 0).all()  # fog hides some enemy
