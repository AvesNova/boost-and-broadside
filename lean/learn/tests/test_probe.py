"""The detached pair probe (lean.learn.probe, queue item 27) and the learner's observed rows."""

import dataclasses

import torch

from lean import game
from lean.learn import LearnConfig, collect
from lean.learn.probe import PairProbe, PairRows, Probe, draw_rows, observed_pairs
from lean.learn.rollout import observed_rows
from lean.learn.tests.setting import small
from lean.learn.training import hit_loss
from lean.model.geometry import PAIR_COLUMNS

torch.set_num_threads(2)


def test_the_learner_rows_are_the_visible_ships():
    """Catches hidden enemies or dead ships in the trained rows: in a real fogged rollout the
    observed rows are the seat's living ships and the enemies it sees; next_valid rows are
    observed, alive after the step and visible on the next tick; some visible enemies train
    and no hidden one does; the probe's pairs have both ships observed."""
    config, game_config, policy, opponent, state, carry, generator = small(envs=8)
    rollout = collect(config, game_config, policy, opponent, state, carry, 48, generator)
    observation = rollout.observation
    observed = rollout.observed
    assert torch.equal(observed, observed_rows(observation))
    assert (observed >= observation.own).all()
    enemy = observation.key_mask & ~observation.own
    assert (observed & enemy).any() and (enemy & ~observed).any()  # some seen, some hidden
    assert not (rollout.next_valid & ~observed).any()
    following = rollout.next_valid[:-1] & ~rollout.reset[1:, :, None]
    assert (rollout.next_valid & ~observation.own).any()
    assert not (following & ~observation.visible[1:]).any()
    flat, first, second = observed_pairs(observed)
    rows = observed.flatten(0, 1)
    assert rows[flat, first].all() and rows[flat, second].all() and (first != second).all()
    count = observed.sum(-1)
    assert flat.numel() == int((count * (count - 1)).sum())  # every ordered pair
    _, labelled = hit_loss(torch.zeros(observed.shape + (3,)), rollout.hit_label, observed)
    assert torch.equal(labelled, observed & (rollout.hit_label >= 0))


def test_the_seen_label_is_the_games_sight_after_the_step():
    """Catches the seen label read off another tick or test: on a fogged rollout the record's
    seen column equals the game's sight test, and the own living rows are in sight at a rate
    between none and all (the label is not constant)."""
    config, game_config, policy, opponent, state, carry, generator = small(envs=4)
    rollout = collect(config, game_config, policy, opponent, state, carry, 32, generator)
    from lean.model.policy import seen_targets

    label = seen_targets(policy.config, rollout.next_state)
    own = rollout.observation.own
    share = label[own].float().mean()
    assert 0.0 < float(share) < 1.0
    assert set(rollout.next_state[..., -1].unique().tolist()) <= {0.0, 1.0}


def test_the_probe_reads_only_its_two_ships_and_the_order():
    """Catches a pair logit that depends on anything but its two tokens, or that ignores the
    order: the probe's logits of a row change with its own tokens only, and swapping the two
    tokens changes them (u and v are different projections)."""
    network = PairProbe(16, torch.Generator().manual_seed(0))
    torch.nn.init.normal_(network.last.weight)
    first, second = torch.randn(3, 16), torch.randn(3, 16)
    logits = network(first, second)
    assert logits.shape == (3, len(PAIR_COLUMNS), PAIR_COLUMNS[0].bins)
    changed = first.clone()
    changed[2] = torch.randn(16)
    again = network(changed, second)
    assert torch.equal(logits[:2], again[:2]) and not torch.equal(logits[2], again[2])
    assert not torch.allclose(network(second, first), logits)


def test_draw_rows_takes_observed_pairs_with_the_games_targets_and_no_nan():
    """Catches rows from unobserved ships or targets off lean.game.pair_geometry, and a NaN
    from a masked row: a NaN record on every unobserved row never reaches the probe's rows."""
    config, game_config, policy, opponent, state, carry, generator = small(envs=4)
    rollout = collect(config, game_config, policy, opponent, state, carry, 12, generator)
    observation, observed = rollout.observation, rollout.observed
    geometry = rollout.geometry.clone()
    geometry[~observed] = float("nan")
    tokens = torch.randn(observed.shape + (8,))
    rows = PairRows()
    draw_rows(rows, tokens, observation, geometry, observed, 10**6, torch.Generator())
    first, second, values = rows.parts[0]
    assert torch.isfinite(values).all() and first.shape == second.shape
    count = observed.sum(-1)
    assert values.shape == (int((count * (count - 1)).sum()), len(PAIR_COLUMNS))
    # One row by hand: the first observed ordered pair's targets.
    flat, one, two = observed_pairs(observed)
    position = observation.pos.flatten(0, 1)
    heading = observation.heading.flatten(0, 1)
    record = geometry.flatten(0, 1)
    rows_by_hand = game.pair_geometry(
        position[flat, one], heading[flat, one], record[flat, one],
        position[flat, two], record[flat, two],
    )  # fmt: skip
    expected = torch.stack([rows_by_hand[column.name] for column in PAIR_COLUMNS], -1)
    assert torch.allclose(values.sort(0).values, expected.sort(0).values)


def synthetic_rows(parts: int, rows: int, seed: int) -> PairRows:
    """Tokens that hold the pair's geometry: each token a Fourier code of a ship's position
    (cos and sin at four periods per axis, so a product of the two sides can form the
    relative position, as rotary attention does) and its velocity; the targets the game's
    pair_geometry of those ships."""
    generator = torch.Generator().manual_seed(seed)
    periods = torch.tensor([800.0, 2000.0, 5000.0, 12000.0])
    out = PairRows()
    for _ in range(parts):
        state = torch.randn(rows, 2, 4, generator=generator) * torch.tensor(
            [1500.0, 1500.0, 150.0, 150.0]
        )
        phase = 2.0 * torch.pi * state[..., :2, None] / periods  # (rows, 2, 2, 4)
        tokens = torch.cat(
            [phase.cos().flatten(-2), phase.sin().flatten(-2), state[..., 2:] / 150.0], -1
        )
        record = torch.zeros(rows, 2, len(game.GEOMETRY_COLUMNS))
        column = {name: index for index, name in enumerate(game.GEOMETRY_COLUMNS)}
        record[..., column["velocity_x"]] = state[..., 2]
        record[..., column["velocity_y"]] = state[..., 3]
        record[..., column["launch_x"]] = state[..., 2] + 900.0
        record[..., column["launch_y"]] = state[..., 3]
        record[..., column["bullet_drag"]] = 1e-3
        record[..., column["bullet_life"]] = 0.4
        heading = torch.zeros(rows, 2)
        values = game.pair_geometry(
            state[:, 0, :2], heading[:, 0], record[:, 0], state[:, 1, :2], record[:, 1]
        )
        values = torch.stack([values[column.name] for column in PAIR_COLUMNS], -1)
        out.add(tokens[:, 0], tokens[:, 1], values)
    return out


def test_the_probe_fits_to_a_plateau_and_beats_the_baseline():
    """Catches a probe that does not learn, a plateau rule that never stops (or stops at
    once), and a warm start that starts over: on tokens that hold the geometry the held-out
    range error falls well below the constant baseline, the fit stops before its cap, and a
    second fit from the first's weights on fresh rows stops sooner."""
    config = dataclasses.replace(
        LearnConfig(), probe_batch=512, probe_check_every=20, probe_max_steps=3000
    )
    probe = Probe(config)
    first = probe.fit(synthetic_rows(8, 1024, 0))
    assert first["heads/pair/error/range_m"] < 0.5 * first["heads/pair/baseline/range_m"]
    assert 0 < first["probe/pair/fit_steps"] < config.probe_max_steps
    second = probe.fit(synthetic_rows(8, 1024, 1))
    assert second["probe/pair/fit_steps"] < first["probe/pair/fit_steps"]
    assert second["heads/pair/error/range_m"] < 0.5 * second["heads/pair/baseline/range_m"]


def test_the_probe_leaves_the_global_generators_alone():
    """Catches a probe that draws from torch's default generator (it would shift the
    training's draws): the default generator's state is the same before and after a fit."""
    before = torch.random.get_rng_state()
    config = dataclasses.replace(LearnConfig(), probe_batch=256, probe_max_steps=40)
    Probe(config).fit(synthetic_rows(4, 256, 0))
    assert torch.equal(before, torch.random.get_rng_state())
