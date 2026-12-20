"""The learner's observed rows and the seen label on a real fogged rollout."""

import torch

from lean import game
from lean.learn import collect
from lean.learn.rollout import observed_rows
from lean.learn.tests.setting import small
from lean.learn.training import hit_loss

torch.set_num_threads(2)


def test_the_learner_rows_are_the_visible_ships():
    """Catches hidden enemies or dead ships in the trained rows: in a real fogged rollout the
    observed rows are the seat's living ships and the enemies it sees; next_valid rows are
    observed, alive after the step and visible on the next tick; some visible enemies train
    and no hidden one does."""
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
    _, labelled = hit_loss(torch.zeros(observed.shape + (3,)), rollout.hit_label, observed)
    assert torch.equal(labelled, observed & (rollout.hit_label >= 0))


def test_the_seen_label_is_the_games_sight_after_the_step(monkeypatch):
    """Catches the seen label read off another tick or test: on a fogged rollout the record's
    seen column equals the game's sight test (lean.game.sighted_by_enemy) on the state after
    each step, with the ships the enemy held before the step (tracked_by_enemy) in the
    tracking circle, for every seat's environment; and the own living rows are in sight at a
    rate between none and all (the label is not constant)."""
    config, game_config, policy, opponent, state, carry, generator = small(envs=4)
    assert game_config.fog and game_config.fog_tracking
    steps, step = [], game.core.step

    def recorded_step(step_config, before, action, noise):
        after, step_out = step(step_config, before, action, noise)
        steps.append((before, after))
        return after, step_out

    monkeypatch.setattr(game.core, "step", recorded_step)  # the step lean.game.tick calls
    ticks, envs = 32, state.exists.shape[0]
    rollout = collect(config, game_config, policy, opponent, state, carry, ticks, generator)
    from lean.model.policy import seen_targets

    label = seen_targets(policy.config, rollout.next_state)
    assert len(steps) == ticks
    sight = torch.stack(
        [game.sighted_by_enemy(after, game.tracked_by_enemy(before)) for before, after in steps]
    )
    # The seats: every environment's learner team, then the self-play ones' other team.
    seat_environment = torch.cat([torch.arange(envs), torch.arange(label.shape[1] - envs)])
    assert torch.equal(label.bool(), sight[:, seat_environment])
    own = rollout.observation.own
    share = label[own].float().mean()
    assert 0.0 < float(share) < 1.0
    assert set(rollout.next_state[..., -1].unique().tolist()) <= {0.0, 1.0}
