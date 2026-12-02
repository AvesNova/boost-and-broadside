"""The state critic in the learner (ModelConfig.state_critic): collection records each seat's
state record (as the `privileged` record) with the values it gave, the stored record gives
those values back, and the update trains the critic with no value gradient in the trunk."""

import dataclasses

import pytest
import torch

from lean import model
from lean.learn import RolloutStore, collect, make_optimiser, update
from lean.learn import rollout as rollout_module
from lean.learn.returns import value_support
from lean.learn.tests.setting import small
from lean.learn.training import TARGET_NAMES, minibatch_values, privileged_input
from lean.model.state_critic import STATE_COLUMNS, state_critic_record

TICKS = 8


def setting(envs: int = 4, **model_fields):
    """lean.learn.tests.setting.small with the policy's state critic on (its last layer away
    from its near-zero start, so its values differ from tick to tick)."""
    config, game_config, _, opponent, state, carry, generator = small(envs)
    torch.manual_seed(0)
    policy = model.Policy(
        model.ModelConfig.for_arena(game_config.arena_radius, state_critic=True, **model_fields)
    )
    with torch.no_grad():
        policy.state_critic.output.weight.normal_(std=0.3)
        policy.state_critic.output.bias.normal_(std=0.3)
    return config, game_config, policy, opponent, state, carry, generator


@pytest.mark.parametrize("trunk_features", [False, True])
def test_the_stored_record_reproduces_the_rollouts_values(trunk_features):
    """Every tick's record is the seats' state_critic_record of that tick's state (the first
    checked against the start state); streamed into a store it is kept in float32, and the
    critic on the store's views gives the values stored at collection (with the trunk's
    features, to the store's float16 narrowing of the ship rows)."""
    config, game_config, policy, opponent, state, carry, generator = setting(
        state_critic_trunk_features=trunk_features
    )
    seat_environment, seat_team = rollout_module.seats(carry.learner_team, 2)
    first = state_critic_record(state, seat_environment, seat_team)
    store = RolloutStore(1, stream=False)
    collect(config, game_config, policy, opponent, state, carry, TICKS, generator, store=store)
    kept = store.data["privileged"]
    assert kept.dtype == torch.float32
    assert kept.shape[-1] == len(STATE_COLUMNS)
    assert torch.equal(kept[0, : store.views], first)

    index, _ = store.batch_index(torch.arange(store.views), store.views)
    names = store.observation_names + TARGET_NAMES + ("value", "privileged")
    (batch,) = list(store.batches(names, index))
    observation, offset = store.observation(batch)
    support = value_support(config, policy.config.value_bins, "cpu")
    with torch.no_grad():
        values, _ = minibatch_values(
            config,
            policy,
            observation,
            batch["carry"],
            batch["reset"],
            offset,
            support,
            **privileged_input(batch),
        )
    own = observation.own
    assert own.any()
    # The record and the globals are stored in float32, so the state alone gives the values
    # back to rounding; the trunk's features are recomputed from the store's float16 ship
    # rows, so with them the values agree to that narrowing.
    tolerance = 1e-2 if trunk_features else 1e-4
    torch.testing.assert_close(values[own], batch["value"][own], rtol=tolerance, atol=tolerance)
    # The values read the record: another record gives others.
    with torch.no_grad():
        other, _ = minibatch_values(
            config,
            policy,
            observation,
            batch["carry"],
            batch["reset"],
            offset,
            support,
            privileged=batch["privileged"].flip(1),
        )
    assert (other[own] - values[own]).abs().max() > 1e-3


@pytest.mark.parametrize("trunk_features", [False, True])
def test_the_update_trains_the_critic_and_no_value_gradient_reaches_the_trunk(trunk_features):
    """An update on a rollout collected with the option on runs every pass with the record
    (the loss, the critic's fresh targets, the gradient decomposition and the diagnostics),
    moves the critic's weights, and the value term's gradient in the trunk is zero."""
    config, game_config, policy, opponent, state, carry, generator = setting(
        state_critic_trunk_features=trunk_features
    )
    config = dataclasses.replace(config, targets_every_epoch=True)
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    assert rollout.privileged.shape[-1] == len(STATE_COLUMNS)
    before = {name: value.clone() for name, value in policy.state_critic.state_dict().items()}
    metrics = update(
        config,
        policy,
        make_optimiser(config, policy),
        rollout,
        teacher_weight=0.5,
        generator=torch.Generator().manual_seed(0),
        gradients=True,
        diagnose_heads=True,
    )
    assert all(value == value for name, value in metrics.items() if "gradient/" not in name)
    assert metrics["skipped_steps"] == 0
    assert metrics["gradient/norm/model/value"] > 0
    assert metrics["gradient/norm/trunk/value"] == 0
    assert metrics["gradient/share/trunk/value"] == 0
    assert "optimiser/update_ratio/state_critic" in metrics
    after = policy.state_critic.state_dict()
    assert all((after[name] != before[name]).any() for name in before)


def test_a_rollout_of_another_critic_cannot_train_the_state_critic():
    """The store's record must be the state critic's: none, or the privileged critic's
    narrower one, raises."""
    config, game_config, policy, opponent, state, carry, generator = setting()
    off = model.Policy(dataclasses.replace(policy.config, state_critic=False))
    rollout = collect(config, game_config, off, opponent, state, carry, TICKS, generator)
    with pytest.raises(ValueError, match="privileged record"):
        update(config, policy, make_optimiser(config, policy), rollout)
    privileged = model.Policy(
        dataclasses.replace(policy.config, state_critic=False, privileged_critic=True)
    )
    rollout = collect(config, game_config, privileged, opponent, state, carry, TICKS, generator)
    with pytest.raises(ValueError, match="columns"):
        update(config, policy, make_optimiser(config, policy), rollout)


@pytest.mark.slow
def test_compiled_collect_and_update_run_with_the_state_critic():
    """The compiled path (lean.learn.compiled) with the option on: the tick and the loss trace
    with the record, and the compiled collection stores it. Dynamic shapes: other tests
    compile the same functions at other sizes."""
    config, game_config, policy, opponent, state, carry, generator = setting(
        envs=8, state_critic_trunk_features=True
    )
    config = dataclasses.replace(config, compile_shapes="dynamic", targets_every_epoch=True)
    for _ in range(2):  # the second rollout reuses the graphs
        rollout = collect(
            config, game_config, policy, opponent, state, carry, 6, generator, compiled=True
        )
        assert rollout.privileged.shape[-1] == len(STATE_COLUMNS)
        state, carry = rollout.state, rollout.carry
        metrics = update(
            config,
            policy,
            make_optimiser(config, policy),
            rollout,
            generator=generator,
            compiled=True,
        )
        assert all(value == value for value in metrics.values())


def test_a_start_checkpoint_without_the_critic_gets_a_fresh_one():
    """lean.train.fresh_optional_modules: a checkpoint without the state critic loads into a
    policy with it (the policy's fresh critic kept, every other weight the checkpoint's), one
    with it into a policy without it, and one of another width gets the fresh critic."""
    from lean.train import fresh_optional_modules

    torch.manual_seed(0)
    off = model.Policy(model.ModelConfig())
    on = model.Policy(model.ModelConfig(state_critic=True, state_critic_width=32))
    fresh = {name: value.clone() for name, value in on.state_dict().items()}
    on.load_state_dict(fresh_optional_modules(off.state_dict(), off.config, on))
    for name, value in on.state_dict().items():
        source = fresh if name.startswith("state_critic.") else off.state_dict()
        assert torch.equal(value, source[name]), name
    off.load_state_dict(fresh_optional_modules(on.state_dict(), on.config, off))
    wider = model.Policy(model.ModelConfig(state_critic=True, state_critic_width=48))
    wider.load_state_dict(fresh_optional_modules(on.state_dict(), on.config, wider))


def test_the_store_keeps_the_globals_in_float32_only_with_the_state_critic():
    """The state critic reads the zone from the globals, so a rollout with its record stores
    them in float32; without it (the option off) they stay float16."""
    config, game_config, policy, opponent, state, carry, generator = setting()
    off = model.Policy(dataclasses.replace(policy.config, state_critic=False))
    for network, dtype in ((policy, torch.float32), (off, torch.float16)):
        store = RolloutStore(1, stream=False)
        collect(config, game_config, network, opponent, state, carry, 4, generator, store=store)
        assert store.data["globals"].dtype == dtype
