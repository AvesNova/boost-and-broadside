"""The state critic in the learner (ModelConfig.state_critic): collection records each seat's
state record (as `critic_record`) with the values it gave, the stored record gives
those values back, and the update trains the critic with no value gradient in the trunk."""

import dataclasses

import pytest
import torch

from bnb import game, model
from bnb.learn import RolloutStore, collect, make_optimiser, update
from bnb.learn import rollout as rollout_module
from bnb.learn.returns import value_support
from bnb.learn.tests.setting import small
from bnb.learn.training import OBSERVED
from bnb.model import decode_value
from bnb.model.state_critic import STATE_COLUMNS, state_critic_record

TICKS = 8


def setting(envs: int = 4, device="cpu", **model_fields):
    """bnb.learn.tests.setting.small with the policy's state critic on (its last layer away
    from its near-zero start, so its values differ from tick to tick)."""
    config, game_config, _, opponent, state, carry, generator = small(envs, device=device)
    torch.manual_seed(0)
    policy = model.Policy(
        model.ModelConfig.for_arena(game_config.arena_radius, state_critic=True, **model_fields)
    )
    with torch.no_grad():
        policy.state_critic.output.weight.normal_(std=0.3)
        policy.state_critic.output.bias.normal_(std=0.3)
    policy.to(device)
    return config, game_config, policy, opponent, state, carry, generator


def test_the_stored_record_reproduces_the_rollouts_values():
    """Every tick's record is the seats' state_critic_record of that tick's state (the first
    checked against the start state); streamed into a store it is kept in float32, and the
    critic on the store's views gives the values stored at collection, to the store's
    float16 narrowing of the observation."""
    config, game_config, policy, opponent, state, carry, generator = setting()
    seat_environment, seat_team = rollout_module.seats(carry.learner_team, 2)
    first = state_critic_record(state, seat_environment, seat_team)
    store = RolloutStore(1, stream=False)
    collect(config, game_config, policy, opponent, state, carry, TICKS, generator, store=store)
    kept = store.data["critic_record"]
    assert kept.dtype == torch.float32
    assert kept.shape[-1] == len(STATE_COLUMNS)
    assert torch.equal(kept[0, : store.views], first)

    index, _ = store.batch_index(torch.arange(store.views), store.views)
    names = store.observation_names + OBSERVED + ("value", "critic_record")
    (batch,) = list(store.batches(names, index))
    observation, offset = store.observation(batch)
    support = value_support(config, policy.config.value_bins, "cpu")

    def values_with(record):
        with torch.no_grad():
            logits = policy.sequence(
                observation, batch["carry"], batch["reset"], offset, record
            ).value_logits
        return decode_value(logits, support.centres, support.knees)

    values = values_with(batch["critic_record"])
    own = observation.own
    assert own.any()
    # The record is stored in float32; the observation's globals (the zone the critic reads)
    # are float16 in the store, so the values agree to that narrowing.
    tolerance = 1e-2
    torch.testing.assert_close(values[own], batch["value"][own], rtol=tolerance, atol=tolerance)
    # The values read the record: another record gives others.
    other = values_with(batch["critic_record"].flip(1))
    assert (other[own] - values[own]).abs().max() > 1e-3


@pytest.mark.parametrize("chunks", [1, 3])
def test_the_chunked_policy_step_passes_the_record_with_its_rows(chunks):
    config, game_config, policy, _, state, carry, _ = setting(envs=6)
    seat_environment, seat_team = rollout_module.seats(carry.learner_team, 3)
    view = game.observe(game_config, state, 0)
    view = type(view)(
        **{field.name: getattr(view, field.name) for field in dataclasses.fields(view)}
    )
    record = state_critic_record(state, torch.arange(6), torch.zeros(6, dtype=torch.long))
    carry_rows = torch.randn(policy.initial_carry(6, state.exists.shape[1], "cpu").shape)
    offset = torch.zeros(6, 2)
    with torch.no_grad():
        whole = policy.step(view, carry_rows, offset, None, record)
        plain = policy.step(view, carry_rows, offset, acting_only=True)
        parts = rollout_module.chunked_step(policy, chunks, record)(view, carry_rows, offset)
    for joined, one in zip(parts, whole, strict=True):
        torch.testing.assert_close(joined, one, rtol=1e-5, atol=1e-5)
    assert (whole[1] - plain[1]).abs().max() > 1e-3


def test_the_update_trains_the_critic_and_no_value_gradient_reaches_the_trunk():
    """An update on a rollout collected with the option on runs every pass with the record
    (the loss, the gradient decomposition and the diagnostics),
    moves the critic's weights, and the value term's gradient in the trunk is zero."""
    config, game_config, policy, opponent, state, carry, generator = setting()
    config = dataclasses.replace(config)
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    assert rollout.critic_record.shape[-1] == len(STATE_COLUMNS)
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


def test_a_rollout_without_the_record_cannot_train_the_state_critic():
    """A rollout collected without the state critic's record raises."""
    config, game_config, policy, opponent, state, carry, generator = setting()
    off = model.Policy(dataclasses.replace(policy.config, state_critic=False))
    rollout = collect(config, game_config, off, opponent, state, carry, TICKS, generator)
    with pytest.raises(ValueError, match="no critic_record"):
        update(config, policy, make_optimiser(config, policy), rollout)


@pytest.mark.gpu
@pytest.mark.slow
def test_compiled_collect_and_update_run_with_the_state_critic(device):
    """The compiled path (bnb.learn.compiled) with the option on: the tick and the loss trace
    with the record, and the compiled collection stores it. Dynamic shapes: other tests
    compile the same functions at other sizes."""
    config, game_config, policy, opponent, state, carry, generator = setting(envs=8, device=device)
    config = dataclasses.replace(config, compile_shapes="dynamic")
    for _ in range(2):  # the second rollout reuses the graphs
        rollout = collect(
            config, game_config, policy, opponent, state, carry, 6, generator, compiled=True
        )
        assert rollout.critic_record.shape[-1] == len(STATE_COLUMNS)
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
    """bnb.train.fresh_optional_modules: a checkpoint without the state critic loads into a
    policy with it (the policy's fresh critic kept, every other weight the checkpoint's), one
    with it into a policy without it, and one of another width gets the fresh critic."""
    from bnb.train import fresh_optional_modules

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
