"""The privileged critic in the learner (ModelConfig.privileged_critic): off, collection builds
and stores nothing of it; on, the record is collected with the values it gave, stored, and
read back by every pass of the update that runs the critic."""

import copy
import dataclasses

import pytest
import torch

from bnb import game, model
from bnb.learn import RolloutStore, collect, make_optimiser, update
from bnb.learn import rollout as rollout_module
from bnb.learn.returns import value_support
from bnb.learn.tests.setting import small
from bnb.model.privileged import PRIVILEGED_COLUMNS, privileged_record
from bnb.model.value import decode_value

TICKS = 8


def setting(privileged: bool = True, envs: int = 4, device="cpu", **model_fields):
    """bnb.learn.tests.setting.small with the policy's privileged critic on (its encoder's
    last layer away from its zero start, so its term shows in the values) or off."""
    config, game_config, _, opponent, state, carry, generator = small(envs, device=device)
    torch.manual_seed(0)
    policy = model.Policy(
        model.ModelConfig.for_arena(
            game_config.arena_radius, privileged_critic=privileged, **model_fields
        )
    )
    if privileged:
        with torch.no_grad():
            policy.privileged_encoder.output.weight.normal_(std=0.3)
            policy.privileged_encoder.output.bias.normal_(std=0.3)
    policy.to(device)
    return config, game_config, policy, opponent, state, carry, generator


def test_collection_builds_and_stores_nothing_privileged_when_the_option_is_off(monkeypatch):
    """Off (the default): the record's builder is never called, the policy has no encoder to
    run, and neither the rollout nor the store holds a privileged record."""
    config, game_config, policy, opponent, state, carry, generator = setting(privileged=False)
    assert policy.privileged_encoder is None

    def never(*arguments):
        raise AssertionError("privileged_record was called with the option off")

    monkeypatch.setattr(rollout_module, "privileged_record", never)
    decision = rollout_module.act(config, game_config, policy, opponent, state, carry, generator)
    assert decision.privileged is None
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    assert rollout.privileged is None
    store = RolloutStore(1, stream=False)
    collect(config, game_config, policy, opponent, state, carry, TICKS, generator, store=store)
    assert "privileged" not in store.data and "privileged" not in store.nbytes()
    assert "privileged" not in RolloutStore.of(rollout).data


def test_collection_records_the_privileged_inputs_and_their_values_when_on():
    """On: every tick's record is the seats' privileged_record of that tick's state (the first
    tick's checked against the start state), and the stored values are the critic's with the
    record, not without it."""
    config, game_config, policy, opponent, state, carry, generator = setting()
    seat_environment, seat_team = rollout_module.seats(carry.learner_team, 2)
    first = privileged_record(state, seat_environment, seat_team)
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    seats, slots = rollout.done.shape[1], state.exists.shape[1]
    assert rollout.privileged.shape == (TICKS, seats, slots, len(PRIVILEGED_COLUMNS))
    assert torch.equal(rollout.privileged[0], first)

    own = rollout.observation.own
    support = value_support(config, policy.config.value_bins, "cpu")

    def values(privileged):
        logits = policy.sequence(
            rollout.observation,
            rollout.initial_carry,
            rollout.reset,
            rollout.position_offset,
            privileged,
            acting_only=True,
        ).value_logits
        return decode_value(logits.float(), support.centres, support.knees)

    with torch.no_grad():
        with_record, without = values(rollout.privileged), values(None)
    torch.testing.assert_close(with_record[own], rollout.value[own], rtol=1e-4, atol=1e-4)
    assert (without[own] - rollout.value[own]).abs().max() > 1e-3


def test_the_store_keeps_the_privileged_record_in_float32():
    """Streamed into a store, the record is what the unstreamed rollout holds, unnarrowed (it
    holds positions), and a store made from a rollout holds it too."""
    config, game_config, policy, opponent, state, carry, generator = setting()
    store = RolloutStore(1, stream=False)
    collect(
        config,
        game_config,
        policy,
        opponent,
        state,
        copy.deepcopy(carry),
        TICKS,
        torch.Generator().manual_seed(3),
        store=store,
    )
    rollout = collect(
        config,
        game_config,
        policy,
        opponent,
        state,
        copy.deepcopy(carry),
        TICKS,
        torch.Generator().manual_seed(3),
    )
    kept = store.data["privileged"]
    assert kept.dtype == torch.float32
    assert torch.equal(kept[:, : store.views], rollout.privileged)
    assert (kept[:, store.views] == 0).all()  # the spare view
    assert store.nbytes()["privileged"] == kept.nbytes
    assert torch.equal(RolloutStore.of(rollout).data["privileged"][:, : store.views], kept[:, :-1])


@pytest.mark.parametrize("chunks", [1, 3])
def test_the_chunked_policy_step_passes_the_record_with_its_rows(chunks):
    config, game_config, policy, _, state, carry, _ = setting(envs=6)
    seat_environment, seat_team = rollout_module.seats(carry.learner_team, 3)
    view = game.observe(game_config, state, 0)
    view = type(view)(
        **{field.name: getattr(view, field.name) for field in dataclasses.fields(view)}
    )
    record = privileged_record(state, torch.arange(6), torch.zeros(6, dtype=torch.long))
    carry_rows = torch.randn(policy.initial_carry(6, state.exists.shape[1], "cpu").shape)
    offset = torch.zeros(6, 2)
    with torch.no_grad():
        whole = policy.step(view, carry_rows, offset, None, record)
        plain = policy.step(view, carry_rows, offset, acting_only=True)
        parts = rollout_module.chunked_step(policy, chunks, record)(view, carry_rows, offset)
    for joined, one in zip(parts, whole, strict=True):
        torch.testing.assert_close(joined, one, rtol=1e-5, atol=1e-5)
    assert (whole[1] - plain[1]).abs().max() > 1e-3


@pytest.mark.parametrize("targets_every_epoch", [False, True])
def test_the_update_trains_the_privileged_encoder(targets_every_epoch):
    """An update on a rollout collected with the option on runs every pass with the record
    (the loss, the critic's fresh targets, the gradient decomposition and the diagnostics) and
    moves the encoder's weights."""
    config, game_config, policy, opponent, state, carry, generator = setting()
    config = dataclasses.replace(config, targets_every_epoch=targets_every_epoch)
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    before = {name: value.clone() for name, value in policy.privileged_encoder.state_dict().items()}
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
    # (A term with no rows in so short a rollout has no gradient direction: its cosines are
    # not numbers, with the option off too.)
    assert all(value == value for name, value in metrics.items() if "gradient/" not in name)
    assert metrics["skipped_steps"] == 0
    assert metrics["gradient/norm/model/value"] > 0
    assert "optimiser/update_ratio/privileged_encoder" in metrics
    after = policy.privileged_encoder.state_dict()
    assert all((after[name] != before[name]).any() for name in before)


@pytest.mark.parametrize("stop", [False, True])
def test_stop_gradient_shows_in_the_gradient_decomposition(stop):
    """The update's gradient decomposition on a rollout with the record: the value term's
    gradient in the trunk is zero under privileged_stop_gradient and not otherwise."""
    config, game_config, policy, opponent, state, carry, generator = setting(
        privileged_stop_gradient=stop
    )
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    metrics = update(
        config,
        policy,
        make_optimiser(config, policy),
        rollout,
        generator=torch.Generator().manual_seed(0),
        gradients=True,
    )
    assert metrics["gradient/norm/model/value"] > 0
    assert (metrics["gradient/norm/trunk/value"] == 0) == stop


def test_the_value_loss_reads_the_record():
    """minibatch_loss with the store's record against the same call without it: the value term
    differs, the policy's terms do not."""
    from bnb.learn.training import LOSS_NAMES, critic_inputs, loss_inputs, minibatch_loss

    config, game_config, policy, opponent, state, carry, generator = setting()
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    store = RolloutStore.of(rollout)
    store.targets(len(config.level_names))
    index, _ = store.batch_index(torch.arange(store.views), store.views)
    names = store.observation_names + LOSS_NAMES + ("privileged",)
    (batch,) = list(store.batches(names, index))
    assert critic_inputs(batch)["privileged"].shape == rollout.privileged.shape
    arguments = (
        *loss_inputs(store, batch, None),
        torch.tensor([1.0, config.entropy_coefficient, 0.5]),
        store.counts()[: store.views].sum(0),
    )
    with torch.no_grad():
        _, given = minibatch_loss(config, policy, *arguments, **critic_inputs(batch))
        # Another record in place of none (a value without the record raises).
        other = {"privileged": critic_inputs(batch)["privileged"] + 1.0}
        _, plain = minibatch_loss(config, policy, *arguments, **other)
        with pytest.raises(ValueError):
            minibatch_loss(config, policy, *arguments)
    assert abs(float(given["value"] - plain["value"])) > 1e-6
    for name in ("surrogate", "entropy", "bc", "next_state", "hit", "incoming", "damage", "seen"):
        assert torch.equal(given[name], plain[name]), name


def test_an_update_without_the_record_raises_for_a_privileged_policy():
    """A rollout collected with the option off cannot train a policy with it on."""
    config, game_config, policy, opponent, state, carry, generator = setting(privileged=False)
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    privileged = model.Policy(dataclasses.replace(policy.config, privileged_critic=True))
    with pytest.raises(ValueError, match="privileged record"):
        update(config, privileged, make_optimiser(config, privileged), rollout)


def test_a_fresh_privileged_critic_collects_what_the_fogged_one_does():
    """With the encoder at its zero start and the same weights elsewhere, a collection with
    the option on plays the same games and stores the same values as one with it off."""
    config, game_config, off, opponent, state, carry, _ = setting(privileged=False)
    on = model.Policy(dataclasses.replace(off.config, privileged_critic=True))
    on.load_state_dict(off.state_dict(), strict=False)
    rollouts = [
        collect(
            config,
            game_config,
            policy,
            opponent,
            state,
            copy.deepcopy(carry),
            TICKS,
            torch.Generator().manual_seed(7),
        )
        for policy in (off, on)
    ]
    assert torch.equal(rollouts[0].action, rollouts[1].action)
    torch.testing.assert_close(rollouts[0].value, rollouts[1].value, rtol=1e-5, atol=1e-5)
    assert rollouts[0].privileged is None and rollouts[1].privileged is not None


@pytest.mark.gpu
@pytest.mark.slow
def test_compiled_collect_and_update_run_with_the_privileged_critic(device):
    """The compiled path (bnb.learn.compiled) with the option on: the tick and the loss trace
    with the record, and the compiled collection stores it. Dynamic shapes: other tests
    compile the same functions at other sizes."""
    config, game_config, policy, opponent, state, carry, generator = setting(envs=8, device=device)
    config = dataclasses.replace(config, compile_shapes="dynamic", targets_every_epoch=True)
    for _ in range(2):  # the second rollout reuses the graphs
        rollout = collect(
            config, game_config, policy, opponent, state, carry, 6, generator, compiled=True
        )
        assert rollout.privileged.shape[:2] == rollout.action.shape[:2]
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
