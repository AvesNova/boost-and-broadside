"""The opponent-win-rate critic in the learner (ModelConfig.opponent_win_rate_critic): off,
collection builds and stores nothing of it; on, each seat's rate (0.5 in self-play, the league's
rate against the game's member otherwise, as the segment started) is collected with the values
it gave, stored per view, and read back by every pass of the update that runs the critic."""

import copy
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from bnb import model
from bnb.learn import RolloutStore, collect, make_optimiser, update
from bnb.learn import rollout as rollout_module
from bnb.learn.pool import SCRIPTED
from bnb.learn.returns import value_support
from bnb.learn.tests.setting import small
from bnb.model.opponent import SELF_PLAY_WIN_RATE
from bnb.model.value import decode_value

TICKS = 8
ENVS = 4
SELF_PLAY = 2  # small's self_play_share 0.5 of ENVS


def setting(on: bool = True, rate: float = 0.8, device="cpu"):
    """bnb.learn.tests.setting.small with a league (the BC stage's: the scripted agent only,
    its tallies set to the win rate `rate`) and the policy's opponent-win-rate critic on (its
    encoder away from its zero start, so its term shows in the values) or off."""
    torch.manual_seed(0)
    model_config = model.ModelConfig(opponent_win_rate_critic=on)
    config, game_config, policy, opponent, state, carry, generator = small(
        ENVS, league=True, model_config=model_config, device=device
    )
    if on:
        with torch.no_grad():
            policy.opponent_win_rate_encoder.output.weight.normal_(std=0.5)
            policy.opponent_win_rate_encoder.output.bias.normal_(std=0.5)
    set_rate(opponent.league, rate)
    return config, game_config, policy, opponent, state, carry, generator


def set_rate(league, rate: float) -> None:
    """The league's tallies against the scripted agent at win rate `rate` over 100 games."""
    league.games[SCRIPTED] = 100.0
    league.wins[SCRIPTED] = 100.0 * rate
    league.draws[SCRIPTED] = 0.0


def expected_rates(rate: float) -> torch.Tensor:
    """(S,) the seats' rates of `setting`: self-play seats 0.5, the league seats `rate`."""
    league_seats = ENVS - SELF_PLAY
    return torch.tensor(
        [SELF_PLAY_WIN_RATE] * SELF_PLAY + [rate] * league_seats + [SELF_PLAY_WIN_RATE] * SELF_PLAY
    )


def test_seat_rates_are_even_in_self_play_and_the_members_otherwise():
    """Seats in `seats`' order: the self-play environments' learner seats, the league seats
    (their member's rate; a RETIRED member's the self-play rate), the self-play environments'
    other seats."""
    carry = SimpleNamespace(
        win_rate_table=torch.tensor([0.8, 0.3, 0.6]), member=torch.tensor([1, -1, 2])
    )
    rates = rollout_module.seat_win_rates(carry, 2)
    even = SELF_PLAY_WIN_RATE
    torch.testing.assert_close(rates, torch.tensor([even, even, 0.3, even, 0.6, even, even]))


def test_without_a_league_every_seat_reads_even():
    opponent = rollout_module.Opponent(None, None)
    table = rollout_module.win_rate_table(opponent, "cpu")
    carry = SimpleNamespace(win_rate_table=table, member=torch.zeros(2, dtype=torch.long))
    assert (rollout_module.seat_win_rates(carry, 2) == SELF_PLAY_WIN_RATE).all()


def test_collection_builds_and_stores_nothing_when_the_option_is_off():
    config, game_config, policy, opponent, state, carry, generator = setting(on=False)
    assert policy.opponent_win_rate_encoder is None
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    assert rollout.opponent_win_rate is None and rollout.carry.win_rate_table is None
    store = RolloutStore(1, stream=False)
    collect(config, game_config, policy, opponent, state, carry, TICKS, generator, store=store)
    assert "opponent_win_rate" not in store.data


def test_collection_records_each_seats_rate_and_the_values_it_gave():
    """Every tick records the seats' rates (the BC stage's tracked rate against the scripted
    agent on the league seats, 0.5 on the self-play ones), and the stored values are the
    critic's with those rates, not with others."""
    config, game_config, policy, opponent, state, carry, generator = setting(rate=0.8)
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    assert rollout.opponent_win_rate.shape == (TICKS, 2 * SELF_PLAY + ENVS - SELF_PLAY)
    torch.testing.assert_close(
        rollout.opponent_win_rate, expected_rates(0.8).expand(TICKS, -1).contiguous()
    )

    own = rollout.observation.own
    support = value_support(config, policy.config.value_bins, "cpu")

    def values(rate):
        logits = policy.sequence(
            rollout.observation,
            rollout.initial_carry,
            rollout.reset,
            rollout.position_offset,
            opponent_win_rate=rate,
        ).value_logits
        return decode_value(logits.float(), support.centres, support.knees)

    with torch.no_grad():
        recorded, other = values(rollout.opponent_win_rate), values(1.0 - rollout.opponent_win_rate)
    torch.testing.assert_close(recorded[own], rollout.value[own], rtol=1e-4, atol=1e-4)
    league_seats = slice(SELF_PLAY, ENVS)
    assert (other[:, league_seats] - rollout.value[:, league_seats]).abs().max() > 1e-3


def test_the_rates_are_read_once_per_segment():
    """The league's rates are copied at a segment's start: tallies that move during the
    segment do not change its rates; the next segment reads the new ones."""
    config, game_config, policy, opponent, state, carry, generator = setting(rate=0.8)
    original_record = opponent.league.record

    def record(*arguments):
        original_record(*arguments)
        set_rate(opponent.league, 0.1)

    opponent.league.record = record
    first = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    torch.testing.assert_close(
        first.opponent_win_rate, expected_rates(0.8).expand(TICKS, -1).contiguous()
    )
    second = collect(
        config, game_config, policy, opponent, first.state, first.carry, TICKS, generator
    )
    torch.testing.assert_close(
        second.opponent_win_rate, expected_rates(0.1).expand(TICKS, -1).contiguous()
    )


def test_the_store_keeps_the_rates_per_view_in_float32():
    config, game_config, policy, opponent, state, carry, generator = setting(rate=0.37)
    store = RolloutStore(1, stream=False)
    keywords = dict(
        config=config,
        game_config=game_config,
        policy=policy,
        state=state,
        ticks=TICKS,
    )
    collect(
        **keywords,
        opponent=copy.deepcopy(opponent),
        carry=copy.deepcopy(carry),
        generator=torch.Generator().manual_seed(3),
        store=store,
    )
    rollout = collect(
        **keywords,
        opponent=copy.deepcopy(opponent),
        carry=copy.deepcopy(carry),
        generator=torch.Generator().manual_seed(3),
    )
    kept = store.data["opponent_win_rate"]
    assert kept.dtype == torch.float32 and kept.shape == (TICKS, store.views + 1)
    assert torch.equal(kept[:, : store.views], rollout.opponent_win_rate)
    assert (kept[:, store.views] == 0).all()  # the spare view


def test_the_value_loss_reads_the_stored_rate():
    """minibatch_loss with the store's rates against the same call with other rates: the value
    term differs, the policy's and the auxiliary heads' terms do not."""
    from bnb.learn.training import LOSS_NAMES, critic_inputs, loss_inputs, minibatch_loss

    config, game_config, policy, opponent, state, carry, generator = setting()
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    store = RolloutStore.of(rollout)
    store.targets(len(config.level_names))
    index, _ = store.batch_index(torch.arange(store.views), store.views)
    names = store.observation_names + LOSS_NAMES + ("opponent_win_rate",)
    (batch,) = list(store.batches(names, index))
    given_inputs = critic_inputs(batch)
    assert torch.equal(given_inputs["opponent_win_rate"], rollout.opponent_win_rate)
    arguments = (
        *loss_inputs(store, batch, None),
        torch.tensor([1.0, config.entropy_coefficient, 0.5]),
        store.counts()[: store.views].sum(0),
    )
    with torch.no_grad():
        _, given = minibatch_loss(config, policy, *arguments, **given_inputs)
        other = {"opponent_win_rate": 1.0 - given_inputs["opponent_win_rate"]}
        _, moved = minibatch_loss(config, policy, *arguments, **other)
        with pytest.raises(ValueError):
            minibatch_loss(config, policy, *arguments)
    assert abs(float(given["value"] - moved["value"])) > 1e-6
    for name in ("surrogate", "entropy", "bc", "next_state", "hit", "incoming", "damage", "seen"):
        assert torch.equal(given[name], moved[name]), name


def test_an_update_trains_the_encoder_and_needs_the_record():
    config, game_config, policy, opponent, state, carry, generator = setting()
    rollout = collect(config, game_config, policy, opponent, state, carry, TICKS, generator)
    before = policy.opponent_win_rate_encoder.output.weight.detach().clone()
    metrics = update(
        config,
        policy,
        make_optimiser(config, policy),
        rollout,
        generator=torch.Generator().manual_seed(0),
    )
    assert all(value == value for value in metrics.values())
    assert not torch.equal(before, policy.opponent_win_rate_encoder.output.weight)

    off_setting = setting(on=False)
    off_rollout = collect(*off_setting[:4], off_setting[4], off_setting[5], TICKS, off_setting[6])
    on = model.Policy(dataclasses.replace(off_setting[2].config, opponent_win_rate_critic=True))
    with pytest.raises(ValueError, match="opponent_win_rate"):
        update(config, on, make_optimiser(config, on), off_rollout)


def test_a_fresh_option_collects_what_the_plain_critic_does():
    """With the encoder at its zero start and the same weights elsewhere, a collection with
    the option on plays the same games and stores the same values as one with it off."""
    config, game_config, off, opponent, state, carry, _ = setting(on=False)
    on = model.Policy(dataclasses.replace(off.config, opponent_win_rate_critic=True))
    on.load_state_dict(off.state_dict(), strict=False)
    rollouts = [
        collect(
            config,
            game_config,
            policy,
            copy.deepcopy(opponent),
            state,
            copy.deepcopy(carry),
            TICKS,
            torch.Generator().manual_seed(7),
        )
        for policy in (off, on)
    ]
    assert torch.equal(rollouts[0].action, rollouts[1].action)
    torch.testing.assert_close(rollouts[0].value, rollouts[1].value, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.slow
def test_compiled_collect_and_update_run_with_the_option(device):
    """The compiled path (bnb.learn.compiled) with the option on: the tick and the loss trace
    with the rates, and the compiled collection stores them. Dynamic shapes: other tests
    compile the same functions at other sizes."""
    config, game_config, policy, opponent, state, carry, generator = setting(device=device)
    config = dataclasses.replace(config, compile_shapes="dynamic", targets_every_epoch=True)
    for _ in range(2):  # the second rollout reuses the graphs
        rate = float(opponent.league.win_rates()[SCRIPTED])
        rollout = collect(
            config, game_config, policy, opponent, state, carry, 6, generator, compiled=True
        )
        torch.testing.assert_close(
            rollout.opponent_win_rate, expected_rates(rate).to(device).expand(6, -1).contiguous()
        )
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
