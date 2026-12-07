"""Packed games (lean.learn.packing): the layout, the deal (a group's games on one map, kept
across re-deals), gathering seats into packed rows and splitting them again, the per-game
returns, the store's micro-batches and a packed smoke run of lean.train."""

import dataclasses
import json
import sys
from fractions import Fraction

import pytest
import torch

from lean import game, model, scripted, train
from lean.learn import LearnConfig, Opponent, collect, start
from lean.learn.config import check_size_mix
from lean.learn.packing import (
    PackedCarry,
    PackedGames,
    packed_layout,
    packed_teacher,
    seat_slots,
    ships_per_environment,
    slot_rows,
)
from lean.learn.returns import fallen_team_values, generalised_advantages
from lean.learn.rollout import own_slots, redeal
from lean.learn.store import RolloutStore
from lean.learn.tests.setting import SMALL

MIX = ((1, 1.0), (2, 1.0), (4, 2.0))


def mix_config(layout: str = "fixed_row", **changes) -> LearnConfig:
    return dataclasses.replace(
        LearnConfig(),
        **{
            **SMALL,
            "team_size_minimum": 1,
            "team_size_maximum": 4,
            "size_mix": MIX,
            "packing": layout,
            **changes,
        },
    )


def test_layout_of_a_one_one_two_mix():
    layout = packed_layout(mix_config(), 8)
    assert [(part.team_size, part.groups, part.games) for part in layout.parts] == [
        (1, 2, 4),
        (2, 2, 2),
        (4, 4, 1),
    ]
    assert [part.self_play_groups for part in layout.parts] == [1, 1, 2]
    assert layout.rows == sum(part.groups + part.self_play_groups for part in layout.parts)
    assert layout.slots == 8 and layout.games == 4
    assert layout.row_starts() == [0, 3, 6]
    slot_game = layout.slot_game()
    assert slot_game.shape == (layout.rows, 8)
    assert slot_game[0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert slot_game[3].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert slot_game[6].tolist() == [0] * 8
    views = torch.arange(2 * layout.rows + 1)
    parts = layout.view_parts(views, layout.rows)
    assert parts[: layout.rows].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2]
    assert torch.equal(parts[layout.rows : 2 * layout.rows], parts[: layout.rows])


def test_agent_steps_per_environment():
    # Packed: every slot of every row occupied, 8 ships a row; 4 + 2 + 2 x 1 games per 4 rows.
    assert ships_per_environment(mix_config()) == Fraction(8 * 4, 4 + 2 + 2)
    # Unpacked: each environment one row, its size drawn by the weights.
    assert ships_per_environment(mix_config("off")) == Fraction(2 + 4 + 2 * 8, 4)
    assert ships_per_environment(LearnConfig()) == 2 * LearnConfig().team_size_maximum


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(size_mix=()), "needs a size_mix"),
        (dict(packing="tight"), "not one of"),
        (dict(size_mix=((3, 1.0), (4, 1.0))), "divide"),
        (dict(size_mix=((1, 1.0), (2, 1.0))), "reach"),
        (dict(size_mix=((4, 1.0), (4, 1.0))), "twice"),
        (dict(size_mix=((1, 0.0), (4, 1.0))), "above 0"),
        (dict(lopsided_splits=((4, 2),)), "lopsided"),
    ],
)
def test_size_mix_checks(changes, message):
    with pytest.raises(ValueError, match=message):
        check_size_mix(mix_config(**changes))


def test_groups_must_be_whole():
    with pytest.raises(ValueError, match="whole groups"):
        packed_layout(mix_config(), 6)


def test_unpacked_size_mix_draws_its_sizes():
    from lean.learn.rollout import draw_team_sizes

    sizes = draw_team_sizes(mix_config("off"), 4000, torch.Generator().manual_seed(0))
    assert torch.equal(sizes[:, 0], sizes[:, 1])
    shares = [(sizes[:, 0] == size).float().mean().item() for size in (1, 2, 4)]
    assert shares == pytest.approx([0.25, 0.25, 0.5], abs=0.03)
    assert set(sizes[:, 0].tolist()) == {1, 2, 4}


def packed_run(layout: str = "fixed_row", groups: int = 4):
    config = mix_config(layout)
    game_config = game.GameConfig(training_spawn=True)
    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    opponent = Opponent(scripted.ScriptedConfig())
    generator = torch.Generator().manual_seed(1)
    games, carry = start(config, game_config, policy, opponent, groups, generator)
    return config, game_config, policy, opponent, generator, games, carry


def test_a_group_shares_its_map_learner_team_and_offset():
    *_, games, carry = packed_run()
    assert isinstance(games, PackedGames) and isinstance(carry, PackedCarry)
    for part, state, part_carry in zip(carry.layout.parts, games.states, carry.parts, strict=True):
        assert state.exists.shape == (part.envs, part.slots)
        for values in (state.fields, part_carry.learner_team, part_carry.position_offset):
            grouped = values.view(part.groups, part.games, *values.shape[1:])
            assert torch.equal(grouped, grouped[:, :1].expand_as(grouped))
        # Different groups draw different maps.
        if part.groups > 1 and state.fields.numel():
            assert not torch.equal(state.fields[0], state.fields[part.games])


def test_a_regrouped_game_keeps_its_groups_map():
    from lean.learn.packing import inherited_episodes, part_config, part_opponent

    config, game_config, policy, opponent, generator, games, carry = packed_run()
    index = 0  # the 1v1 part, four games a group
    part, state, part_carry = carry.layout.parts[index], games.states[index], carry.parts[index]
    episodes = inherited_episodes(
        part_config(config, part),
        game_config,
        part_opponent(opponent, index),
        state,
        part_carry,
        generator,
    )
    part_carry = dataclasses.replace(part_carry, next_episodes=episodes)
    done = torch.zeros(part.envs, dtype=torch.bool)
    done[[1, 2]] = True
    new_state, new_carry = redeal(
        part_opponent(opponent, index), state, part_carry, done, generator
    )
    assert torch.equal(new_state.fields, state.fields)
    assert torch.equal(new_carry.learner_team, part_carry.learner_team)
    assert torch.equal(new_carry.position_offset, part_carry.position_offset)
    assert new_carry.deal_row[done].tolist() == [part.envs + 1, part.envs + 2]
    assert not torch.equal(new_state.ships[1], state.ships[1])


def test_slot_rows_round_trip():
    layout = packed_layout(mix_config(), 4)
    for part in layout.parts:
        values = torch.randn(part.seats, part.slots, 3)
        rows = slot_rows(values, part)
        assert rows.shape == (part.rows, 8, 3)
        assert torch.equal(seat_slots(rows, part), values)
        # A row's games side by side: game k of row r is seat r x games + k.
        assert torch.equal(rows[0, : part.slots], values[0])


def test_packed_teacher_is_the_rows_own_slot_order():
    layout = packed_layout(mix_config(), 8)
    part = layout.parts[0]  # 1v1, four games a row
    generator = torch.Generator().manual_seed(3)
    per_game = part.team_size
    # A seat owns at most its team's ships (the first half of its game's slots here).
    own = torch.rand(part.seats, part.slots, generator=generator) < 0.6
    own[:, per_game:] = False
    record = torch.randn(part.seats, per_game, 5, generator=generator)
    # The per-seat record holds each seat's own ships first (own_slots); zero past them.
    counts = own.sum(-1).clamp(max=per_game)
    record = record * (torch.arange(per_game)[None, :] < counts[:, None])[..., None]
    got = packed_teacher(record, own, part, layout.slots // 2)
    row_own = slot_rows(own, part)
    slots = own_slots(row_own, layout.slots // 2)
    for row in range(part.rows):
        expected = []
        for game_index in range(part.games):
            seat = row * part.games + game_index
            expected.extend(record[seat, : counts[seat]])
        assert len(expected) == row_own[row].sum()
        if expected:
            assert torch.equal(got[row, : len(expected)], torch.stack(expected))
        assert (got[row, len(expected) :] == 0).all()
        # own_slots of the row picks the same ships in the same order.
        assert row_own[row].gather(0, slots[row])[: len(expected)].all()


def test_per_slot_done_and_per_game_team_values():
    generator = torch.Generator().manual_seed(4)
    ticks, games, slots, levels = 7, 2, 2, 3
    reward = torch.randn(ticks, games, slots, levels, generator=generator)
    value = torch.randn(ticks, games, slots, levels, generator=generator)
    bootstrap = torch.randn(games, slots, levels, generator=generator)
    done = torch.rand(ticks, games, generator=generator) < 0.3
    own = torch.rand(ticks, games, slots, generator=generator) < 0.6
    fallen = ~own
    expected_values = fallen_team_values(value * own[..., None], own, fallen)
    expected = generalised_advantages(reward, expected_values, bootstrap, done, 0.99, 0.9)

    def pack(values):  # two games in one row
        return values.reshape(ticks, 1, games * slots, *values.shape[3:])

    slot_game = torch.arange(games).repeat_interleave(slots)[None]
    packed_values = fallen_team_values(
        pack(value * own[..., None]), pack(own), pack(fallen), slot_game
    )
    assert torch.allclose(packed_values, pack(expected_values))
    packed_done = done[..., None].expand(ticks, games, slots).reshape(ticks, 1, games * slots)
    got = generalised_advantages(
        pack(reward),
        packed_values,
        bootstrap.reshape(1, games * slots, levels),
        packed_done,
        0.99,
        0.9,
    )
    for one, two in zip(expected, got, strict=True):
        assert torch.allclose(pack(one), two, atol=1e-5)


@pytest.mark.parametrize("layout", ["fixed_row", "row_per_size"])
def test_packed_collect_keeps_its_shapes_and_micro_batches(layout):
    config, game_config, policy, opponent, generator, games, carry = packed_run(layout)
    store = RolloutStore(2, stream=False)
    shapes = []
    for segment in range(2):
        rollout = collect(
            config,
            game_config,
            policy,
            opponent,
            games,
            carry,
            5,
            generator,
            store=store,
            segment=segment,
        )
        games, carry = rollout.state, rollout.carry
        shapes.append(
            {name: tuple(value.shape) for name, value in store.resident.items()}
            | {"carry": tuple(carry.policy.shape)}
        )
    assert shapes[0] == shapes[1]
    packing = carry.layout
    assert store.packing is packing and store.seats == packing.rows
    assert store.resident["done"].shape == (5, 2 * packing.rows + 1, packing.slots)
    assert store.resident["reset"].shape == (5, 2 * packing.rows + 1, packing.games)
    # A game's slots end together.
    done = store.resident["done"][:, : packing.rows]
    slot_game = packing.slot_game()
    for row in range(packing.rows):
        for game_index in slot_game[row].unique():
            columns = done[:, row, slot_game[row] == game_index]
            assert (columns == columns[:, :1]).all()
    index, _ = store.batch_index(torch.arange(store.views), 4, 2)
    for batch in store.batches(store.observation_names + ("reset",), index):
        parts = packing.view_parts(batch["views"].cpu(), store.seats)
        real = batch["views"].cpu() < store.views
        assert batch["packing"].slot_game.shape == (4, packing.slots)
        if layout == "row_per_size":
            part = int(parts[0])
            assert (parts[real] == part).all()
            games_count = packing.parts[part].games
            assert batch["globals"].shape[2] == games_count
            assert batch["reset"].shape[2] == games_count
            assert batch["carry"].shape[2] == games_count + packing.slots
        else:
            assert batch["globals"].shape[2] == packing.games
    for row in store.chain_index(4):
        seats = row[row < store.views] % store.seats
        if layout == "row_per_size":
            assert packing.view_parts(seats, store.seats).unique().numel() == 1


@pytest.mark.parametrize("layout", ["fixed_row", "row_per_size"])
def test_packed_smoke_run(monkeypatch, tmp_path, layout, capsys):
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "learn": {
                    "team_size_minimum": 1,
                    "team_size_maximum": 4,
                    "size_mix": [[1, 1], [2, 1], [4, 2]],
                    "packing": layout,
                }
            }
        )
    )
    arguments = ["--smoke", "--device", "cpu", "--wandb", "off", "--stage", "all"]
    monkeypatch.setattr(sys, "argv", ["lean.train", *arguments, "--settings", str(settings)])
    train.main()
    lines = capsys.readouterr().out.splitlines()
    # 4 groups: 4 + 2 + 2 games of 2, 4 and 8 ships, 32 ships a tick.
    updates = [line for line in lines if " update " in line and " agent_steps " in line]
    assert any(line.startswith("rl update 1 ") for line in updates)
    steps = int(updates[0].split(" steps ")[1].split()[0])
    agent = int(updates[0].split(" agent_steps ")[1].split()[0])
    assert agent == steps * 4


def test_packing_rejects_auto_size(monkeypatch, tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {"learn": {"team_size_maximum": 4, "size_mix": [[4, 1]], "packing": "fixed_row"}}
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["lean.train", "--smoke", "--device", "cpu", "--wandb", "off", "--auto-size"]
        + ["--settings", str(settings)],
    )
    with pytest.raises(SystemExit):
        train.main()


@pytest.mark.slow
@pytest.mark.parametrize("layout", ["fixed_row", "row_per_size"])
def test_compiled_packed_collect_and_update(layout):
    """The packed graphs trace and keep one static shape each: a second rollout and update
    reuse them (a static graph refuses to compile again)."""
    from lean.learn import League, make_optimiser, update
    from lean.learn.compiled import graphs

    graphs.cache_clear()
    config = mix_config(layout, league_capacity_factor=4.0)
    game_config = game.GameConfig(training_spawn=True)
    torch.manual_seed(0)
    policy = model.Policy(model.ModelConfig())
    league = League(config)
    opponent = Opponent(scripted.ScriptedConfig(), league)
    generator = torch.Generator().manual_seed(1)
    games, carry = start(config, game_config, policy, opponent, 8, generator)
    for _ in range(2):
        rollout = collect(
            config, game_config, policy, opponent, games, carry, 4, generator, compiled=True
        )
        games, carry = rollout.state, rollout.carry
        metrics = update(
            config,
            policy,
            make_optimiser(config, policy),
            rollout,
            generator=generator,
            compiled=True,
        )
        assert all(value == value for value in metrics.values())
    graphs.cache_clear()
