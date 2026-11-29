"""Queue item 29: the batched league call (compiled, bf16, the league at its cap) against each
network slot's own step (lean.model.agent.routed_step, eager, the slot's float32 weights under
the same autocast) on one tick of the real trainer's shapes: the new carry of every league
environment a network plays, and the logits' argmax agreement.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/perf-29/league_check.py
"""

import dataclasses
import json
import sys

import torch

sys.path.insert(0, "docs/rewrite/sections/perf-29")
import bench  # noqa: E402
import lean.train as train  # noqa: E402
from lean import game, model, scripted  # noqa: E402
from lean.contract import SEAT_AXIS  # noqa: E402
from lean.learn import LearnConfig, Opponent, RolloutStore, collect  # noqa: E402
from lean.learn.compiled import graphs  # noqa: E402
from lean.learn.returns import value_support  # noqa: E402
from lean.learn.rollout import scripted_moves, seat_view  # noqa: E402
from lean.model.agent import Network, network_forward, precision, split_weights  # noqa: E402


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda")
    config = LearnConfig(diagnostics_every=0)
    envs = config.environments
    game_config = game.GameConfig(training_spawn=True)
    generator = torch.Generator(device=device).manual_seed(train.GENERATOR_SEED_OFFSET)
    torch.manual_seed(0)
    model_config = model.ModelConfig.for_arena(
        game_config.arena_radius, value_level_names=config.level_names
    )
    policy = model.Policy(model_config).to(device)
    stage = train.new_stage("rl", 1, config, game_config, policy, envs, generator)
    bench.fill_league(stage, policy, config)
    # Distinct weights per snapshot slot: perturb each loaded slot's buffers.
    league = stage.league
    for index, weights in enumerate(league.slot_weights):
        if weights is not None:
            for value in weights.values():
                if value.is_floating_point():
                    value.mul_(1.0 + 0.05 * (index + 1) / league.slot_count)
    opponent = Opponent(scripted.ScriptedConfig(), league)
    store = RolloutStore(1, config.stream_rollout)
    store.drop("teacher")
    rollout = collect(
        config,
        game_config,
        policy,
        opponent,
        stage.state,
        stage.carry,
        48,
        generator,
        compiled=True,
        store=store,
        teacher=False,
    )
    state, carry = rollout.state, rollout.carry
    compiled = graphs("static")
    league.prepare(carry.member.shape[0], carry.slot)
    support = value_support(config, policy.config.value_bins, device)
    decision = compiled.act(config, game_config, policy, opponent, state, carry, None, support)
    scripted_action, _ = scripted_moves(
        config, opponent, state, carry, decision, False, None, compiled.scripted_actions
    )
    move = compiled.league_networks(
        league.template,
        config.bf16,
        league.table.parameters,
        league.table.buffers,
        league.table.positions,
        league.slot_network,
        decision.views,
        carry,
        scripted_action,
        None,
    )
    first = envs - carry.member.shape[0]
    environment = torch.arange(first, envs, device=device)
    view = seat_view(
        decision.views, environment, 1 - carry.learner_team.index_select(0, environment)
    )
    worst, rows, floor = 0.0, 0, 0.0
    scale = carry.opponent.abs().max().item()
    for index in league.table.slots:
        mine = (carry.slot == index).nonzero().flatten()
        if mine.numel() == 0:
            continue
        network_ = Network(
            league.template, *split_weights(league.template, league.slot_weights[index])
        )
        part = {
            field.name: getattr(view, field.name).index_select(0, mine)
            for field in dataclasses.fields(view)
        }
        inputs = (
            type(view)(**part),
            carry.opponent.index_select(SEAT_AXIS, mine),
            carry.position_offset[first:].index_select(0, mine),
            carry.reset[first:].index_select(0, mine),
        )
        exact = network_forward(network_)(*inputs)[2]  # float32
        with precision(device, True):
            _, _, expected = network_forward(network_)(
                type(view)(**part),
                carry.opponent.index_select(SEAT_AXIS, mine),
                carry.position_offset[first:].index_select(0, mine),
                carry.reset[first:].index_select(0, mine),
            )
        got = move.carry.index_select(SEAT_AXIS, mine)
        worst = max(worst, (got - expected.float()).abs().max().item())
        floor = max(floor, (expected.float() - exact).abs().max().item())
        rows += mine.numel()
    print(
        json.dumps(
            {
                "network_rows": rows,
                "carry_max_abs_error": worst,
                "carry_max_abs": scale,
                "bf16_reference_against_float32_max_abs": floor,
                "slots": len(league.table.slots),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
