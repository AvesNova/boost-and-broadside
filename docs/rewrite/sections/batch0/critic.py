"""The critic against what happened: a network plays whole games (against the yardstick, or
itself on both teams) and every SAMPLE_EVERY ticks each of its seats' living ships records
the value head's prediction per level and the outcome head's win probability; at the game's
end the realised discounted return of every level is formed for each recorded ship-tick.

    PYTHONPATH=. uv run --no-sync python docs/rewrite/sections/batch0/critic.py \
        CHECKPOINT OPPONENT SIZE ENVS GAMES_PER_ENV OUT_PREFIX [--weights ema] [--every 8]

OPPONENT: `yardstick` (the default scripted agent; the network's team drawn per environment)
or `self` (the network on both teams, both seats recorded). The game is lean.eval's
(GameConfig(): the standard spawn, drawn fields, fog, the zone), SIZE v SIZE. Each
environment plays GAMES_PER_ENV games back to back (re-dealt at once); every recorded game
is played whole, and environments that have played theirs keep playing unrecorded games
until the last environment ends its last one.

Realised return of a ship at its game's tick t on each level: sum over s >= t of
discount^(s - t) r_s, r_s the ship's reward of tick s (lean.learn.rewards.reward_step with
the checkpoint's LearnConfig: weights, damage unit, the levels that train), to the game's
end (no bootstrap). This is the Monte Carlo return the value targets estimate: a fallen
ship's later rewards on its own levels count (its kill shares), and the outcome is paid to
the living and the dead alike, so its outcome return is discount^(end - t) x the team's
outcome. Kept as C(t) = sum over s < t of discount^s r_s per ship (float64), so the return
is (C(end) - C(t)) / discount^t.

Win probability: the outcome level's categorical mass on bins with a positive centre plus
half the mass of the zero bin (the outcome return is +-10 x discount^k, k the ticks left, a
draw 0).

Writes OUT_PREFIX.pt: per recorded ship-tick `game`, `seat` (the view's team), `slot`,
`tick` (in its game), `value` (L), `win_probability`, `start` (C(t), L, float64), `hidden`
(some living enemy is not visible to the seat), plus per game and slot `final` (C(end))
with `length` and `result` (lean.contract: winning team, 2 a draw). Partial files are
written every FLUSH_SECONDS.
"""

import argparse
import dataclasses
import json
import time
from datetime import datetime, timedelta

import torch

from lean import game, scripted
from lean.contract import compile_dynamic, split_joint, whole_state
from lean.learn import LearnConfig
from lean.learn.returns import value_support
from lean.learn.rewards import blank_ledger, clear_ledger, reward_step, tick_events
from lean.learn.weights import load_checkpoint, policy_weights
from lean.model import Policy, draw_position_offset
from lean.model.agent import network, network_step, reset_carry, seat_view
from lean.model.value import decode_value
from lean.scripted import ScriptedConfig
from lean.scripted.parameters import rows_of, vector

FLUSH_SECONDS = 300.0
# With --attention: the AttentionMass that the patched scaled_dot_product_attention feeds.
ATTENTION = None


class AttentionMass:
    """Attention mass per spatial layer and head on the game token (key 0) and on the field
    keys (past the ship slots), averaged over the network's own living ships as queries; read
    from torch.nn.functional.scaled_dot_product_attention (the spatial sublayers' only call),
    eager. Also the mass the same queries would give with the mask's finite entries at 0
    (without an attention_dilution_reference correction), and the ship keys' count."""

    def __init__(self, layers: int, heads: int):
        import torch.nn.functional as functional

        self.layers = layers
        self.original = functional.scaled_dot_product_attention
        self.own = None
        self.calls = 0
        zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64)  # noqa: E731
        self.mass = zeros(2, 2, layers, heads)  # [as run, without correction][game, fields]
        self.queries = zeros(layers)
        self.ship_keys = zeros(layers)
        self.correction = zeros(layers)
        functional.scaled_dot_product_attention = self

    def __call__(self, query, key, value, attn_mask=None, *rest, **keywords):
        out = self.original(query, key, value, attn_mask, *rest, **keywords)
        if self.own is None or attn_mask is None:
            return out
        layer = self.calls % self.layers
        self.calls += 1
        rows, heads, count, width = query.shape
        slots = count - 1
        mask = attn_mask.float()
        scores = (query.float() @ key.float().transpose(-1, -2)) / width**0.5
        plain = torch.where(torch.isfinite(mask), 0.0, -torch.inf)
        weight = own_queries = self.own.to(torch.float64)[:, None, :]  # (rows, 1, N)
        for index, applied in enumerate((mask, plain)):
            attention = torch.softmax(scores + applied, -1)[:, :, 1:, :].double()
            game_mass = attention[..., 0]
            field_mass = attention[..., 1 + slots :].sum(-1)
            self.mass[index, 0, layer] += (game_mass * weight).sum((0, 2)).cpu()
            self.mass[index, 1, layer] += (field_mass * weight).sum((0, 2)).cpu()
        ship_keys = torch.isfinite(mask[:, 0, 0, 1 : 1 + slots]).sum(-1).double()
        self.queries[layer] += own_queries.sum().cpu()
        self.ship_keys[layer] += (own_queries.sum((1, 2)) * ship_keys).sum().cpu()
        self.correction[layer] += (own_queries.sum((1, 2)) * mask[:, 0, 0, 0].double()).sum().cpu()
        return out

    def summary(self) -> dict:
        queries = self.queries.clamp(min=1)
        return {
            "queries": self.queries.tolist(),
            "mean_ship_keys": (self.ship_keys / queries).tolist(),
            "mean_correction": (self.correction / queries).tolist(),
            "game_mass": (self.mass[0, 0] / queries[:, None]).tolist(),
            "field_mass": (self.mass[0, 1] / queries[:, None]).tolist(),
            "game_mass_without_correction": (self.mass[1, 0] / queries[:, None]).tolist(),
            "field_mass_without_correction": (self.mass[1, 1] / queries[:, None]).tolist(),
        }
SEGMENT = 32  # ticks per deal draw


def load(path, weights, device):
    checkpoint = load_checkpoint(path, device)
    policy = Policy(checkpoint["model_config"]).to(device)
    policy.load_state_dict(policy_weights(checkpoint, weights))
    policy.eval()
    return policy, LearnConfig(**checkpoint["learn_config"])


def tick_function(
    game_config,
    learn,
    state,
    ledger,
    carry,
    offset,
    team_a,
    age,
    cumulative,
    net,
    table,
    support,
    deal_state,
    deal_offset,
    self_play: bool,
    discount_log: float,
):
    """One tick: the network's seats (E rows against the yardstick, 2E in self-play, team 0's
    then team 1's), the scripted moves, the game, the rewards, the cumulative discounted
    rewards, then the re-deal of the ended environments."""
    envs, slots = state.exists.shape
    device = state.exists.device
    environments = torch.arange(envs, device=device)
    views = (game.observe(game_config, state, 0), game.observe(game_config, state, 1))
    if self_play:
        seat_environment = torch.cat([environments, environments])
        seat_team = torch.cat([torch.zeros_like(team_a), torch.ones_like(team_a)])
    else:
        seat_environment, seat_team = environments, team_a
    view = seat_view(views, seat_environment, seat_team)
    fresh = (age == 0).index_select(0, seat_environment)
    if ATTENTION is not None:
        ATTENTION.own = view.own
    step = network_step(net, view, reset_carry(carry, fresh), offset, None)
    moves = split_joint(step.joint)
    if self_play:
        action = torch.where((state.team == 0)[..., None], moves[:envs], moves[envs:])
    else:
        agent = torch.zeros_like(state.team)
        uniforms = scripted.draw_uniforms(envs, slots, None, device)
        scripted_move, _ = scripted.decide(
            ScriptedConfig(), state, None, rows_of(table, agent), uniforms
        )
        action = torch.where((state.team == team_a[:, None])[..., None], moves, scripted_move)
    logits = step.value_logits.float()
    value = decode_value(logits, support.centres, support.knees)
    outcome = torch.softmax(logits[..., -1, :], -1)
    centre = support.centres[-1]
    win_probability = (outcome * ((centre > 1e-6).float() + 0.5 * (centre.abs() <= 1e-6).float())).sum(-1)
    seat_state_team = state.team.index_select(0, seat_environment)
    enemy_alive = (seat_state_team != seat_team[:, None]) & state.alive.index_select(
        0, seat_environment
    )
    hidden = (enemy_alive & ~view.visible).any(-1)

    before = state
    state, out = game.tick(game_config, state, action, None)
    reward, ledger = reward_step(learn, ledger, tick_events(out, before), before.team)
    start = cumulative
    weight = torch.exp(age.double() * discount_log)
    cumulative = cumulative + reward.double() * weight[:, None, None]
    final = cumulative
    done = out.done
    ledger = clear_ledger(ledger, done)
    state = game.take_deal(state, done, deal_state)
    seat_done = done.index_select(0, seat_environment)
    offset = torch.where(seat_done[:, None], deal_offset, offset)
    cumulative = torch.where(done[:, None, None], 0.0, cumulative)
    new_age = torch.where(done, 0, age + 1)
    return (
        state, ledger, step.carry, offset, new_age, cumulative,
        value, win_probability, view.own, hidden, start, final, done, out.result,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("opponent", choices=("yardstick", "self"))
    parser.add_argument("size", type=int)
    parser.add_argument("envs", type=int)
    parser.add_argument("games_per_env", type=int)
    parser.add_argument("out")
    parser.add_argument("--weights", default="ema")
    parser.add_argument("--every", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--seconds", type=float, default=None,
        help="after this, no recorded game starts (those started play to their end)",
    )
    parser.add_argument(
        "--max-ticks", type=int, default=None,
        help="stop after this many ticks (the attention runs; games in play are not recorded whole)",
    )
    parser.add_argument(
        "--attention", default=None, help="eager, and the attention mass written to this JSON"
    )
    arguments = parser.parse_args()
    device = torch.device(arguments.device)
    torch.manual_seed(arguments.seed)
    envs, size, every = arguments.envs, arguments.size, arguments.every
    self_play = arguments.opponent == "self"
    policy, learn = load(arguments.checkpoint, arguments.weights, device)
    net = network(policy, learn.bf16)
    support = value_support(learn, policy.config.value_bins, device)
    game_config = game.GameConfig()
    slots = 2 * size
    sizes = torch.full((envs, 2), size, dtype=torch.long, device=device)
    opening = game.deal(game_config, envs, slots, sizes, None, device)
    shared = ("bullets", "bullet_state", "tick", "pending")
    state = whole_state(
        dataclasses.replace(
            opening, **{name: getattr(opening, name).clone() for name in shared}
        )
    )
    table = torch.tensor([vector(ScriptedConfig())], dtype=torch.float32, device=device)
    seats = 2 * envs if self_play else envs
    team_a = torch.randint(0, 2, (envs,), device=device)
    offset = draw_position_offset(policy.config, seats, None, device)
    carry = policy.initial_carry(seats, slots, device)
    ledger = blank_ledger(envs, slots, device)
    age = torch.zeros(envs, dtype=torch.long, device=device)
    generation = torch.zeros(envs, dtype=torch.long, device=device)
    cap = torch.full((envs,), arguments.games_per_env, dtype=torch.long, device=device)
    cut = False
    cumulative = torch.zeros(envs, slots, len(learn.level_names), dtype=torch.float64, device=device)
    discount_log = float(torch.tensor(learn.discount, dtype=torch.float64).log())
    global ATTENTION
    if arguments.attention is not None:
        config = policy.config
        ATTENTION = AttentionMass(config.blocks * config.spatial_per_block, config.heads)
    eager = arguments.eager or arguments.attention is not None
    function = tick_function if eager else compile_dynamic(tick_function)

    samples = {name: [] for name in ("game", "seat", "slot", "tick", "value", "win_probability", "start", "hidden")}
    finals = {name: [] for name in ("game", "final", "length", "result")}

    def save(partial: bool) -> None:
        record = {
            name: torch.cat(parts) if parts else torch.zeros(0)
            for name, parts in {**samples, **{"final_" + k: v for k, v in finals.items()}}.items()
        }
        record.update(
            levels=learn.level_names, discount=learn.discount, size=size, envs=envs,
            opponent=arguments.opponent, checkpoint=arguments.checkpoint,
            weights=arguments.weights, every=every, tick_length=game_config.tick_length,
            partial=partial,
        )  # fmt: skip
        torch.save(record, arguments.out + ".pt")
        if ATTENTION is not None:
            summary = {"checkpoint": arguments.checkpoint, "size": size, "partial": partial,
                       "games": len(finals["game"]) and int(torch.cat(finals["game"]).numel()),
                       **ATTENTION.summary()}  # fmt: skip
            with open(arguments.attention, "w") as file:
                json.dump(summary, file, indent=1)

    began = last_flush = time.time()
    tick = 0
    deal_state = deal_offset = None
    with torch.no_grad():
        while True:
            if tick % SEGMENT == 0:
                deal_state = whole_state(game.deal(game_config, envs, slots, sizes, None, device))
                deal_offset = draw_position_offset(policy.config, seats, None, device)
            game_id = generation * envs + torch.arange(envs, device=device)
            recording = generation < cap
            (
                state, ledger, carry, offset, age_next, cumulative,
                value, win_probability, own, hidden, start, final, done, result,
            ) = function(
                game_config, learn, state, ledger, carry, offset, team_a, age, cumulative, net,
                table, support, deal_state, deal_offset, self_play, discount_log,
            )  # fmt: skip
            if tick % every == 0:
                if self_play:
                    seat_env = torch.cat([torch.arange(envs, device=device)] * 2)
                    seat_team = torch.cat([torch.zeros(envs, dtype=torch.long, device=device),
                                           torch.ones(envs, dtype=torch.long, device=device)])
                else:
                    seat_env = torch.arange(envs, device=device)
                    seat_team = team_a
                keep = own & recording.index_select(0, seat_env)[:, None]
                row, slot = keep.nonzero(as_tuple=True)
                environment = seat_env.index_select(0, row)
                samples["game"].append(game_id.index_select(0, environment).cpu())
                samples["seat"].append(seat_team.index_select(0, row).to(torch.int8).cpu())
                samples["slot"].append(slot.to(torch.int16).cpu())
                samples["tick"].append(age.index_select(0, environment).to(torch.int32).cpu())
                samples["value"].append(value[row, slot].cpu())
                samples["win_probability"].append(win_probability[row, slot].cpu())
                samples["start"].append(start[environment, slot].cpu())
                samples["hidden"].append(hidden.index_select(0, row).cpu())
            ended = done & recording
            if bool(ended.any()):
                index = ended.nonzero().squeeze(-1)
                finals["game"].append(game_id.index_select(0, index).cpu())
                finals["final"].append(final.index_select(0, index).cpu())
                finals["length"].append((age.index_select(0, index) + 1).to(torch.int32).cpu())
                finals["result"].append(result.index_select(0, index).to(torch.int8).cpu())
            generation = generation + done.long()
            age = age_next
            tick += 1
            if tick == 1:
                began = time.time()  # the clock (cutoff, rates) starts after the compile
                print(f"first tick (compile) done at {datetime.now():%H:%M:%S}", flush=True)
            if tick % 500 == 0:
                finished = int(torch.minimum(generation, cap).sum())
                total = int(cap.sum())
                elapsed = time.time() - began
                rate = finished / elapsed if finished else 0.0
                eta = (
                    f"{datetime.now() + timedelta(seconds=(total - finished) / rate):%H:%M}"
                    if rate
                    else "?"
                )
                print(
                    f"{arguments.opponent} {size}v{size} tick {tick} games {finished}/{total} "
                    f"{elapsed:.0f} s, {tick / elapsed:.1f} ticks/s, ETA {eta} (tail: the "
                    f"longest last game)",
                    flush=True,
                )
            if time.time() - last_flush > FLUSH_SECONDS:
                save(True)
                last_flush = time.time()
            if arguments.seconds is not None and not cut and time.time() - began > arguments.seconds:
                cap = torch.minimum(cap, generation + 1)
                cut = True
                print(f"cutoff at {time.time() - began:.0f} s: no new recorded games", flush=True)
            if arguments.max_ticks is not None and tick >= arguments.max_ticks:
                break
            if bool((generation >= cap).all()):
                break
    save(False)
    print(f"wrote {arguments.out}.pt, {tick} ticks, {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
