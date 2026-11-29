"""Queue item 28's analysis of collect.py's records (team1.pt, team4.pt, team16.pt in DATA):
Monte Carlo returns per level under one discount, the supports they imply, per-level GAE
advantages and their shares, and the outcome's price of a kill and of damage.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. uv run --no-sync python \
        docs/rewrite/sections/returns-28/analyse.py DATA OUT.json

Every return and advantage comes from the learner's own code: the rewards are reward_step's
(collect.py), the returns and advantages lean.learn.returns.generalised_advantages (a
Monte Carlo return is GAE with value 0 and lambda 1), the dead ships' values
fallen_team_values, the shares advantage_sums / advantage_shares. Levels are handled at
unit weight (each level's reward divided by the collection's weight: damage per 100
points, kill_death per kill, outcome per win), so any weight vector is a rescaling.

Rows: every ship alive at the tick's start (the rows that train) on ticks of episodes that
ended inside the run.

Critics (no trained critic exists for this game under one discount):
- "zero": V = 0, the untrained critic (a uniform softmax over a symmetric support reads 0);
  the advantage is then the (gamma lambda)-discounted reward sum.
- "material": V = the mean Monte Carlo return of the row's level in its cell of a table over
  (own team alive, enemy alive, own shield in 20-point bins, team shield difference in
  100-point bins), fitted on the same rows (in-sample); a fallen ship's value as the learner
  has it (fallen_team_values). A crude critic that knows the material balance.

Price (the shaping rule): a logistic fit of the team's win on (alive difference, shield
difference per 100 points) over team-ticks of decided episodes (draws left out), turned into
the outcome's discounted value 10 x (2 P - 1) x gamma^(ticks to the end); a kill's price is
the mean change of that value when the enemy count drops by one, 100 damage points' the mean
derivative in the shield difference, both over the valued rows at the training size.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from lean.learn.returns import (
    advantage_shares,
    advantage_sums,
    fallen_team_values,
    generalised_advantages,
)
from lean.model.geometry import GeometryColumn

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("calibrate15", HERE.parent / "calibrate-15" / "analyse.py")
calibrate15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calibrate15)
occupancy = calibrate15.occupancy

LEVELS = ("damage", "kill_death", "outcome")
OLD_DISCOUNTS = (0.982, 0.990, 0.9997)
OLD_LAMBDAS = (0.81, 0.90, 0.97)
NEW_DISCOUNT, NEW_LAMBDA = 0.9997, 0.97
CURRENT_WEIGHTS = (2.74, 2.83, 10.0)
CHUNK = 32
PERCENTILES = (0.0, 0.0005, 0.001, 0.01, 0.5, 0.99, 0.999, 0.9995, 1.0)
SHIELD_BINS, DIFFERENCE_BINS = 5, 9


def load(path: Path) -> dict:
    record = torch.load(path, weights_only=False)
    done = record["done"]
    ticks = done.shape[0]
    index = torch.arange(ticks)[:, None]
    last_end = torch.where(done, index, -1).amax(0)
    record["complete"] = index <= last_end[None, :]  # (T, E)
    scale = torch.tensor(record["reward_weights"], dtype=torch.float32)
    record["reward"] = record["reward"] / scale  # unit weight
    return record


def material(record: dict, envs: slice) -> dict:
    """Per row (T, e, N): own alive, enemy alive, own shield, team shield difference (points)."""
    alive, team = record["alive"][:, envs], record["team"][:, envs].long()
    shield = record["shield"][:, envs].float() * alive
    counts = torch.stack([(alive & (team == t)).sum(-1) for t in (0, 1)], -1)  # (T, e, 2)
    shields = torch.stack([(shield * (team == t)).sum(-1) for t in (0, 1)], -1)
    own = torch.gather(counts, -1, team)
    enemy = torch.gather(counts, -1, 1 - team)
    difference = torch.gather(shields, -1, team) - torch.gather(shields, -1, 1 - team)
    return {"own": own, "enemy": enemy, "shield": shield, "difference": difference}


def cells(m: dict, slots: int) -> torch.Tensor:
    size = slots + 1
    shield_bin = (m["shield"] / 20.0).floor().clamp(0, SHIELD_BINS - 1).long()
    half = DIFFERENCE_BINS // 2
    difference_bin = (m["difference"] / 100.0).round().clamp(-half, half).long() + half
    return ((m["own"] * size + m["enemy"]) * SHIELD_BINS + shield_bin) * DIFFERENCE_BINS + (
        difference_bin
    )


def run_gae(record, envs, value, discounts, lambdas):
    reward = record["reward"][:, envs]
    done = record["done"][:, envs]
    bootstrap = torch.zeros(reward.shape[1:])
    return generalised_advantages(reward, value, bootstrap, done, discounts, lambdas)[0]


def quantiles(values: torch.Tensor) -> dict:
    ordered = torch.sort(values).values
    last = ordered.numel() - 1
    return {str(share): float(ordered[round(share * last)]) for share in PERCENTILES}


def analyse_size(record: dict, out: dict) -> dict:
    envs_total, slots = record["done"].shape[1], record["alive"].shape[2]
    schemes = {
        "old": (torch.tensor(OLD_DISCOUNTS), torch.tensor(OLD_LAMBDAS)),
        "new": (torch.full((3,), NEW_DISCOUNT), torch.full((3,), NEW_LAMBDA)),
    }
    table_cells = (slots + 1) ** 2 * SHIELD_BINS * DIFFERENCE_BINS
    returns = {name: [] for name in schemes}
    sums = {name: torch.zeros(table_cells, 3, dtype=torch.float64) for name in schemes}
    counts = torch.zeros(table_cells, dtype=torch.float64)
    chunks = [slice(s, min(s + CHUNK, envs_total)) for s in range(0, envs_total, CHUNK)]
    # Pass 1: Monte Carlo returns (value 0, lambda 1) and the material tables.
    for envs in chunks:
        valued = record["alive"][:, envs] & record["complete"][:, envs, None]
        cell = cells(material(record, envs), slots)[valued]
        counts += torch.bincount(cell, minlength=table_cells).double()
        zero = torch.zeros_like(record["reward"][:, envs])
        for name, (discounts, _) in schemes.items():
            mc = run_gae(record, envs, zero, discounts, 1.0)[valued]
            returns[name].append(mc)
            sums[name].index_add_(0, cell, mc.double())
    tables = {name: (sums[name] / counts.clamp(min=1)[:, None]).float() for name in schemes}
    result: dict = {"rows": int(counts.sum()), "episodes": int(record["done"].sum())}
    for name in schemes:
        values = torch.cat(returns[name])
        result[f"returns_{name}"] = {
            level: quantiles(values[:, i]) for i, level in enumerate(LEVELS)
        }
        result[f"returns_{name}_std"] = values.std(0).tolist()
        out.setdefault("_values", {})[name] = values
    # Pass 2: GAE advantages under both critics, their covariances (unit weights) and the
    # learner's shares at the current weights.
    for name, (discounts, lambdas) in schemes.items():
        for critic in ("zero", "material"):
            moment = torch.zeros(3, 3, dtype=torch.float64)
            mean = torch.zeros(3, dtype=torch.float64)
            rows = 0
            learner = None
            for envs in chunks:
                valued = record["alive"][:, envs] & record["complete"][:, envs, None]
                if critic == "zero":
                    value = torch.zeros_like(record["reward"][:, envs])
                else:
                    cell = cells(material(record, envs), slots)
                    value = tables[name][cell] * record["alive"][:, envs, :, None]
                    fallen = record["exists"][:, envs] & ~record["alive"][:, envs]
                    value = fallen_team_values(value, record["alive"][:, envs], fallen)
                advantage = run_gae(record, envs, value, discounts, lambdas)
                x = advantage[valued].double()
                moment += x.T @ x
                mean += x.sum(0)
                rows += x.shape[0]
                weighted = advantage * torch.tensor(CURRENT_WEIGHTS)
                part = advantage_sums(weighted, valued)
                learner = part if learner is None else learner + part
            mean /= rows
            covariance = moment / rows - torch.outer(mean, mean)
            shares, deviation = advantage_shares(learner)
            result[f"advantage_{name}_{critic}"] = {
                "covariance": covariance.tolist(),
                "shares_current_weights": shares.tolist(),
                "deviation_current_weights": float(deviation),
            }
    return result


def price(record: dict) -> dict:
    """The outcome's price of a kill and of 100 damage points (module docstring)."""
    envs_total = record["done"].shape[1]
    alive, team = record["alive"], record["team"].long()
    done, complete = record["done"], record["complete"]
    ticks = done.shape[0]
    # Each environment's result per tick: the outcome reward of a team-0 ship at its end.
    outcome = record["reward"][..., 2]  # unit weight: +1 win, -1 loss, 0 draw
    team0_result = torch.where(team == 0, outcome, -outcome).sum(-1).sign()  # (T, E) at ends
    # Backward fill: each tick's episode result and ticks to the end.
    result = torch.zeros(ticks, envs_total)
    to_end = torch.zeros(ticks, envs_total)
    running_result = torch.zeros(envs_total)
    running_to_end = torch.zeros(envs_total)
    for tick in reversed(range(ticks)):
        running_result = torch.where(done[tick], team0_result[tick], running_result)
        running_to_end = torch.where(done[tick], 0.0, running_to_end + 1.0)
        result[tick], to_end[tick] = running_result, running_to_end
    m = material(record, slice(None))
    alive_counts = torch.stack([(alive & (team == t)).sum(-1) for t in (0, 1)], -1).float()
    shield = record["shield"].float() * alive
    shields = torch.stack([(shield * (team == t)).sum(-1) for t in (0, 1)], -1)
    decided = complete & (result != 0)
    x = torch.stack(
        [alive_counts[..., 0] - alive_counts[..., 1], (shields[..., 0] - shields[..., 1]) / 100.0],
        -1,
    )[decided]
    y = (result[decided] > 0).float()
    # Both teams' views (symmetry: no intercept).
    x, y = torch.cat([x, -x]), torch.cat([y, 1 - y])
    coefficient = torch.zeros(2, requires_grad=True)
    optimiser = torch.optim.LBFGS([coefficient], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ coefficient, y)
        loss.backward()
        return loss

    optimiser.step(closure)
    a, b = coefficient.detach().tolist()
    with torch.no_grad():
        loss = float(torch.nn.functional.binary_cross_entropy_with_logits(x @ coefficient, y))
    # Per valued row (the ship's team view): the discounted outcome value and its changes.
    valued = alive & complete[..., None]
    z = a * (m["own"] - m["enemy"]).float() + b * m["difference"] / 100.0
    discount = (NEW_DISCOUNT ** to_end)[..., None].expand_as(z)
    p = torch.sigmoid(z)
    kill = (20.0 * discount * (torch.sigmoid(z + a) - p))[valued]
    damage = (20.0 * discount * p * (1 - p) * b)[valued]
    return {
        "logit_alive": a,
        "logit_shield_per_100": b,
        "log_loss": loss,
        "log_loss_base": float(np.log(2)),
        "kill_price": float(kill.mean()),
        "damage_price_per_100": float(damage.mean()),
        "rows": int(valued.sum()),
    }


def shares(covariance: np.ndarray, weights: np.ndarray) -> np.ndarray:
    total = covariance @ weights
    return weights * total / float(weights @ total)


def main() -> None:
    data, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    report: dict = {}
    values: dict = {}
    for n in (4, 1, 16):
        path = data / f"team{n}.pt"
        if not path.exists():
            continue
        record = load(path)
        scratch: dict = {}
        report[f"{n}v{n}"] = analyse_size(record, scratch)
        values[n] = scratch["_values"]
        if n == 4:
            report["price_4v4"] = price(record)
        else:
            report[f"price_{n}v{n}"] = price(record)
        del record
    out_path.write_text(json.dumps(report, indent=1))
    torch.save({n: v["new"] for n, v in values.items()}, out_path.with_suffix(".returns.pt"))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
