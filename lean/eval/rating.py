"""Win rates, their standard errors, the adaptive allocation of games, a Bradley-Terry (Elo)
fit, the choice of pairings by expected information, and the break-even team ratio."""

import heapq
import math

import torch

ELO_PER_NAT = 400.0 / math.log(10.0)


def standard_error(score: float, games: int) -> float:
    """The standard error of a score (wins plus half the draws) over `games` games, from the
    score shrunk half a game towards 0.5 (finite at 0 and at every game won); infinite with
    no games."""
    if games <= 0:
        return math.inf
    rate = (score + 0.5) / (games + 1.0)
    return math.sqrt(rate * (1.0 - rate) / games)


def allocate(pairings: list[tuple[float, int]], games: int, step: int = 2) -> list[int]:
    """New games per pairing, `games` in all, in lots of `step` (a lot keeps the two sides
    level), each lot to the pairing whose standard error is the largest at that point.
    `pairings` holds each pairing's (score, games) so far; as games are added a pairing's
    error is projected with its current shrunk rate."""

    def projected(index: int, total: int) -> float:
        score, played = pairings[index]
        if total == 0:
            return math.inf
        rate = (score + 0.5) / (played + 1.0)
        return math.sqrt(rate * (1.0 - rate) / total)

    added = [0] * len(pairings)
    heap = [(-projected(index, played), index) for index, (_, played) in enumerate(pairings)]
    heapq.heapify(heap)
    for _ in range(games // step):
        _, index = heapq.heappop(heap)
        added[index] += step
        heapq.heappush(heap, (-projected(index, pairings[index][1] + added[index]), index))
    return added


def bradley_terry_fit(
    results: list[tuple[int, int, float, float]],
    agents: int,
    anchor: int = 0,
    prior_elo: float = 1000.0,
    iterations: int = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The Bradley-Terry fit in nats: ratings (agents,) float64 with the anchor at 0, and
    their covariance (agents, agents) float64 (the inverse of the log-posterior's Hessian; the
    anchor's row and column zero). `results`: (agent A, agent B, games, A's score), agents
    numbered 0 .. agents - 1; P(A beats B) = sigmoid(r_A - r_B), a draw is half a win. A
    Gaussian prior of standard deviation `prior_elo` (in Elo) about the anchor keeps unbeaten
    or unconnected agents finite. Newton's method on the log-posterior."""
    rating = torch.zeros(agents, dtype=torch.float64)
    precision = (ELO_PER_NAT / prior_elo) ** 2
    free = torch.ones(agents, dtype=torch.bool)
    free[anchor] = False
    covariance = torch.zeros(agents, agents, dtype=torch.float64)
    indices = free.nonzero()[:, 0]
    results = [row for row in results if row[0] != row[1]]  # self-play carries no information
    if agents < 2:
        return rating, covariance
    if not results:
        covariance[indices[:, None], indices] = torch.eye(len(indices), dtype=torch.float64) / (
            precision
        )
        return rating, covariance
    first = torch.tensor([row[0] for row in results])
    second = torch.tensor([row[1] for row in results])
    games = torch.tensor([float(row[2]) for row in results], dtype=torch.float64)
    score = torch.tensor([float(row[3]) for row in results], dtype=torch.float64)
    for _ in range(iterations):
        expected = torch.sigmoid(rating[first] - rating[second])
        residual = score - games * expected
        gradient = (
            torch.zeros(agents, dtype=torch.float64)
            .index_add_(0, first, residual)
            .index_add_(0, second, -residual)
        )
        gradient -= precision * rating
        hessian = information(first, second, games * expected * (1.0 - expected), agents)
        hessian += precision * torch.eye(agents, dtype=torch.float64)
        sub = hessian[free][:, free]
        step = torch.linalg.solve(sub, gradient[free])
        rating[free] += step
        if step.abs().max() < 1e-10:
            break
    expected = torch.sigmoid(rating[first] - rating[second])
    hessian = information(first, second, games * expected * (1.0 - expected), agents)
    hessian += precision * torch.eye(agents, dtype=torch.float64)
    covariance[indices[:, None], indices] = torch.linalg.inv(hessian[free][:, free])
    return rating, covariance


def information(first: torch.Tensor, second: torch.Tensor, weight: torch.Tensor, agents: int):
    """The Fisher information (agents, agents) of games between `first` and `second` with
    per-pairing weights `weight` (games x p (1 - p)): a graph Laplacian."""
    hessian = torch.zeros(agents, agents, dtype=torch.float64)
    hessian.index_put_((first, first), weight, accumulate=True)
    hessian.index_put_((second, second), weight, accumulate=True)
    hessian.index_put_((first, second), -weight, accumulate=True)
    hessian.index_put_((second, first), -weight, accumulate=True)
    return hessian


def bradley_terry(
    results: list[tuple[int, int, float, float]],
    agents: int,
    anchor: int = 0,
    anchor_elo: float = 1000.0,
    prior_elo: float = 1000.0,
    iterations: int = 50,
) -> tuple[list[float], list[float]]:
    """Elo ratings and their standard errors from pairings `results` (bradley_terry_fit):
    `anchor` fixed at `anchor_elo` (standard error 0), ELO_PER_NAT Elo per nat (400 per
    factor 10 in the odds)."""
    rating, covariance = bradley_terry_fit(results, agents, anchor, prior_elo, iterations)
    errors = (covariance.diagonal().clamp(min=0.0).sqrt() * ELO_PER_NAT).tolist()
    return (rating * ELO_PER_NAT + anchor_elo).tolist(), errors


def rank_one(covariance: torch.Tensor, first: int, second: int, weight: float) -> torch.Tensor:
    """The covariance after `weight` (games x p (1 - p)) more information between two agents
    (Sherman-Morrison: the inverse of the information plus weight d d^T, d = e_first -
    e_second)."""
    column = covariance[:, first] - covariance[:, second]
    spread = float(column[first] - column[second])
    return covariance - torch.outer(column, column) * (weight / (1.0 + weight * spread))


def plan_pairings(
    rating: torch.Tensor,
    covariance: torch.Tensor,
    pairs: list[tuple[int, int]],
    target_variance: float | torch.Tensor,
    games: int,
    lot: int = 8,
) -> list[int]:
    """Games for each of `pairs`, up to `games` in lots of `lot`: each lot goes to the pairing
    whose expected information (lot x p (1 - p) at the fitted ratings, p = sigmoid(r_A -
    r_B)) most reduces the agents' variances in excess of `target_variance` (nats squared):
    sum over agents of max(variance - target, 0) before less after, the covariance updated
    by the lot (rank_one) before the next. Stops early when no pairing reduces the excess.
    `rating` and `covariance` in nats (bradley_terry_fit; the anchor's variance zero);
    `target_variance` one number or one per agent (infinite: the agent's variance does not
    count)."""
    added = [0] * len(pairs)
    if not pairs or games < lot:
        return added
    covariance = covariance.clone()
    first = torch.tensor([pair[0] for pair in pairs])
    second = torch.tensor([pair[1] for pair in pairs])
    expected = torch.sigmoid(rating[first] - rating[second])
    weight = lot * expected * (1.0 - expected)
    target = torch.as_tensor(target_variance, dtype=torch.float64).expand(len(rating))
    for _ in range(games // lot):
        variance = covariance.diagonal()
        excess = (variance - target).clamp(min=0.0)
        if float(excess.sum()) <= 0.0:
            break
        columns = covariance[:, first] - covariance[:, second]  # (agents, pairs)
        spread = (
            columns[first, torch.arange(len(pairs))] - columns[second, torch.arange(len(pairs))]
        )
        reduction = columns.square() * (weight / (1.0 + weight * spread))
        after = (variance[:, None] - reduction - target[:, None]).clamp(min=0.0)
        gain = (excess[:, None] - after).sum(0)
        best = int(gain.argmax())
        if float(gain[best]) <= 1e-12:
            break
        added[best] += lot
        covariance = rank_one(covariance, pairs[best][0], pairs[best][1], float(weight[best]))
    return added


def break_even(rows: list[tuple[int, int, float, float]]) -> dict:
    """A logistic fit of A's score against x = ln(B's ships / A's ships), from `rows` (A's
    ships, B's ships, games, A's score): score = sigmoid(a + b x). Returns {"ratio": the
    break-even ratio exp(-a / b) (B's ships per ship of A at a score of one half), "low",
    "high": its 95% interval (the delta method on x), "slope": b, "games"}; ratio None when
    the fit has no falling slope."""
    x = torch.tensor([math.log(row[1] / row[0]) for row in rows], dtype=torch.float64)
    games = torch.tensor([float(row[2]) for row in rows], dtype=torch.float64)
    score = torch.tensor([float(row[3]) for row in rows], dtype=torch.float64)
    design = torch.stack([torch.ones_like(x), x], -1)
    weights = torch.zeros(2, dtype=torch.float64)
    ridge = 1e-6 * torch.eye(2, dtype=torch.float64)
    for _ in range(100):
        expected = torch.sigmoid(design @ weights)
        gradient = design.T @ (score - games * expected)
        hessian = (design.T * (games * expected * (1.0 - expected))) @ design + ridge
        step = torch.linalg.solve(hessian, gradient)
        weights += step
        if step.abs().max() < 1e-10:
            break
    covariance = torch.linalg.inv(hessian)
    intercept, slope = weights.tolist()
    result = {"slope": slope, "games": float(games.sum()), "ratio": None, "low": None, "high": None}
    if slope >= 0.0:
        return result
    crossing = -intercept / slope
    gradient = torch.tensor([-1.0 / slope, intercept / slope**2], dtype=torch.float64)
    error = math.sqrt(max(0.0, float(gradient @ covariance @ gradient)))
    result.update(
        ratio=math.exp(crossing),
        low=math.exp(crossing - 1.96 * error),
        high=math.exp(crossing + 1.96 * error),
    )
    return result
