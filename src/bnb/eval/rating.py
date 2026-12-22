"""Win rates, their standard errors, the adaptive allocation of games, a Bradley-Terry (Elo)
fit, the choice of pairings by expected information (for any objective of contrasts), and the
break-even team ratio."""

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


def lot_gains(
    rating: torch.Tensor,
    covariance: torch.Tensor,
    pairs: list[tuple[int, int]],
    contrasts: torch.Tensor,
    target_variance: torch.Tensor,
    lot: int,
) -> torch.Tensor:
    """(pairs,) how much one lot of `lot` games of each pairing would reduce the objective:
    the sum over `contrasts` (K, agents) of max(variance - target, 0), the variance of a
    contrast c being c^T covariance c and `target_variance` (K,) in nats squared. A lot's
    expected information is lot x p (1 - p) at the fitted ratings, p = sigmoid(r_A - r_B);
    it lowers c^T covariance c by w (c^T covariance d)^2 / (1 + w d^T covariance d), d = e_A -
    e_B (Sherman-Morrison, as rank_one)."""
    first = torch.tensor([pair[0] for pair in pairs])
    second = torch.tensor([pair[1] for pair in pairs])
    expected = torch.sigmoid(rating[first] - rating[second])
    weight = lot * expected * (1.0 - expected)
    projected = contrasts @ covariance  # (K, agents)
    variance = (projected * contrasts).sum(1)
    excess = (variance - target_variance).clamp(min=0.0)
    columns = covariance[:, first] - covariance[:, second]  # (agents, pairs)
    spread = columns[first, torch.arange(len(pairs))] - columns[second, torch.arange(len(pairs))]
    along = projected[:, first] - projected[:, second]  # (K, pairs)
    reduction = along.square() * (weight / (1.0 + weight * spread))
    after = (variance[:, None] - reduction - target_variance[:, None]).clamp(min=0.0)
    return (excess[:, None] - after).sum(0)


def plan_contrasts(
    rating: torch.Tensor,
    covariance: torch.Tensor,
    pairs: list[tuple[int, int]],
    contrasts: torch.Tensor,
    target_variance: float | torch.Tensor,
    games: int,
    lot: int = 8,
) -> tuple[list[int], torch.Tensor]:
    """Games for each of `pairs`, up to `games` in lots of `lot`: each lot goes to the pairing
    whose expected information most reduces the objective (lot_gains), the covariance updated
    by the lot (rank_one) before the next. Stops early when no pairing reduces it. Returns the
    games per pairing and the covariance after them. `rating` and `covariance` in nats (the
    anchor's variance zero); `target_variance` one number or one per contrast (infinite: the
    contrast does not count)."""
    added = [0] * len(pairs)
    covariance = covariance.clone()
    if not pairs or games < lot or len(contrasts) == 0:
        return added, covariance
    contrasts = torch.as_tensor(contrasts, dtype=torch.float64)
    target = torch.as_tensor(target_variance, dtype=torch.float64).expand(len(contrasts))
    for _ in range(games // lot):
        gain = lot_gains(rating, covariance, pairs, contrasts, target, lot)
        best = int(gain.argmax())
        if float(gain[best]) <= 1e-12:
            break
        a, b = pairs[best]
        expected = float(torch.sigmoid(rating[a] - rating[b]))
        added[best] += lot
        covariance = rank_one(covariance, a, b, lot * expected * (1.0 - expected))
    return added, covariance


def plan_pairings(
    rating: torch.Tensor,
    covariance: torch.Tensor,
    pairs: list[tuple[int, int]],
    target_variance: float | torch.Tensor,
    games: int,
    lot: int = 8,
) -> list[int]:
    """plan_contrasts with one contrast per agent (its own rating): each lot to the pairing
    that most reduces the agents' variances in excess of `target_variance` (one number or one
    per agent; infinite: the agent's variance does not count)."""
    contrasts = torch.eye(len(rating), dtype=torch.float64)
    target = torch.as_tensor(target_variance, dtype=torch.float64).expand(len(rating))
    return plan_contrasts(rating, covariance, pairs, contrasts, target, games, lot)[0]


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
