"""The detached pair probe (queue item 27, author 2026-11-29): how well the trunk's ship tokens
hold the relative geometry of ship pairs, measured without training the trunk on it.

Until item 27 a pairwise head trained on this geometry as a loss term (pair_coefficient 0.1).
It is now a measurement: on every diagnostics pass (LearnConfig.diagnostics_every, inside
lean.learn.diagnostics.diagnose) the observed ship pairs of the diagnosed views are drawn,
their two trunk tokens cached detached (no gradient reaches the policy), and a small probe of
fixed architecture is fitted to convergence on part of them; its errors on the rest (held-out
views, whole micro-batches) are the `heads/pair/...` metrics in game units, with the near / far
/ nose splits and the constant baselines of the same rows.

The probe (`PairProbe`): the pairwise head's form (queue item 25's product combine): per token
an RMSNorm, then u = Linear(token_i) and v = Linear(token_j), a pair GELU(RMSNorm(u x v)), one
Linear to the six PAIR_COLUMNS' bins (lean.model.geometry, 127 each), HL-Gauss cross-entropy
in nats per column. Rows are ordered pairs (i on j, i != j, both observed), each with all six
targets of lean.game.pair_geometry (the symmetric columns appear once per order).

The fit (`Probe.fit`): Adam at probe_learning_rate on minibatches of probe_batch rows; every
probe_check_every steps the held-out loss; it stops when the loss has not improved by
probe_tolerance nats over probe_patience checks in a row, or at probe_max_steps, and keeps the
best check's weights. The next pass starts from them (a warm start, still run to the plateau).

Isolation: the tokens are detached copies; the probe's parameters, optimiser and random draws
(its own generators) are outside the policy and the update's generator, so the training is the
same with it on (lean/learn/tests/test_diagnostics.py).
"""

import math
import time

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lean import game
from lean.learn.diagnostics import (
    NOSE_ANGLE,
    PAIR_NEAR_RANGE,
    PAIR_UNITS,
    column_error,
    split_errors,
    wrapped,
)
from lean.model.geometry import PAIR_COLUMNS, SupportTable, support_cross_entropy, support_table

PROBE_HIDDEN = 128  # the pair layer's width (the pairwise head's until item 27)
PROBE_SEED = 27  # the probe's own generators


class PairProbe(nn.Module):
    """The probe network (module docstring): tokens (P, width) of the first and the second ship
    of each pair to logits (P, C, bins). The last layer starts orthogonal with gain 0.01 and
    bias 0 (uniform), every other layer at PyTorch's default; drawn from `generator`."""

    def __init__(self, width: int, generator: torch.Generator):
        super().__init__()
        self.columns = PAIR_COLUMNS
        self.bins = self.columns[0].bins
        self.token_norm = nn.RMSNorm(width)
        self.first = nn.Linear(width, PROBE_HIDDEN)
        self.second = nn.Linear(width, PROBE_HIDDEN)
        self.pair_norm = nn.RMSNorm(PROBE_HIDDEN)
        self.last = nn.Linear(PROBE_HIDDEN, len(self.columns) * self.bins)
        with torch.no_grad():
            for layer in (self.first, self.second):
                bound = 1.0 / math.sqrt(layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.uniform_(-bound, bound, generator=generator)
            nn.init.orthogonal_(self.last.weight, 0.01, generator=generator)
            self.last.bias.zero_()

    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        u, v = self.first(self.token_norm(first)), self.second(self.token_norm(second))
        pairs = F.gelu(self.pair_norm(u * v))
        return self.last(pairs).unflatten(-1, (len(self.columns), self.bins))


class PairRows:
    """The probe's rows gathered over a pass's micro-batches: per micro-batch the drawn pairs'
    detached tokens (first, second), their targets (P, C) and range (P,)."""

    def __init__(self) -> None:
        self.parts: list[tuple[Tensor, Tensor, Tensor]] = []

    def add(self, first: Tensor, second: Tensor, values: Tensor) -> None:
        self.parts.append((first, second, values))

    def split(self, held_out_every: int) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """(fit, held-out) each (first, second, values) concatenated: every held_out_every-th
        micro-batch held out (whole views), the rest fitted."""
        held = [part for index, part in enumerate(self.parts) if index % held_out_every == 0]
        fit = [part for index, part in enumerate(self.parts) if index % held_out_every != 0]

        def joined(parts):
            return tuple(torch.cat(column) for column in zip(*parts, strict=True))

        return joined(fit), joined(held)


def observed_pairs(observed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Every ordered pair (i on j, i != j) with both ships observed, of observed (T, B, N):
    (tick-view index into T x B, first slot, second slot), each (Q,) long."""
    slots = observed.shape[-1]
    others = ~torch.eye(slots, dtype=torch.bool, device=observed.device)
    valid = observed[..., :, None] & observed[..., None, :] & others  # (T, B, N, N)
    flat, first, second = valid.flatten(0, 1).nonzero(as_tuple=True)
    return flat, first, second


def draw_rows(
    rows: PairRows,
    tokens: Tensor,
    observation,
    geometry: Tensor,
    observed: Tensor,
    count: int,
    generator: torch.Generator,
) -> None:
    """Into `rows`: up to `count` of one micro-batch's observed ordered pairs, drawn uniformly
    without replacement from `generator` (on the CPU), with their detached float32 tokens
    (tokens (T, B, N, width)) and targets (lean.game.pair_geometry of the observation's
    positions and headings and the geometry record (T, B, N, GEOMETRY_COLUMNS)). Rows with a
    non-finite target are dropped (a masked row's record can give 0 / 0; only observed rows are
    drawn, so none is expected)."""
    flat, first, second = observed_pairs(observed)
    if flat.numel() == 0:
        return
    chosen = torch.randperm(flat.numel(), generator=generator)[:count].to(flat.device)
    flat, first, second = flat[chosen], first[chosen], second[chosen]
    width = tokens.shape[-1]
    tokens = tokens.detach().float().flatten(0, 1)  # (T B, N, width)
    position = observation.pos.flatten(0, 1)
    heading = observation.heading.flatten(0, 1)
    record = geometry.float().flatten(0, 1)
    values = game.pair_geometry(
        position[flat, first], heading[flat, first], record[flat, first],
        position[flat, second], record[flat, second],
    )  # fmt: skip
    values = torch.stack([values[column.name] for column in PAIR_COLUMNS], -1)
    finite = torch.isfinite(values).all(-1)
    rows.add(
        tokens[flat, first][finite].reshape(-1, width),
        tokens[flat, second][finite].reshape(-1, width),
        values[finite],
    )


class Probe:
    """The pair probe across a stage's diagnostics passes: the network (built on the first
    fit), its optimiser and generators, kept between passes for the warm start. Not saved in
    checkpoints (a resumed run starts it cold)."""

    def __init__(self, config, seed: int = PROBE_SEED) -> None:
        self.config = config
        self.seed = seed
        self.network: PairProbe | None = None
        self.optimiser = None
        self.draws = torch.Generator().manual_seed(seed)  # the pair draws, on the CPU
        self.table = None

    def per_batch(self, batches: int) -> int:
        """Pairs drawn per micro-batch for probe_pairs over `batches` micro-batches."""
        return math.ceil(self.config.probe_pairs / max(1, batches))

    def _build(self, width: int, device) -> None:
        generator = torch.Generator().manual_seed(self.seed)
        # nn.Linear's own initialisation draws from torch's default generator before PairProbe
        # redraws the weights from `generator`: put that generator's state back.
        with torch.random.fork_rng(devices=[]):
            self.network = PairProbe(width, generator).to(device)
        self.optimiser = torch.optim.Adam(
            self.network.parameters(), lr=self.config.probe_learning_rate
        )
        self.table = SupportTable(*(part.to(device) for part in support_table(PAIR_COLUMNS)))

    def _loss(self, first: Tensor, second: Tensor, values: Tensor) -> Tensor:
        logits = self.network(first, second)
        return support_cross_entropy(logits, values, self.table).mean()

    def _held_out_loss(self, held: tuple[Tensor, ...]) -> float:
        with torch.no_grad():
            total, rows = 0.0, held[0].shape[0]
            for start in range(0, rows, self.config.probe_batch):
                part = slice(start, start + self.config.probe_batch)
                total += (
                    float(self._loss(*(column[part] for column in held))) * (held[0][part].shape[0])
                )
            return total / max(1, rows)

    def fit(self, rows: PairRows) -> dict[str, float]:
        """Fit to the plateau on the fit rows (module docstring) and return the held-out
        errors in game units (RATIO-free: final means) with the fit's steps and seconds.
        Empty with too few rows to split."""
        config = self.config
        began = time.perf_counter()
        if len(rows.parts) < 2:
            return {}
        fit, held = rows.split(config.probe_held_out_every)
        if fit[0].shape[0] == 0 or held[0].shape[0] == 0:
            return {}
        device = fit[0].device
        if self.network is None:
            self._build(fit[0].shape[-1], device)
        order = torch.Generator(device=device).manual_seed(
            int(torch.randint(0, 2**62, (1,), generator=self.draws))
        )

        def snapshot() -> dict[str, Tensor]:
            return {name: value.clone() for name, value in self.network.state_dict().items()}

        best, best_state = self._held_out_loss(held), snapshot()
        stale, steps = 0, 0
        with torch.enable_grad():
            while steps < config.probe_max_steps:
                index = torch.randint(
                    0, fit[0].shape[0], (config.probe_batch,), generator=order, device=device
                )
                loss = self._loss(*(column[index] for column in fit))
                self.optimiser.zero_grad(set_to_none=True)
                loss.backward()
                self.optimiser.step()
                steps += 1
                if steps % config.probe_check_every == 0:
                    now = self._held_out_loss(held)
                    stale = 0 if now < best - config.probe_tolerance else stale + 1
                    if now < best:
                        best, best_state = now, snapshot()
                    if stale >= config.probe_patience:
                        break
        self.network.load_state_dict(best_state)
        out = self.errors(held)
        out["probe/pair/held_out_nats"] = best
        out["probe/pair/fit_steps"] = float(steps)
        out["probe/pair/fit_rows"] = float(fit[0].shape[0])
        out["probe/pair/held_out_rows"] = float(held[0].shape[0])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        out["probe/pair/fit_seconds"] = time.perf_counter() - began
        return out

    @torch.no_grad()
    def errors(self, held: tuple[Tensor, ...]) -> dict[str, float]:
        """The held-out rows' errors and baselines in game units:
        `heads/pair/{error,baseline}[/near|/far]/<column>_<unit>` (near: closer than
        PAIR_NEAR_RANGE) and `heads/pair/{error,baseline}/nose/gun_error_mrad` (|gun error|
        below NOSE_ANGLE); the baseline the constant predictor of these rows
        (lean.learn.diagnostics.baseline_deviation)."""
        first, second, values = held
        logits = torch.cat(
            [
                self.network(first[start : start + self.config.probe_batch],
                             second[start : start + self.config.probe_batch])
                for start in range(0, first.shape[0], self.config.probe_batch)
            ]
        )  # fmt: skip
        distance = values[..., 0]
        near = distance < PAIR_NEAR_RANGE
        valid = torch.ones_like(near)
        sums: dict[str, Tensor] = {}
        for index, column in enumerate(PAIR_COLUMNS):
            unit, scale = PAIR_UNITS[column.name]
            target = values[..., index]
            error = column_error(column, logits[..., index, :], target, self.table.centres[index])
            groups = {"": valid, "near": near, "far": ~near}
            if column.name == "gun_error":
                groups["nose"] = wrapped(target).abs() < NOSE_ANGLE
            split_errors(
                sums,
                "heads/pair",
                f"{column.name}_{unit}",
                column,
                error,
                target,
                valid.float(),
                groups,
                scale,
            )
        names = list(sums)
        host = torch.stack([sums[name] for name in names]).tolist()
        out = {}
        for name, (numerator, denominator) in zip(names, host, strict=True):
            if denominator > 0:
                out[name.split(":", 1)[1]] = numerator / denominator
        return out


def probe_metric_names() -> set[str]:
    """Every name Probe.fit can report (a group without rows on a pass, such as the near
    pairs of a short run, is left out of that pass)."""
    names = {
        "probe/pair/held_out_nats",
        "probe/pair/fit_steps",
        "probe/pair/fit_rows",
        "probe/pair/held_out_rows",
        "probe/pair/fit_seconds",
    }
    for column in PAIR_COLUMNS:
        unit = PAIR_UNITS[column.name][0]
        groups = ("", "near", "far") + (("nose",) if column.name == "gun_error" else ())
        for kind in ("error", "baseline"):
            for group in groups:
                tag = f"/{group}" if group else ""
                names.add(f"heads/pair/{kind}{tag}/{column.name}_{unit}")
    return names
