"""The experiment's analysis from a ratings CSV (agent, size, rating, se; one row per agent and
team size, extra columns ignored): per rating size, the arm-by-seed table, each arm's mean and
seed spread, paired differences between arms with intervals, and the arm-by-seed interaction.

Model (two-way, one rating per arm and seed): rating = mean + arm + seed + interaction +
measurement, the measurement's variance the rating's se squared (known). With A arms and S
seeds (the seeds every arm has, S >= 2):
- the residual mean square (A - 1)(S - 1) degrees of freedom estimates interaction +
  measurement variance; the interaction's variance is its excess over the mean se squared,
  tested by residual SS / mean se^2 ~ chi^2((A - 1)(S - 1)) under no interaction;
- the seed variance shared across arms (a seed offset every arm sees) is
  (MS_seed - MS_residual) / A (method of moments, at least 0), F-tested against the residual;
- the share of the seed-to-seed variance an arm sees that is shared: shared / (shared +
  interaction).
Paired differences per seed (arm minus baseline) give a t interval over seeds (S - 1 degrees
of freedom); with one seed only the ratings' se give an interval (no seed spread: a screen).

The spec's primary comparison (arm minus baseline at one size, lean.experiment.spec.Primary)
is reported first; every other difference, size and test is secondary, its interval not
adjusted for the number of comparisons. A confirm's report also gives the number of arms its
screen specs screened (the comparisons the confirmed arms were chosen from).
"""

import csv
import dataclasses
import math
from pathlib import Path

from scipy import stats

from lean.experiment.runner import Job, plan
from lean.experiment.spec import Spec

LEVEL = 0.95


@dataclasses.dataclass(frozen=True)
class Cell:
    rating: float
    se: float


def read_ratings(path: Path) -> list[dict]:
    """The CSV's rows: agent (str), size (int), rating and se (float)."""
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        missing = {"agent", "size", "rating", "se"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return [
            dict(
                agent=row["agent"].strip(),
                size=int(row["size"]),
                rating=float(row["rating"]),
                se=float(row["se"]),
            )
            for row in reader
        ]


def agent_names(spec: Spec, job: Job) -> set[str]:
    """The names a run may have in a ratings CSV: its label, its final checkpoint's path, and
    lean.eval's agent text for it."""
    final = str(job.final)
    return {
        job.label,
        final,
        f"net:{final}",
        f"net:{final}:{spec.rating.weights}",
    }


def tables(spec: Spec, rows: list[dict]) -> dict[int, dict[tuple[str, int], Cell]]:
    """Per size {(arm, seed): Cell} of the spec's RL runs found in `rows`."""
    names = {}
    for job in plan(spec):
        if job.kind == "rl":
            for name in agent_names(spec, job):
                names[name] = (job.arm, job.seed)
    found: dict[int, dict[tuple[str, int], Cell]] = {}
    for row in rows:
        key = names.get(row["agent"])
        if key is not None:
            found.setdefault(row["size"], {})[key] = Cell(row["rating"], row["se"])
    return found


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_variance(values: list[float]) -> float:
    centre = mean(values)
    return sum((value - centre) ** 2 for value in values) / (len(values) - 1)


def t_interval(centre: float, standard_error: float, freedom: float) -> tuple[float, float]:
    half = stats.t.ppf(0.5 + LEVEL / 2, freedom) * standard_error
    return centre - half, centre + half


def normal_interval(centre: float, standard_error: float) -> tuple[float, float]:
    half = stats.norm.ppf(0.5 + LEVEL / 2) * standard_error
    return centre - half, centre + half


def arm_summary(cells: dict[tuple[str, int], Cell], arm: str, seeds: list[int]) -> dict:
    """An arm's mean over its seeds, the seed spread (observed, and less the measurement), the
    mean's standard error and interval."""
    present = [cells[arm, seed] for seed in seeds if (arm, seed) in cells]
    summary = dict(arm=arm, seeds=len(present))
    if not present:
        return summary
    ratings = [cell.rating for cell in present]
    measurement = mean([cell.se**2 for cell in present])
    summary.update(mean=mean(ratings), measurement_sd=math.sqrt(measurement))
    if len(present) >= 2:
        variance = sample_variance(ratings)
        standard_error = math.sqrt(variance / len(present))
        summary.update(
            seed_sd=math.sqrt(variance),
            seed_sd_less_measurement=math.sqrt(max(variance - measurement, 0.0)),
            standard_error=standard_error,
            interval=t_interval(summary["mean"], standard_error, len(present) - 1),
        )
    else:
        standard_error = math.sqrt(measurement)
        summary.update(
            standard_error=standard_error,
            interval=normal_interval(summary["mean"], standard_error),
            note="one seed: the interval is the rating's alone (no seed spread)",
        )
    return summary


def paired_difference(
    cells: dict[tuple[str, int], Cell], arm: str, baseline: str, seeds: list[int]
) -> dict:
    """`arm` minus `baseline` over the seeds both have: the mean, its interval (paired t over
    seeds; the ratings' se with one seed) and the unpaired standard error for comparison."""
    common = [seed for seed in seeds if (arm, seed) in cells and (baseline, seed) in cells]
    result = dict(arm=arm, baseline=baseline, seeds=len(common))
    if not common:
        return result
    differences = [cells[arm, seed].rating - cells[baseline, seed].rating for seed in common]
    measurement = mean(
        [cells[arm, seed].se ** 2 + cells[baseline, seed].se ** 2 for seed in common]
    )
    result.update(
        difference=mean(differences), per_seed=dict(zip(common, differences, strict=True))
    )
    if len(common) >= 2:
        standard_error = math.sqrt(sample_variance(differences) / len(common))
        unpaired = math.sqrt(
            (
                sample_variance([cells[arm, seed].rating for seed in common])
                + sample_variance([cells[baseline, seed].rating for seed in common])
            )
            / len(common)
        )
        result.update(
            standard_error=standard_error,
            interval=t_interval(result["difference"], standard_error, len(common) - 1),
            unpaired_standard_error=unpaired,
        )
    else:
        standard_error = math.sqrt(measurement)
        result.update(
            standard_error=standard_error,
            interval=normal_interval(result["difference"], standard_error),
            note="one seed: the interval is the ratings' alone (no seed spread)",
        )
    return result


def two_way(cells: dict[tuple[str, int], Cell], arms: list[str], seeds: list[int]) -> dict:
    """The arm-by-seed decomposition over the seeds every arm has (module docstring); {} with
    fewer than 2 arms or 2 such seeds."""
    complete = [seed for seed in seeds if all((arm, seed) in cells for arm in arms)]
    count_arms, count_seeds = len(arms), len(complete)
    if count_arms < 2 or count_seeds < 2:
        return dict(seeds=complete)
    value = {(arm, seed): cells[arm, seed].rating for arm in arms for seed in complete}
    grand = mean(list(value.values()))
    arm_means = {arm: mean([value[arm, seed] for seed in complete]) for arm in arms}
    seed_means = {seed: mean([value[arm, seed] for arm in arms]) for seed in complete}
    sum_arm = count_seeds * sum((arm_means[arm] - grand) ** 2 for arm in arms)
    sum_seed = count_arms * sum((seed_means[seed] - grand) ** 2 for seed in complete)
    residual = {key: value[key] - arm_means[key[0]] - seed_means[key[1]] + grand for key in value}
    sum_residual = sum(item**2 for item in residual.values())
    freedom_arm, freedom_seed = count_arms - 1, count_seeds - 1
    freedom_residual = freedom_arm * freedom_seed
    mean_square_arm = sum_arm / freedom_arm
    mean_square_seed = sum_seed / freedom_seed
    mean_square_residual = sum_residual / freedom_residual
    measurement = mean([cells[key].se ** 2 for key in value])
    seed_shared = max((mean_square_seed - mean_square_residual) / count_arms, 0.0)
    interaction = max(mean_square_residual - measurement, 0.0)

    def f_test(mean_square: float, freedom: int) -> float | None:
        if mean_square_residual <= 0.0:
            return None
        return float(stats.f.sf(mean_square / mean_square_residual, freedom, freedom_residual))

    interaction_p = (
        float(stats.chi2.sf(sum_residual / measurement, freedom_residual))
        if measurement > 0.0
        else None
    )
    shared_share = (
        seed_shared / (seed_shared + interaction) if seed_shared + interaction > 0.0 else None
    )
    return dict(
        seeds=complete,
        grand_mean=grand,
        arm_effects={arm: arm_means[arm] - grand for arm in arms},
        seed_effects={seed: seed_means[seed] - grand for seed in complete},
        residuals={f"{arm}/seed{seed}": residual[arm, seed] for arm, seed in residual},
        table=[
            dict(source="arm", sum_of_squares=sum_arm, freedom=freedom_arm),
            dict(source="seed", sum_of_squares=sum_seed, freedom=freedom_seed),
            dict(source="residual", sum_of_squares=sum_residual, freedom=freedom_residual),
        ],
        mean_squares=dict(
            arm=mean_square_arm, seed=mean_square_seed, residual=mean_square_residual
        ),
        arm_p=f_test(mean_square_arm, freedom_arm),
        seed_p=f_test(mean_square_seed, freedom_seed),
        variance=dict(
            seed_shared=seed_shared,
            interaction=interaction,
            measurement=measurement,
            residual=mean_square_residual,
        ),
        interaction_p=interaction_p,
        shared_share=shared_share,
    )


def analyse(spec: Spec, rows: list[dict], screened_arms: int | None = None) -> dict:
    """The primary comparison's and every rating size's analysis (module docstring);
    `screened_arms` the manifest's count of arms the screen specs screened."""
    arms = [arm.name for arm in spec.arms]
    seeds = list(spec.seeds)
    found = tables(spec, rows)
    primary = spec.primary
    result = dict(
        experiment=spec.name,
        stage=spec.stage,
        baseline=spec.baseline,
        screened_arms=screened_arms,
        primary={
            **dataclasses.asdict(primary),
            **paired_difference(found.get(primary.size, {}), primary.arm, spec.baseline, seeds),
        },
        sizes={},
    )
    for size, cells in sorted(found.items()):
        result["sizes"][size] = dict(
            table={
                f"{arm}/seed{seed}": dataclasses.asdict(cell) for (arm, seed), cell in cells.items()
            },
            missing=[
                f"{arm}/seed{seed}" for arm in arms for seed in seeds if (arm, seed) not in cells
            ],
            arms=[arm_summary(cells, arm, seeds) for arm in arms],
            differences=[
                paired_difference(cells, arm, spec.baseline, seeds)
                for arm in arms
                if arm != spec.baseline
            ],
            two_way=two_way(cells, arms, seeds),
        )
    return result


def number(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def interval_text(item: dict) -> str:
    if "interval" not in item:
        return "-"
    low, high = item["interval"]
    return f"[{low:.1f}, {high:.1f}]"


def report(spec: Spec, result: dict) -> str:
    """The analysis as text."""
    lines = []
    if spec.stage == "screen":
        lines.append(
            "SCREEN STAGE: exploratory, single-seed screening; not for reporting (confirm on "
            "fresh seeds)."
        )
    else:
        lines.append("CONFIRM STAGE: the data to report.")
    lines.append(f"experiment {spec.name}; baseline {spec.baseline}; {LEVEL:.0%} intervals")
    if spec.stage == "confirm":
        screened = result.get("screened_arms")
        lines.append(
            "screened arms (the screen specs' arms the confirmed ones were chosen from): "
            + ("not recorded" if screened is None else str(screened))
        )
    primary = result["primary"]
    lines.append("")
    lines.append(
        f"PRIMARY: {primary['arm']} - {primary['baseline']} at {primary['size']}v"
        f"{primary['size']} ({primary['measure']}): {number(primary.get('difference'))} "
        f"{interval_text(primary)} over {primary['seeds']} seeds"
        + (f"  ({primary['note']})" if "note" in primary else "")
    )
    lines.append("")
    lines.append(
        "SECONDARY (everything below): unadjusted for multiplicity; exploratory beside the "
        "primary comparison."
    )
    seeds = list(spec.seeds)
    for size, entry in result["sizes"].items():
        lines.append("")
        lines.append(f"== {size}v{size} (secondary) ==")
        header = "arm".ljust(16) + "".join(f"seed{seed}".rjust(16) for seed in seeds)
        lines.append(header)
        for arm in spec.arms:
            row = arm.name.ljust(16)
            for seed in seeds:
                cell = entry["table"].get(f"{arm.name}/seed{seed}")
                text = "-" if cell is None else f"{cell['rating']:.1f}+-{cell['se']:.1f}"
                row += text.rjust(16)
            lines.append(row)
        if entry["missing"]:
            lines.append(f"missing: {', '.join(entry['missing'])}")
        lines.append("")
        lines.append(
            "arm              seeds    mean   interval            seed sd  less meas.  meas. sd"
        )
        for item in entry["arms"]:
            lines.append(
                f"{item['arm']:<16} {item['seeds']:5d} {number(item.get('mean')):>7}   "
                f"{interval_text(item):<18} {number(item.get('seed_sd')):>8} "
                f"{number(item.get('seed_sd_less_measurement')):>11} "
                f"{number(item.get('measurement_sd')):>9}"
                + (f"  ({item['note']})" if "note" in item else "")
            )
        if entry["differences"]:
            lines.append("")
            lines.append(
                "paired difference (arm - baseline)  seeds    mean   interval            "
                "se (paired / unpaired)"
            )
            for item in entry["differences"]:
                name = f"{item['arm']} - {item['baseline']}"
                lines.append(
                    f"{name:<35} {item['seeds']:5d} {number(item.get('difference')):>7}   "
                    f"{interval_text(item):<18} {number(item.get('standard_error'))} / "
                    f"{number(item.get('unpaired_standard_error'))}"
                    + (f"  ({item['note']})" if "note" in item else "")
                )
        decomposition = entry["two_way"]
        lines.append("")
        if "table" not in decomposition:
            lines.append(
                "arm-by-seed interaction: needs 2 arms and 2 seeds every arm has "
                f"(complete seeds: {decomposition['seeds']})"
            )
            continue
        lines.append(f"arm-by-seed (complete seeds {decomposition['seeds']}):")
        lines.append("  source       SS        df   MS")
        for row in decomposition["table"]:
            mean_square = decomposition["mean_squares"][row["source"]]
            lines.append(
                f"  {row['source']:<9} {row['sum_of_squares']:10.1f} {row['freedom']:4d} "
                f"{mean_square:10.1f}"
            )
        variance = decomposition["variance"]
        lines.append(
            f"  arm effect p {number(decomposition['arm_p'], 3)}; seed effect p "
            f"{number(decomposition['seed_p'], 3)}"
        )
        lines.append(
            "  sd: shared seed offset "
            f"{math.sqrt(variance['seed_shared']):.1f}, interaction "
            f"{math.sqrt(variance['interaction']):.1f}, measurement "
            f"{math.sqrt(variance['measurement']):.1f} (residual "
            f"{math.sqrt(variance['residual']):.1f})"
        )
        lines.append(
            f"  interaction test (residual vs measurement, chi^2) p "
            f"{number(decomposition['interaction_p'], 3)}; share of seed variance shared "
            f"across arms {number(decomposition['shared_share'], 2)}"
        )
        lines.append(
            "  seed effects: "
            + ", ".join(
                f"seed{seed} {effect:+.1f}"
                for seed, effect in decomposition["seed_effects"].items()
            )
        )
    return "\n".join(lines)
