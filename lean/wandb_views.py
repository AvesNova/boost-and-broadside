"""W&B views of lean.train's runs (queue item 22; v2's src/bnb/runtime/dashboards.py, rebuilt for
lean's metric names): one workspace per stage (BC, RL) in the project (lean.wandb_log.PROJECT),
sections per group (losses, critic, policy, teacher, heads, optimiser, gradients,
representation, league, game, throughput), every panel against environment steps.

    python -m lean.wandb_views                          # build both views offline, print them
    python -m lean.wandb_views --stage rl --save --entity ENTITY        # create the RL view
    python -m lean.wandb_views --stage rl --save --url URL              # update a saved view

Building needs the `wandb-workspaces` package (installed) and no network; `--save` writes to
the W&B server (a new view, or with `--url` the existing view's sections replaced). A panel
with `*` in a pattern plots every series its regular expression matches; the others plot
their series by name. The panels' names are checked against the metrics a short CPU run
logs (lean/learn/tests/test_wandb_views.py).
"""

import argparse
import dataclasses
import re

from lean.learn import diagnostics
from lean.learn.config import LearnConfig
from lean.model.geometry import PAIR_COLUMNS
from lean.model.policy import NEXT_STATE_COLUMNS
from lean.wandb_log import PROJECT, STEP

STAGES = ("bc", "rl")
UNITS = {
    "along": "m",
    "across": "m",
    "heading": "mrad",
    "speed": "mps",
    "energy": "store",
}
PAIR_UNITS = {name: unit for name, (unit, _) in diagnostics.PAIR_UNITS.items()}


@dataclasses.dataclass(frozen=True)
class Panel:
    """A title, the series patterns it plots (`*` any text) and the stages that show it."""

    title: str
    series: tuple[str, ...]
    stages: tuple[str, ...] = STAGES


@dataclasses.dataclass(frozen=True)
class Section:
    name: str
    panels: tuple[Panel, ...]
    open: bool = True


def panel(title: str, *series: str) -> Panel:
    return Panel(title, series)


def rl(title: str, *series: str) -> Panel:
    return Panel(title, series, ("rl",))


def bc(title: str, *series: str) -> Panel:
    return Panel(title, series, ("bc",))


LEVELS = tuple(LearnConfig().level_names)
NEXT_STATE = tuple(column.name for column in NEXT_STATE_COLUMNS)
PAIRS = tuple(column.name for column in PAIR_COLUMNS)

SECTIONS = (
    Section(
        "Is it winning?",
        (
            panel("win rate vs the scripted agent", "scripted_win_rate"),
            rl("win rate per league member", "league/win_rate/*"),
            panel(
                "hits per shot (live, opponents)",
                "game/hits_per_shot",
                "game/opponent/hits_per_shot",
            ),
            bc("teacher agreement", "bc/agreement/fire", "bc/agreement/flight"),
            panel("tail-chase share of hits", "game/tail_share", "game/opponent/tail_share"),
        ),
    ),
    Section(
        "Losses",
        (
            panel("loss", "loss"),
            rl("surrogate", "surrogate"),
            panel("teacher cross-entropy (bc) and teacher weight", "bc", "teacher_weight"),
            panel("value (nats per level)", *(f"critic/value_loss/{level}" for level in LEVELS)),
            panel("entropy", "entropy"),
            panel(
                "next-state (nats per column)", *(f"heads/next_state/{name}" for name in NEXT_STATE)
            ),
            panel("hit", "hit"),
            panel(
                "incoming hit and damage (nats per observed row), base rate",
                "incoming",
                "damage",
                "heads/incoming/base_rate_nats",
            ),
            panel("pair (nats per target)", *(f"heads/pair/{name}" for name in PAIRS)),
            panel("geometry heads", "pair", "field", "edge"),
        ),
    ),
    Section(
        "Critic",
        (
            panel("explained variance (values at collection)", "critic/explained_variance/*"),
            panel("calibration error", "critic/calibration_error/*"),
            panel("value bias", "critic/value_bias/*"),
            panel("return mean", "critic/return_mean/*"),
            panel("return std", "critic/return_std/*"),
            panel("advantage scale", "advantage_std", "critic/advantage_mean_absolute"),
            panel("advantage shares", "advantage_share_*"),
            panel("support: clamped share", "range_clamped_*"),
            panel("support: bins in use", "range_bins_*"),
        ),
    ),
    Section(
        "Critic calibration by bin",
        tuple(
            panel(
                f"{level}: predicted and realised per bin",
                f"critic/calibration/{level}/predicted_*",
                f"critic/calibration/{level}/realised_*",
            )
            for level in LEVELS
        )
        + tuple(
            panel(f"{level}: rows per bin", f"critic/calibration/{level}/share_*")
            for level in LEVELS
        ),
        open=False,
    ),
    Section(
        "Policy",
        (
            panel("entropy by factor", "policy/entropy/flight", "policy/entropy/fire"),
            panel("entropy fraction (of ln 42)", "entropy_fraction"),
            panel(
                "fire probability and sampled fire rate",
                "policy/fire_probability",
                "policy/fire_rate",
            ),
            panel("stick usage", "policy/usage/stick/*"),
            panel("power usage", "policy/usage/power/*"),
            panel(
                "approximate KL (and before the first step)", "approximate_kl", "policy/kl_first"
            ),
            panel("approximate KL per epoch", "approximate_kl_epoch_*"),
            panel("clip fraction, far-ratio share", "clip_fraction", "policy/far_ratio_share"),
            panel("mean |log ratio|", "policy/log_ratio_mean_absolute"),
        ),
    ),
    Section(
        "Teacher",
        (
            panel("bc_kl (joint)", "bc_kl"),
            panel("bc KL by factor", "bc/kl/flight", "bc/kl/fire"),
            panel("agreement", "bc/agreement/fire", "bc/agreement/flight"),
            panel("fire probability: teacher, student", "bc/fire_probability/*"),
            rl("teacher weight", "teacher_weight"),
        ),
    ),
    Section(
        "Heads in game units",
        (
            panel("hit: predicted vs realised", "heads/hit/*"),
            panel("hit-labelled share", "hit_labelled"),
            panel(
                "incoming hit: predicted vs realised",
                "heads/incoming/predicted_*",
                "heads/incoming/realised_*",
            ),
            panel(
                "damage (points): error, mean baseline",
                "heads/damage/error/damage_points",
                "heads/damage/baseline/damage_points",
            ),
        )
        + tuple(
            panel(
                f"next-state {name} ({UNITS[name]}): error, zero-change baseline",
                f"heads/next_state/error/{name}_{UNITS[name]}",
                f"heads/next_state/baseline/{name}_{UNITS[name]}",
            )
            for name in NEXT_STATE
        )
        + tuple(
            panel(
                f"pair {name} ({PAIR_UNITS[name]}): error, baseline; near, far",
                f"heads/pair/error/{name}_{PAIR_UNITS[name]}",
                f"heads/pair/baseline/{name}_{PAIR_UNITS[name]}",
                f"heads/pair/error/near/{name}_{PAIR_UNITS[name]}",
                f"heads/pair/baseline/near/{name}_{PAIR_UNITS[name]}",
                f"heads/pair/error/far/{name}_{PAIR_UNITS[name]}",
                f"heads/pair/baseline/far/{name}_{PAIR_UNITS[name]}",
            )
            for name in PAIRS
        )
        + (
            panel(
                "gun error near the nose (mrad): error, baseline",
                "heads/pair/error/nose/gun_error_mrad",
                "heads/pair/baseline/nose/gun_error_mrad",
            ),
            panel(
                "field edge (m): error, baseline; near, far, inside",
                "heads/field/error/field_edge_m",
                "heads/field/baseline/field_edge_m",
                "heads/field/error/near/field_edge_m",
                "heads/field/baseline/near/field_edge_m",
                "heads/field/error/far/field_edge_m",
                "heads/field/baseline/far/field_edge_m",
                "heads/field/error/inside/field_edge_m",
                "heads/field/baseline/inside/field_edge_m",
            ),
            panel(
                "map edge (m): error, baseline",
                "heads/edge/error/map_edge_m",
                "heads/edge/baseline/map_edge_m",
            ),
        ),
    ),
    Section(
        "Optimiser",
        (
            panel(
                "gradient norm before the clip (mean, max)",
                "gradient_norm",
                "optimiser/gradient_norm_max",
            ),
            panel("clip binding share", "optimiser/clip_share"),
            panel("skipped steps", "skipped_steps"),
            panel("learning rate", "learning_rate"),
            panel("update ratio per module", "optimiser/update_ratio/*"),
            panel("parameter norm per module", "optimiser/parameter_norm/*"),
        ),
    ),
    Section(
        "Gradients (diagnostic)",
        (
            panel("trunk shares", "gradient/share/trunk/*"),
            panel("trunk norms", "gradient/norm/trunk/*"),
            panel("coherent fraction", "gradient/coherent_fraction/*"),
            panel("actor share", "gradient/actor_share"),
            panel("trunk cosines", "gradient/cosine/trunk/*"),
        ),
        open=False,
    ),
    Section(
        "Representation",
        (
            panel("effective rank", "representation/effective_rank/*"),
            panel("dormant share", "representation/dormant_share/*"),
            panel("activation RMS", "representation/activation_rms/*"),
        ),
    ),
    Section(
        "League",
        (
            rl("target share (PFSP)", "league/target_share/*"),
            rl("dealt share", "league/dealt_share/*"),
            rl("games (decayed tally)", "league/games/*"),
            rl("slots held per member", "league/slots/*"),
            rl("slots by kind", "league_slots/*"),
            rl("dealt against target (total variation)", "league/share_distance"),
            rl("closing, draining, unhoused", "closing", "draining", "unhoused"),
            rl("sampling entropy", "league/sampling_entropy"),
            rl("scripted share of games dealt", "scripted_dealt"),
        ),
    ),
    Section(
        "Training games",
        (
            panel(
                "shots per ship-minute",
                "game/shots_per_ship_minute",
                "game/opponent/shots_per_ship_minute",
            ),
            panel(
                "bullet hits per ship-minute",
                "game/bullet_hits_per_ship_minute",
                "game/opponent/bullet_hits_per_ship_minute",
            ),
            panel(
                "collision hits per ship-minute",
                "game/collision_hits_per_ship_minute",
                "game/opponent/collision_hits_per_ship_minute",
            ),
            panel(
                "deaths per ship-minute",
                "game/deaths_per_ship_minute",
                "game/opponent/deaths_per_ship_minute",
            ),
            panel("death causes (live)", "game/death_cause/*"),
            panel(
                "friendly damage share",
                "game/friendly_damage_share",
                "game/opponent/friendly_damage_share",
            ),
            panel("game length (s)", "game/length_seconds/*"),
            panel("draw share", "game/draw_share/*"),
            panel("games ended", "game/games_ended/*"),
        ),
    ),
    Section(
        "Throughput",
        (
            panel("steps per second", "steps_per_second"),
            panel(
                "time split (s)",
                "perf/update_seconds",
                "perf/collect_seconds",
                "perf/learn_seconds",
            ),
            panel("diagnostics pass (s)", "perf/diagnostics_seconds"),
            panel("peak memory (GiB)", "peak_allocated_gib", "perf/peak_allocated_update_gib"),
            panel("GPU temperature (C)", "perf/gpu_temperature_c"),
            panel("GPU clock (MHz), power (W)", "perf/gpu_clock_mhz", "perf/gpu_power_w"),
        ),
    ),
)


def regex(series: tuple[str, ...]) -> str:
    """One regular expression for a panel's patterns."""
    return "|".join(
        "^" + ".*".join(re.escape(part) for part in pattern.split("*")) + "$" for pattern in series
    )


def sections_for(stage: str) -> tuple[Section, ...]:
    """The sections as `stage`'s view shows them: its panels only, no section left empty."""
    if stage not in STAGES:
        raise ValueError(f"stage {stage!r} is not one of {STAGES}")
    out = []
    for section in SECTIONS:
        panels = tuple(item for item in section.panels if stage in item.stages)
        if panels:
            out.append(dataclasses.replace(section, panels=panels))
    return tuple(out)


def workspace_sections(stage: str):
    """wandb-workspaces' Sections of `stage`'s view (built locally, nothing sent)."""
    import wandb_workspaces.reports.v2 as reports
    import wandb_workspaces.workspaces as workspaces

    built = []
    for section in sections_for(stage):
        plots = []
        for item in section.panels:
            if all("*" not in pattern for pattern in item.series):
                plots.append(reports.LinePlot(title=item.title, x=STEP, y=list(item.series)))
            else:
                plots.append(
                    reports.LinePlot(title=item.title, x=STEP, metric_regex=regex(item.series))
                )
        built.append(workspaces.Section(name=section.name, panels=plots, is_open=section.open))
    return built


def workspace(stage: str, entity: str, project: str = PROJECT, name: str | None = None):
    """The stage's W&B workspace (unsaved)."""
    import wandb_workspaces.workspaces as workspaces

    return workspaces.Workspace(
        entity=entity,
        project=project,
        name=name or f"lean {stage}",
        sections=workspace_sections(stage),
        settings=workspaces.WorkspaceSettings(x_axis=STEP),
    )


def save(stage: str, entity: str | None, project: str, url: str | None, name: str | None) -> str:
    """Write the stage's view to the W&B server: a new one, or `url`'s sections replaced.
    Returns its link."""
    import wandb_workspaces.workspaces as workspaces

    if url is not None:
        view = workspaces.Workspace.from_url(url)
        view.sections = workspace_sections(stage)
        view.settings = workspaces.WorkspaceSettings(x_axis=STEP)
        if name is not None:
            view.name = name
    else:
        if entity is None:
            raise ValueError("--save without --url needs --entity")
        view = workspace(stage, entity, project, name)
    view.save()
    return view.url


def describe(stage: str) -> str:
    """The view as text: sections, panels and their series."""
    lines = [f"lean {stage} view, x-axis {STEP}"]
    for section in sections_for(stage):
        lines.append(f"  [{'open' if section.open else 'collapsed'}] {section.name}")
        for item in section.panels:
            lines.append(f"    {item.title}: {', '.join(item.series)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=STAGES + ("both",), default="both")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--name", default=None, help="the view's name (default 'lean <stage>')")
    parser.add_argument("--url", default=None, help="update this saved view (one stage)")
    parser.add_argument("--save", action="store_true", help="write to the W&B server")
    arguments = parser.parse_args()
    stages = STAGES if arguments.stage == "both" else (arguments.stage,)
    if arguments.url is not None and len(stages) != 1:
        parser.error("--url updates one view: give --stage")
    for stage in stages:
        workspace(stage, arguments.entity or "offline", arguments.project, arguments.name)
        print(describe(stage), flush=True)
        if arguments.save:
            link = save(stage, arguments.entity, arguments.project, arguments.url, arguments.name)
            print(f"saved {stage} view: {link}", flush=True)


if __name__ == "__main__":
    main()
