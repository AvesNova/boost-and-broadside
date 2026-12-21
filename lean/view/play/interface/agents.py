"""A team's agent as a control: a dropdown (scripted, or a network) and, for a network, its
`net:` spec in a text box, beside it a dropdown of the local runs to pick the spec from
(`LocalRuns`: each run's latest checkpoint), and the temperature it samples its actions at
(`temperature_control`; a scripted side has none). The New match page (on its draft) and the
fleets card (on the match being played) share it."""

import pathlib

from imgui_bundle import imgui

from ... import runs
from ...match import OWN_TEMPERATURE, SCRIPTED, TEMPERATURE_RANGE
from .controls import Controls, tooltip
from .text import TEAM_NAMES

NETWORK = "network"  # the dropdown's entry for a `net:` spec
NETWORK_PREFIX = "net:"
AGENT_HINT = "net:CHECKPOINT[:live|ema|uniform]"
SPEC_HELP = "net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES]"
# The slider writes this many decimals and its value is rounded to them (ImGui rounds a
# dragged value to what it writes, in single precision; `temperature_control` rounds that
# again as a Python float), so the policy's own temperature is reached exactly.
TEMPERATURE_DECIMALS = 2
TEMPERATURE_FORMAT = f"temperature %.{TEMPERATURE_DECIMALS}f"
TEMPERATURE_HELP = (
    f"Sampling temperature: {OWN_TEMPERATURE:g} samples the network's own distribution, "
    f"{TEMPERATURE_RANGE[0]:g} takes its most likely action, higher is more random. "
    "Ctrl+click to type a value. The Policy readout shows the network's own distribution, "
    "before the temperature."
)


RUNS_HELP = "Pick a network from the local runs: each run's latest checkpoint, newest first"


class LocalRuns:
    """The local runs as a runs dropdown last listed them (`lean.view.runs.local_runs` of
    `directory`): listed again each time one opens, since a run trains on while the window
    is open."""

    def __init__(self, directory: pathlib.Path | str | None = None) -> None:
        self.directory = pathlib.Path(runs.DIRECTORY if directory is None else directory)
        self.listed: list[runs.Run] = []

    def refresh(self) -> list[runs.Run]:
        """List the directory's runs again."""
        self.listed = runs.local_runs(self.directory)
        return self.listed


def agent_kind(spec: str) -> str:
    """The agent dropdown's entry for a spec: scripted, or a network."""
    return SCRIPTED if spec == SCRIPTED else NETWORK


def agent_of_kind(kind: str, spec: str) -> str:
    """The spec after the dropdown chose `kind`: scripted, or the network spec typed so far
    (its prefix alone to begin with)."""
    if kind == SCRIPTED:
        return SCRIPTED
    return spec if spec.startswith(NETWORK_PREFIX) else NETWORK_PREFIX


def runs_dropdown(controls: Controls, name: str, local: LocalRuns) -> str | None:
    """The local runs as an arrow-only dropdown, recorded as `name/runs` and, while open, a
    row per run as `name/runs/<run>` (its checkpoint in the row's tooltip). The runs are
    listed when it opens; with none it says where it looked. Returns the spec of the run
    chosen this frame, or None."""
    chosen = None
    opened = imgui.begin_combo(f"##{name} runs", "", imgui.ComboFlags_.no_preview)
    controls.record(f"{name}/runs")
    tooltip(RUNS_HELP)
    if opened:
        if imgui.is_window_appearing():
            local.refresh()
        if not local.listed:
            imgui.text_disabled(f"no runs under {local.directory}")
        for run in local.listed:
            if imgui.selectable(run.name, False)[0]:
                chosen = run.spec
            controls.record(f"{name}/runs/{run.name}")
            tooltip(str(run.checkpoint))
        imgui.end_combo()
    return chosen


def agent_control(
    controls: Controls,
    name: str,
    team: int,
    spec: str,
    width: float,
    local: LocalRuns,
    preview: str | None = None,
    inline: bool = True,
) -> tuple[str, bool]:
    """A team's agent control: the dropdown, `width` pixels wide (showing `preview`, or the
    spec's kind), and for a network the spec's text box (`inline`: on the dropdown's line;
    otherwise on the next) with the runs dropdown at its right (`runs_dropdown` of `local`).
    Recorded as `name`, `name/<kind>`, `name/spec` and `name/runs`. Returns the spec after
    this frame's input, and whether the player entered it: chose scripted, pressed Enter in
    the text box, or chose a run."""
    kind = agent_kind(spec)
    entered = False
    imgui.set_next_item_width(width)
    opened = imgui.begin_combo(f"##{name}", kind if preview is None else preview)
    controls.record(name)
    tooltip(f"Who plays {TEAM_NAMES[team]}: the scripted agent, or a trained network")
    if opened:
        for choice in (SCRIPTED, NETWORK):
            if imgui.selectable(choice, choice == kind)[0]:
                entered = choice == SCRIPTED and kind != SCRIPTED
                spec = agent_of_kind(choice, spec)
            controls.record(f"{name}/{choice}")
        imgui.end_combo()
    if kind == NETWORK:
        if inline:
            imgui.same_line()
        arrow = imgui.get_frame_height() + imgui.get_style().item_inner_spacing.x
        imgui.set_next_item_width(-arrow)
        pressed, spec = imgui.input_text_with_hint(
            f"##{name} spec", AGENT_HINT, spec, imgui.InputTextFlags_.enter_returns_true
        )
        entered = entered or pressed
        controls.record(f"{name}/spec")
        tooltip(SPEC_HELP)
        imgui.same_line(0.0, imgui.get_style().item_inner_spacing.x)
        picked = runs_dropdown(controls, name, local)
        if picked is not None:
            spec, entered = picked, True
    return spec, entered


def temperature_control(
    controls: Controls, name: str, value: float, width: float
) -> tuple[float, bool]:
    """A network side's sampling temperature as a slider over `TEMPERATURE_RANGE`, `width`
    pixels wide (-1: the rest of the line), recorded as `name/temperature`. Returns the value
    after this frame's input, rounded to the decimals the slider writes, and whether the
    player let go of the slider after changing it (a click, the end of a drag, a typed value
    entered)."""
    low, high = TEMPERATURE_RANGE
    imgui.set_next_item_width(width)
    _, value = imgui.slider_float(
        f"##{name} temperature",
        value,
        low,
        high,
        TEMPERATURE_FORMAT,
        imgui.SliderFlags_.always_clamp,
    )
    released = imgui.is_item_deactivated_after_edit()
    controls.record(f"{name}/temperature")
    tooltip(TEMPERATURE_HELP)
    return round(value, TEMPERATURE_DECIMALS), released
