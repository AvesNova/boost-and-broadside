"""A team's agent as a control: a dropdown (scripted, or a network) and, for a network, its
`net:` spec in a text box. The New match page (on its draft) and the fleets card (on the match
being played) share it."""

from imgui_bundle import imgui

from ...match import SCRIPTED
from .controls import Controls, tooltip
from .text import TEAM_NAMES

NETWORK = "network"  # the dropdown's entry for a `net:` spec
NETWORK_PREFIX = "net:"
AGENT_HINT = "net:CHECKPOINT[:live|ema|uniform]"
SPEC_HELP = "net:CHECKPOINT[:live|ema|uniform][:nearest=ALLIES,ENEMIES]"


def agent_kind(spec: str) -> str:
    """The agent dropdown's entry for a spec: scripted, or a network."""
    return SCRIPTED if spec == SCRIPTED else NETWORK


def agent_of_kind(kind: str, spec: str) -> str:
    """The spec after the dropdown chose `kind`: scripted, or the network spec typed so far
    (its prefix alone to begin with)."""
    if kind == SCRIPTED:
        return SCRIPTED
    return spec if spec.startswith(NETWORK_PREFIX) else NETWORK_PREFIX


def agent_control(
    controls: Controls,
    name: str,
    team: int,
    spec: str,
    width: float,
    preview: str | None = None,
    inline: bool = True,
) -> tuple[str, bool]:
    """A team's agent control: the dropdown, `width` pixels wide (showing `preview`, or the
    spec's kind), and for a network the spec's text box (`inline`: on the dropdown's line;
    otherwise on the next). Recorded as `name`, `name/<kind>` and `name/spec`. Returns the
    spec after this frame's input, and whether the player entered it: chose scripted, or
    pressed Enter in the text box."""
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
        imgui.set_next_item_width(-1.0)
        pressed, spec = imgui.input_text_with_hint(
            f"##{name} spec", AGENT_HINT, spec, imgui.InputTextFlags_.enter_returns_true
        )
        entered = entered or pressed
        controls.record(f"{name}/spec")
        tooltip(SPEC_HELP)
    return spec, entered
