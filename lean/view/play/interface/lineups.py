"""The lineup row the map form draws: the ship types by rank within a team (GameConfig.lineup:
cycled over a team's ships, the same for both teams)."""

from typing import TYPE_CHECKING

from imgui_bundle import imgui

from lean.game import card, core

from .controls import button, tooltip
from .text import type_label

if TYPE_CHECKING:
    from .interface import Interface

LINEUP_PER_ROW = 4  # lineup dropdowns per row


def default_lineup() -> list[str]:
    """The game's own lineup."""
    return list(core.GameConfig().lineup)


def lineup_row(interface: Interface, name: str, lineup: list[str]) -> bool:
    """A dropdown of the card's types per rank (LINEUP_PER_ROW to a row), + (one more rank,
    of the last one's type), - (drop the last rank; one stays) and Default (the game's own
    lineup). `lineup` changes in place; returns whether it changed. Recorded as
    `<name>/<rank>`, `<name>/<rank>/<type>`, `<name>/add`, `<name>/remove` and
    `<name>/default`."""
    controls = interface.controls
    spacing = 3.0 * interface.session.scale
    before = list(lineup)
    imgui.begin_group()
    width = (imgui.get_content_region_avail().x - (LINEUP_PER_ROW - 1) * spacing) / LINEUP_PER_ROW
    for rank, kind in enumerate(lineup):
        if rank % LINEUP_PER_ROW:
            imgui.same_line(0.0, spacing)
        imgui.set_next_item_width(width)
        opened = imgui.begin_combo(
            f"##{name}{rank}",
            type_label(kind),
            imgui.ComboFlags_.no_arrow_button | imgui.ComboFlags_.height_largest,
        )
        controls.record(f"{name}/{rank}")
        tooltip(f"Rank {rank + 1} of each team: {type_label(kind)}")
        if opened:
            for choice in card.TYPE_NAMES:
                if imgui.selectable(type_label(choice), choice == kind)[0]:
                    lineup[rank] = choice
                controls.record(f"{name}/{rank}/{choice}")
            imgui.end_combo()
    if button(controls, f"{name}/add", f"+##{name}", "One more rank, of the last one's type"):
        lineup.append(lineup[-1])
    imgui.same_line(0.0, spacing)
    imgui.begin_disabled(len(lineup) < 2)
    if button(controls, f"{name}/remove", f"-##{name}", "Drop the last rank"):
        lineup.pop()
    imgui.end_disabled()
    imgui.same_line(0.0, spacing)
    if button(controls, f"{name}/default", f"Default##{name}", "The game's own lineup"):
        lineup[:] = default_lineup()
    imgui.end_group()
    return lineup != before
