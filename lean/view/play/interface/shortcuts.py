"""The keyboard: optional shortcuts for on-screen controls.

Every shortcut names a `Session` method and appears in its control's tooltip; `KEYS` is
the reference the key list (F1) shows. Flying a ship is not ported yet, so there are no
flight keys (C says so).
"""

from imgui_bundle import imgui

# Key, its label, the Session method it calls, what it does.
SHORTCUTS = (
    (imgui.Key.escape, "Esc", "toggle_menu", "open or close the menu (pauses the match)"),
    (imgui.Key.p, "P", "toggle_pause", "pause or play"),
    (imgui.Key.n, "N", "single_step", "one tick, while paused"),
    (imgui.Key.equal, "+", "faster", "faster"),
    (imgui.Key.keypad_add, "+", "faster", "faster"),
    (imgui.Key.minus, "-", "slower", "slower"),
    (imgui.Key.keypad_subtract, "-", "slower", "slower"),
    (imgui.Key.v, "V", "cycle_view", "next view: spectator, team 0, team 1"),
    (imgui.Key.f, "F", "toggle_follow", "follow the selected ship"),
    (imgui.Key.c, "C", "toggle_control", "fly the selected ship (not ported yet)"),
    (imgui.Key.home, "Home", "fit", "fit the arena in the view"),
    (imgui.Key.z, "Z", "toggle_true_size", "ships at their true size, or never too small to see"),
    (imgui.Key.g, "G", "cycle_grid", "dot grid: off, square, triangle, hex"),
    (imgui.Key.o, "O", "cycle_contours", "contours: off, fields, edge, both, all, zones"),
    (imgui.Key.t, "T", "cycle_theme", "next theme"),
    (imgui.Key.e, "E", "toggle_editor", "theme editor"),
    (imgui.Key.f2, "F2", "toggle_tuning", "ship editing (not ported yet)"),
    (imgui.Key.f3, "F3", "toggle_map_panel", "map and mode: the map's settings, new map, restart"),
    (imgui.Key.f4, "F4", "toggle_fps", "frame rate: frames per second and frame time"),
    (imgui.Key.left_arrow, "Left", "step_back", "one tick back, while paused"),
    (imgui.Key.right_arrow, "Right", "single_step", "one tick on, while paused"),
    (imgui.Key.f1, "F1", "toggle_keys", "this list"),
)
LABELS = {method: label for _, label, method, _ in SHORTCUTS}

KEYS = (
    ("click", "select a ship or a field"),
    ("drag / wheel", "pan / zoom"),
) + tuple(
    (label, meaning)
    for index, (_, label, method, meaning) in enumerate(SHORTCUTS)
    if method not in {entry[2] for entry in SHORTCUTS[:index]}
)


def shortcut(method: str) -> str | None:
    """The key label of the shortcut that calls `method`, if any."""
    return LABELS.get(method)
