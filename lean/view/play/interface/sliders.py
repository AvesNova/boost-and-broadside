"""Rows of numbers: a label, a slider and a number box, in a table whose columns line up
(the Ships panel's rows, `play.ships_panel`). Pure ImGui: nothing here knows what a row sets.

A row's label is cut to its column and its tooltip has the full text. The slider of a row
marked `log` is logarithmic, so a value sits mid-slider whatever its scale; the number box
takes any typed value, applied on Enter or when the box loses focus. Numbers show with 4
significant digits.
"""

import math

from imgui_bundle import imgui

from .controls import Controls, tooltip

LABEL_WIDTH = 150.0  # the label column, pixels at interface scale 1, like every size here
BOX_WIDTH = 72.0  # the number box beside each slider
UNIT_WIDTH = 46.0  # the unit after the box
DIM = imgui.ImVec4(0.55, 0.55, 0.55, 1.0)
ENTER = imgui.InputTextFlags_.enter_returns_true


def number_format(value: float) -> str:
    """The printf format of a number in a row: 4 significant digits, written out in full
    from 10000 up and not with an exponent."""
    return "%.0f" if abs(value) >= 1e4 else "%.4g"


def short(value: float) -> str:
    """The number as a row writes it (`number_format`)."""
    return number_format(value) % value


def fit(text: str, width: float) -> str:
    """The text, cut short with "..." if it is wider than `width` pixels."""
    if imgui.calc_text_size(text).x <= width:
        return text
    while text and imgui.calc_text_size(text + "...").x > width:
        text = text[:-1]
    return text.rstrip() + "..."


def begin_rows(name: str, scale: float) -> bool:
    """A table of rows: the label, the slider, the number box and the unit."""
    if not imgui.begin_table(name, 4, imgui.TableFlags_.sizing_fixed_fit):
        return False
    fixed, stretch = imgui.TableColumnFlags_.width_fixed, imgui.TableColumnFlags_.width_stretch
    imgui.table_setup_column("label", fixed, LABEL_WIDTH * scale)
    imgui.table_setup_column("slider", stretch)
    imgui.table_setup_column("box", fixed, BOX_WIDTH * scale)
    imgui.table_setup_column("unit", fixed, UNIT_WIDTH * scale)
    return True


def row_label(label: str, help: str) -> None:
    """A row's label, cut to its column; its tooltip is `help`."""
    imgui.table_next_row()
    imgui.table_next_column()
    imgui.align_text_to_frame_padding()
    imgui.text(fit(label, imgui.get_content_region_avail().x))
    tooltip(help)


def row_unit(unit: str, help: str) -> None:
    """A row's last column: its unit, dim."""
    imgui.table_next_column()
    imgui.align_text_to_frame_padding()
    imgui.text_colored(DIM, fit(unit, imgui.get_content_region_avail().x))
    tooltip(help)


def to_log_axis(value: float, low: float) -> float:
    """A value's place on a logarithmic slider whose ends share `low`'s sign: the log of its
    magnitude, negated for negative values so the slider still runs from low to high."""
    sign = math.copysign(1.0, low)
    return sign * math.log(abs(value))


def from_log_axis(position: float, low: float) -> float:
    """The value at a place on that slider (`to_log_axis`'s inverse)."""
    sign = math.copysign(1.0, low)
    return sign * math.exp(sign * position)


def log_axis(low: float, high: float) -> tuple[float, float]:
    """The slider's ends on that axis, in order (low and high of one sign)."""
    return tuple(sorted((to_log_axis(low, low), to_log_axis(high, low))))


def number(
    controls: Controls,
    name: str,
    label: str,
    value: float,
    low: float,
    high: float,
    log: bool = False,
    help: str = "",
    unit: str = "",
) -> tuple[bool, float]:
    """One row: the label, a slider from `low` to `high` (logarithmic with `log`, when both
    ends have one sign), a number box and the unit. Returns (changed, value). The slider is
    recorded as `name`, the box as `name/box`."""
    row_label(label, help)
    imgui.push_id(name)
    imgui.table_next_column()
    imgui.set_next_item_width(-1.0)
    if log and low * high > 0.0:
        # A linear slider over the log of the magnitude: ImGui's own logarithmic slider takes
        # values below the format's precision for zero, and its format here shows nothing.
        start, end = log_axis(low, high)
        position = min(max(to_log_axis(value, low), start), end) if value * low > 0 else start
        slid, position = imgui.slider_float("##slider", position, start, end, " ")
        slider = from_log_axis(position, low)
    else:
        slid, slider = imgui.slider_float("##slider", value, low, high, " ")
    controls.record(name)
    tooltip(help)
    imgui.table_next_column()
    imgui.set_next_item_width(-1.0)
    typed, box = imgui.input_float("##box", value, 0.0, 0.0, number_format(value), ENTER)
    typed = typed or imgui.is_item_deactivated_after_edit()
    controls.record(f"{name}/box")
    tooltip(help)
    imgui.pop_id()
    row_unit(unit, help)
    if typed:
        return True, float(box)
    return slid, float(slider)


def shown(
    label: str, value: float, low: float, high: float, help: str = "", unit: str = ""
) -> None:
    """One row that is read and not set: the label, a disabled slider at the value, the
    value and the unit."""
    row_label(label, help)
    imgui.table_next_column()
    imgui.set_next_item_width(-1.0)
    imgui.begin_disabled()
    imgui.slider_float(f"##shown {label}", min(max(value, low), high), low, high, " ")
    imgui.end_disabled()
    tooltip(help)
    imgui.table_next_column()
    imgui.align_text_to_frame_padding()
    imgui.text_colored(DIM, short(value))
    tooltip(help)
    row_unit(unit, help)
