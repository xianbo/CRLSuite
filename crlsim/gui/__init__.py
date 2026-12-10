from importlib import import_module
from typing import Any

__all__ = [
    "BG",
    "BLUE",
    "INK",
    "MUTED",
    "PANEL",
    "RED",
    "_draw_report_tables",
    "_focus_sort_key",
    "_report_number",
    "_report_parameter_tables",
    "configure_style",
    "draw_schematic_axis",
    "insert_focus_crossings",
    "merge_schematic_envelope",
    "schematic_label_positions",
]

_EXPORT_MODULES = {
    "BG": "theme",
    "BLUE": "theme",
    "INK": "theme",
    "MUTED": "theme",
    "PANEL": "theme",
    "RED": "theme",
    "configure_style": "theme",
    "draw_schematic_axis": "schematic",
    "_draw_report_tables": "report",
    "_focus_sort_key": "report",
    "_report_number": "report",
    "_report_parameter_tables": "report",
    "insert_focus_crossings": "schematic",
    "merge_schematic_envelope": "schematic",
    "schematic_label_positions": "schematic",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value
