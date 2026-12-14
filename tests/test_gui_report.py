from types import SimpleNamespace

import matplotlib.pyplot as plt

from crlsim import app
from crlsim.app import CRLSuiteApp
from crlsim.gui import theme
from crlsim.gui.report import (
    _draw_report_tables,
    _focus_sort_key,
    _report_number,
    _report_parameter_tables,
    build_report_figure,
)


def test_report_helpers_are_direct_compatibility_aliases():
    assert CRLSuiteApp._report_number is _report_number
    assert CRLSuiteApp._focus_sort_key is _focus_sort_key
    assert CRLSuiteApp._report_parameter_tables is _report_parameter_tables
    assert CRLSuiteApp._draw_report_tables is _draw_report_tables


def test_theme_constants_are_reexported_from_app():
    for name in ("BG", "PANEL", "INK", "MUTED", "BLUE", "RED"):
        assert getattr(app, name) is getattr(theme, name)


def test_focus_sort_key_is_safe_for_unexpected_labels():
    names = ["Other", "CRL10", "CRL2", "CRL1+CRL3"]
    assert sorted(names, key=CRLSuiteApp._focus_sort_key) == [
        "CRL1+CRL3",
        "CRL2",
        "CRL10",
        "Other",
    ]


def test_report_tables_fit_many_rows():
    figure, axis = plt.subplots()
    rows = [[str(index)] for index in range(100)]
    CRLSuiteApp._draw_report_tables(axis, [("Large", ["Value"], rows)])
    table = axis.tables[0]
    assert min(cell.get_y() for cell in table.get_celld().values()) >= 0
    plt.close(figure)


def test_report_parameter_tables_are_pure():
    data = {
        "mode": "1D",
        "energy": 12.0,
        "source_z": 0.0,
        "spatial_kind": "point",
        "size_x": 0.0,
        "divergence_kind": "collimated",
        "div_x": 0.0,
        "stacks": [
            {
                "location": 2.0,
                "enabled": True,
                "axis": "x",
                "material": "Be",
                "shape": "parabolic",
                "count": 1.0,
                "radius": 0.05,
                "aperture": 0.5,
                "apex": 0.03,
                "pitch": 0.08,
            }
        ],
        "apertures": [],
    }
    original = {**data, "stacks": [dict(data["stacks"][0])]}
    tables = CRLSuiteApp._report_parameter_tables(data)
    assert tables[1][2][0][0] == "CRL1"
    assert data == original


def test_build_report_figure_constructs_schematic_and_tables_without_app_state():
    data = {
        "mode": "1D",
        "engine": "ray",
        "energy": 12.0,
        "source_z": 0.0,
        "spatial_kind": "point",
        "size_x": 0.0,
        "divergence_kind": "collimated",
        "div_x": 0.0,
        "stacks": [
            {
                "location": 1.0,
                "enabled": True,
                "axis": "x",
                "material": "Be",
                "shape": "parabolic",
                "count": 1.0,
                "radius": 0.05,
                "aperture": 0.5,
                "apex": 0.03,
                "pitch": 0.08,
            }
        ],
        "apertures": [],
        "detectors": [{"location": 2.0}],
    }
    result = SimpleNamespace(
        detector_z=2.0,
        stats={"fwhm": 2e-6, "CRL1 focus x": 1.5},
        metadata={},
        focus={},
    )

    figure = build_report_figure(data, [result], ["2.0"], 0, result)

    assert len(figure.axes) == 2
    assert figure.axes[0].get_ylabel() == "X envelope (µm)"
    assert [text.get_text() for text in figure.axes[1].texts] == [
        "Source",
        "CRLs",
        "Results",
        "CRL Focus Positions",
    ]
    result_table = figure.axes[1].tables[2]
    assert result_table[(1, 0)].get_text().get_text() == "Detector 1"
    assert result_table[(1, 2)].get_text().get_text() == "2"
    plt.close(figure)


def test_gui_input_updates_wave_points_to_normalized_value():
    app = CRLSuiteApp()
    try:
        app.vars["wave_points"].set("1000")
        data = app._inputs()
        assert data["wave_points"] == 1024
        assert app.vars["wave_points"].get() == "1024"
    finally:
        app.destroy()


def test_loading_configuration_without_error_keeps_error_unloaded():
    app = CRLSuiteApp()
    try:
        data = app._inputs()
        data["stacks"][0]["error_files"] = []
        data["optics"][0]["error_files"] = []

        app._apply_configuration(data)

        assert app.stack_rows[0]["error_files"].get() == ""
        assert app._inputs()["stacks"][0]["error_files"] == []
    finally:
        app.destroy()
