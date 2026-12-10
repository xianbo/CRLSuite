from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure

from crlsim.app import CRLSuiteApp
from crlsim.gui.schematic import (
    draw_schematic_axis,
    insert_focus_crossings,
    merge_schematic_envelope,
    schematic_label_positions,
)


def _schematic_data():
    return {
        "mode": "1D",
        "engine": "ray",
        "source_z": 0.0,
        "size_x": 0.1,
        "div_x": 0.0,
        "stacks": [
            {
                "location": 1.0,
                "enabled": True,
                "axis": "2D",
                "count": 1,
                "radius": 0.1,
                "aperture": 0.5,
                "aperture_y": 0.5,
            }
        ],
        "apertures": [],
        "detectors": [{"location": 2.0}, {"location": 3.0}],
    }


def test_renderer_collects_detector_artists_only_when_requested():
    figure = Figure()
    live_axis = figure.add_subplot(211)
    report_axis = figure.add_subplot(212)
    artists = []

    draw_schematic_axis(
        _schematic_data(), 1, [], None, live_axis, "x", artists
    )
    draw_schematic_axis(_schematic_data(), 1, [], None, report_axis, "x")

    assert len(artists) == 2
    assert artists[0].get_color() == "#d77a1f"
    assert artists[1].get_color() == "#c43d4b"
    assert [text.get_text() for text in report_axis.texts] == [
        "Source\n0 m",
        "CRL1\n1 m",
        "D1\n2 m",
        "D2\n3 m",
    ]
    assert report_axis.get_xlabel() == "z (m)"
    assert report_axis.get_ylabel() == "X envelope (µm)"


def test_schematic_helpers_are_direct_compatibility_aliases():
    assert CRLSuiteApp._insert_focus_crossings is insert_focus_crossings
    assert CRLSuiteApp._schematic_label_positions is schematic_label_positions


def test_merged_schematic_envelope_delegates_to_pure_helper():
    app = object.__new__(CRLSuiteApp)
    result = SimpleNamespace(
        detector_z=1.0,
        metadata={
            "boundary_z": [0.0, 1.0],
            "boundary_lower_x": [-1.0, -0.5],
            "boundary_upper_x": [1.0, 0.5],
        },
    )
    app.detector_results = [result]
    expected = merge_schematic_envelope(
        result, app.detector_results, "x", {"engine": "ray"}
    )
    actual = app._merged_schematic_envelope(result, "x", {"engine": "ray"})
    for actual_values, expected_values in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(actual_values, expected_values)


def test_focus_crossing_is_inserted_before_next_optic():
    z, lower, upper = CRLSuiteApp._insert_focus_crossings(
        np.array([0.0, 10.0, 20.0]),
        np.array([0.0, -1.0, -1.0]),
        np.array([0.0, 1.0, 1.0]),
        [{"z_m": 10.0, "focus_m": {"x": 15.0}}],
        "x",
        {"stacks": [{"location": 10.0, "enabled": True}], "apertures": []},
    )

    focus_index = int(np.flatnonzero(z == 15.0)[0])
    assert lower[focus_index] == 0.0
    assert upper[focus_index] == 0.0


def test_focus_crossing_is_not_inserted_after_next_optic():
    z, _, _ = CRLSuiteApp._insert_focus_crossings(
        np.array([0.0, 10.0, 12.0, 20.0]),
        np.array([0.0, -1.0, -0.5, -1.0]),
        np.array([0.0, 1.0, 0.5, 1.0]),
        [{"z_m": 10.0, "focus_m": {"x": 15.0}}],
        "x",
        {
            "stacks": [
                {"location": 10.0, "enabled": True},
                {"location": 12.0, "enabled": True},
            ],
            "apertures": [],
        },
    )

    assert 15.0 not in z


def test_wavefront_envelope_merges_detectors_and_starts_at_point_source():
    app = object.__new__(CRLSuiteApp)
    first = SimpleNamespace(
        detector_z=10.0,
        metadata={
            "boundary_z": [0.0, 10.0],
            "boundary_lower_x": [-1.0, -0.1],
            "boundary_upper_x": [1.0, 0.1],
        },
    )
    second = SimpleNamespace(
        detector_z=20.0,
        metadata={
            "boundary_z": [0.0, 20.0],
            "boundary_lower_x": [-1.0, -0.2],
            "boundary_upper_x": [1.0, 0.2],
        },
    )
    app.detector_results = [first, second]

    z, lower, upper = app._merged_schematic_envelope(
        second,
        "x",
        {"engine": "wavefront", "source_z": 0.0},
    )

    np.testing.assert_allclose(z, [0.0, 10.0, 20.0])
    np.testing.assert_allclose(lower, [0.0, -1e5, -2e5])
    np.testing.assert_allclose(upper, [0.0, 1e5, 2e5])
