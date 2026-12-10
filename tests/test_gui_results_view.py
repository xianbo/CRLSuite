from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from crlsim.gui.results_view import (
    all_detector_statistics_text,
    detector_statistics_text,
    draw_result,
    format_statistic,
    format_value,
)


def test_result_formatting_preserves_units_and_precision():
    assert format_value(1.234567) == "1.2346"
    assert format_statistic("fwhm", 2.5e-6) == "2.5 µm"
    assert format_statistic("angular_fwhm_x", [1e-6, 2e-6]) == "[1., 2.] µrad"
    assert format_statistic("wavefront_virtual_source_x", 1.25) == "1.25 m"


def test_statistics_builders_preserve_labels_and_hidden_keys():
    result = SimpleNamespace(
        stats={"fwhm": 2e-6, "weight": 4, "covariance": np.eye(2)}
    )
    assert detector_statistics_text(result, "2D") == "Fwhm: 2 µm"
    text = all_detector_statistics_text([result], ["3.5"])
    assert text == "Detector 1 (3.5 m)\nFwhm: 2 µm"


def test_draw_result_renders_cropped_1d_profile():
    figure = plt.figure()
    grid = figure.add_gridspec(2, 2)
    ax = figure.add_subplot(grid[0, 0])
    right = figure.add_subplot(grid[0, 1])
    bottom = figure.add_subplot(grid[1, 0])
    corner = figure.add_subplot(grid[1, 1])
    profile = np.zeros(501)
    profile[240:261] = np.hanning(21)
    result = SimpleNamespace(
        profile=profile,
        profile_coordinates=np.linspace(-250e-6, 250e-6, 501),
        stats={"fwhm": 10e-6},
    )

    text = draw_result(result, {"mode": "1D"}, ax, right, bottom, corner)

    assert text == "Fwhm: 10 µm"
    assert ax.get_xlabel() == "Position (µm)"
    assert ax.get_ylabel() == "Intensity"
    assert ax.get_xlim()[0] > -100
    assert ax.get_xlim()[1] < 100
    assert not right.get_visible()
    assert not bottom.get_visible()
    plt.close(figure)


def test_draw_result_renders_2d_image_and_marginals():
    figure = plt.figure()
    grid = figure.add_gridspec(2, 2)
    ax = figure.add_subplot(grid[0, 0])
    right = figure.add_subplot(grid[0, 1])
    bottom = figure.add_subplot(grid[1, 0])
    corner = figure.add_subplot(grid[1, 1])
    image = np.zeros((100, 200))
    image[45:55, 90:110] = 1
    result = SimpleNamespace(
        profile=image,
        profile_extent=(-100e-6, 100e-6, -50e-6, 50e-6),
        stats={},
    )

    draw_result(result, {"mode": "2D"}, ax, right, bottom, corner)

    assert len(ax.images) == 1
    assert len(right.lines) == 1
    assert len(bottom.lines) == 1
    assert ax.get_ylabel() == "Y (µm)"
    assert right.get_visible()
    assert bottom.get_visible()
    plt.close(figure)
