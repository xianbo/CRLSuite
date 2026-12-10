from copy import deepcopy

import pytest

from crlsim.app import CRLSuiteApp
from crlsim.gui.config_model import (
    APERTURE_DEFAULTS,
    DETECTOR_DEFAULTS,
    STACK_DEFAULTS,
    aperture_values,
    detector_values,
    number,
    prepare_configuration,
    stack_values,
    validate_configuration_rows,
)


def test_app_configuration_helpers_remain_delegates():
    assert CRLSuiteApp._validate_configuration_rows is validate_configuration_rows


def test_number_errors_are_unchanged():
    with pytest.raises(ValueError, match="Energy must be a number"):
        number("bad", "energy")
    with pytest.raises(ValueError, match="energy must be a positive number"):
        number("0", "energy", positive=True)


def test_row_converters_are_pure():
    stacks = [dict(STACK_DEFAULTS)]
    apertures = [dict(APERTURE_DEFAULTS)]
    detectors = [dict(DETECTOR_DEFAULTS)]
    original = deepcopy((stacks, apertures, detectors))
    assert stack_values(stacks)[0]["count"] == 10.0
    assert aperture_values(apertures)[0]["size_x"] == 1.0
    assert detector_values(detectors)[0]["bins_x"] == 256
    assert (stacks, apertures, detectors) == original


def test_prepare_configuration_normalizes_legacy_stack_without_mutation():
    stack = {
        **STACK_DEFAULTS,
        "shape": "cylindrical",
        "axis": "both",
        "aperture": 0.7,
    }
    stack.pop("aperture_y")
    stack.pop("aperture_shape")
    data = {"stacks": [stack]}
    original = deepcopy(data)
    prepared = prepare_configuration(data)
    normalized = prepared.optics[0][1]
    assert normalized["shape"] == "parabolic"
    assert normalized["axis"] == "2D"
    assert normalized["aperture_y"] == 0.7
    assert normalized["aperture_shape"] == "elliptical"
    assert data == original
