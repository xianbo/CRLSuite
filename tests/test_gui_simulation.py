from crlsim.app import CRLSuiteApp
from crlsim.gui.simulation import (
    add_stack_focus_statistics,
    angular_statistics,
    build_domain_configuration,
    calculate_all_detectors,
    calculate_one,
    source_boundary,
)


def test_simulation_helpers_are_direct_compatibility_aliases():
    assert CRLSuiteApp._config is build_domain_configuration
    assert CRLSuiteApp._calculate_data is calculate_all_detectors
    assert CRLSuiteApp._calculate_one is calculate_one
    assert CRLSuiteApp._add_stack_focus_statistics is add_stack_focus_statistics
    assert CRLSuiteApp._source_boundary is source_boundary
    assert CRLSuiteApp._angular_statistics is angular_statistics
