import crlsim
import crlsim.api as api
from crlsim import simulator, thickness_errors, wavefront


def test_api_facade_preserves_root_export_identity():
    for name in crlsim.__all__:
        assert getattr(api, name) is getattr(crlsim, name)


def test_legacy_facades_preserve_canonical_identity():
    assert api.Simulator is simulator.Simulator
    assert api.simulate is simulator.simulate
    assert api.WavefrontResult is wavefront.WavefrontResult
    assert api.ThicknessMap is thickness_errors.ThicknessMap
