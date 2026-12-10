import subprocess
import sys

from crlsim import SimulationResult as RootSimulationResult
from crlsim import Trajectory as RootTrajectory
from crlsim.models import SimulationResult as ModelSimulationResult
from crlsim.models import Trajectory as ModelTrajectory
from crlsim.results import SimulationResult, Trajectory, WavefrontResult
from crlsim.wavefront import WavefrontResult as LegacyWavefrontResult


def test_result_class_imports_preserve_identity():
    assert ModelTrajectory is Trajectory
    assert RootTrajectory is Trajectory
    assert ModelSimulationResult is SimulationResult
    assert RootSimulationResult is SimulationResult
    assert LegacyWavefrontResult is WavefrontResult


def test_export_does_not_import_wavefront_implementation():
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import crlsim.export; "
            "assert 'crlsim.wavefront' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr
