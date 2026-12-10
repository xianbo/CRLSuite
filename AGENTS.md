# CRLSuite Agent Guide

## Architecture and dependency DAG

Dependencies flow downward only. Compatibility façades preserve the legacy import paths.

```text
materials ───────────────────────────────────────────────┐
errors.model ──> errors.io                               │
results                                                   │
geometry.*                                                │
analysis.profiles ──> analysis.statistics                 │
        │                    │                            │
        ├──────────────┐     ├──────────────┐             │
        v              v     v              v             │
sources          ray.* engine         wave.* engine <────┘
                     │                     │
                     └────────┬────────────┘
                              v
                       gui.simulation
config_io ────────────────────┤
export ────────────────────────┤
gui.theme/config/report/schematic/results_view/controls
                              │
                              v
                       gui.application
                              │
                              v
                  app compatibility façade
```

Rules:

- Domain, geometry, analysis, error, ray, and wave modules must not import GUI modules.
- `gui.application` may depend on all lower layers; lower GUI modules must not import it.
- Compatibility façade modules must only re-export canonical objects; implementations must not import façades.
- Preserve JSON schema 1, HDF5 schema 1, metadata/statistics keys, error messages, trajectory labels, and event priorities.

## Module map

### Stable public façades

- `crlsim/__init__.py`: existing root numerical API.
- `crlsim/api.py`: expanded numerical and persistence API.
- `crlsim/app.py`: `CRLSuiteApp`, `main`, and GUI color compatibility exports.
- `crlsim/models.py`: beam and element models plus result re-exports.
- `crlsim/profiles.py`: profile/statistics compatibility exports.
- `crlsim/simulator.py`: ray `Simulator` and `simulate` compatibility exports.
- `crlsim/wavefront.py`: wavefront API and legacy private helper aliases.
- `crlsim/thickness_errors.py`: thickness-error compatibility exports.

### Domain and shared services

- `crlsim/materials.py`: material presets and X-ray optical constants.
- `crlsim/models.py`: `RayBundle`, `LensStack`, `Detector`, `Aperture`.
- `crlsim/results.py`: `Trajectory`, `SimulationResult`, `WavefrontResult`.
- `crlsim/sources.py`: source validation and ray sampling.
- `crlsim/geometry/apertures.py`: pure aperture masks.
- `crlsim/geometry/lenses.py`: active axes, radial coordinates, nominal thickness.
- `crlsim/analysis/profiles.py`: profiles, FWHM, Gaussian fitting, display crop.
- `crlsim/analysis/statistics.py`: weighted 1D/2D statistics.
- `crlsim/errors/model.py`: thickness-error data and interpolation.
- `crlsim/errors/io.py`: HDF5/CSV/TXT/XYZ loaders and error scaling.

### Ray engine

- `crlsim/ray/events.py`: typed ray event planning and priorities.
- `crlsim/ray/recorder.py`: trajectory snapshots.
- `crlsim/ray/diagnostics.py`: envelope and focus calculations.
- `crlsim/ray/engine.py`: ray simulation orchestration and loss accounting.
- `crlsim/optics.py`: low-level ray interactions kept as a stable API.

### Wavefront engine

- `crlsim/wave/grid.py`: grid normalization and axes.
- `crlsim/wave/source.py`: angular source field, finite-source kernel, capture.
- `crlsim/wave/propagation.py`: Fresnel FFT propagation, phase gradients, convolution.
- `crlsim/wave/transfers.py`: lens/aperture/detector transfer functions.
- `crlsim/wave/abcd.py`: magnification and paraxial stack focus.
- `crlsim/wave/diagnostics.py`: field moments, divergence, virtual source, waist.
- `crlsim/wave/engine.py`: one wavefront calculation.
- `crlsim/wave/adaptive.py`: adaptive points/window policy.

### GUI

- `crlsim/gui/theme.py`: shared colors and ttk styling.
- `crlsim/gui/config_model.py`: pure configuration defaults, parsing, normalization, validation.
- `crlsim/gui/simulation.py`: Tk-free domain assembly and multi-detector calculation.
- `crlsim/gui/report.py`: pure report tables and report figure builder.
- `crlsim/gui/schematic.py`: schematic geometry and Matplotlib rendering.
- `crlsim/gui/results_view.py`: statistics formatting and profile rendering.
- `crlsim/gui/controls.py`: Tk control/card construction and row rendering.
- `crlsim/gui/application.py`: root window, state, async controller, dialogs, and callbacks.

### Persistence

- `crlsim/config_io.py`: JSON configuration/history schema 1.
- `crlsim/export.py`: HDF5 result schema 1.

## Targeted tests

Run commands from the repository root in the supported Python 3.13 environment.

```powershell
# Profiles and statistics
conda run -n crlsuite313 pytest tests/test_profiles.py tests/test_profile_crop.py tests/test_profiles_compatibility.py -q -W error

# Thickness-error model and file formats
conda run -n crlsuite313 pytest tests/test_thickness_errors.py -q -W error

# Shared geometry and ray engine
conda run -n crlsuite313 pytest tests/test_geometry.py tests/test_lens_shapes.py tests/test_apertures.py tests/test_optics_simulator.py -q -W error

# Wavefront engine
conda run -n crlsuite313 pytest tests/test_wavefront.py -q -W error

# GUI pure services and compatibility
conda run -n crlsuite313 pytest tests/test_gui_report.py tests/test_schematic_focus.py tests/test_gui_refactor.py tests/test_app_compatibility.py -q -W error

# Persistence and result contracts
conda run -n crlsuite313 pytest tests/test_config_io.py tests/test_export.py tests/test_results.py tests/test_api_compatibility.py -q -W error
```

## Full integration validation

```powershell
conda run -n crlsuite313 pytest -q -W error
conda run -n crlsuite313 python -m compileall -q crlsim tests run_crlsuite.py
conda run -n crlsuite313 ruff check crlsim tests run_crlsuite.py --select E,F,I,UP,B --no-cache
conda run -n crlsuite313 mypy crlsim
conda run -n crlsuite313 python -m build
```

Entry and import compatibility checks:

```powershell
conda run -n crlsuite313 python -c "import crlsim, crlsim.api, crlsim.wavefront, crlsim.app"
conda run -n crlsuite313 python -c "from crlsim.app import CRLSuiteApp; app=CRLSuiteApp(); app.update_idletasks(); app.destroy()"
```

## Compatibility requirements

- Do not redefine moved dataclasses or functions in façades; import the canonical object directly.
- Keep `crlsim.wavefront._phase_gradient` as the canonical public alias used by existing tests/users.
- Keep `CRLSuiteApp` private helper delegates exercised by tests until an intentional compatibility release.
- Do not change dataclass positional field order or result mutability.
- Do not change configuration keys, thickness dataset aliases/units, HDF5 groups, or schema versions without migrations.
- Keep all Tk and Matplotlib GUI mutations on the main thread.
