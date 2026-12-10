import h5py
import numpy as np
import pytest

from crlsim import BERYLLIUM, Detector, LensStack, RayBundle, Simulator, Source
from crlsim.optics import apply_thickness_error
from crlsim.thickness_errors import (
    ThicknessMap,
    load_thickness_map,
    resolve_thickness_error,
)
from crlsim.wavefront import simulate_wavefront


def test_compatibility_exports_preserve_identity():
    from crlsim import errors, thickness_errors
    from crlsim.errors import io, model

    assert thickness_errors.ThicknessSamples is model.ThicknessSamples
    assert thickness_errors.ThicknessMap is model.ThicknessMap
    assert thickness_errors.ResolvedThicknessError is model.ResolvedThicknessError
    assert thickness_errors.load_thickness_map is io.load_thickness_map
    assert thickness_errors.resolve_thickness_error is io.resolve_thickness_error
    assert thickness_errors._xyz_to_grid is io._xyz_to_grid
    assert errors.ThicknessSamples is model.ThicknessSamples
    assert errors.ThicknessMap is model.ThicknessMap
    assert errors.ResolvedThicknessError is model.ResolvedThicknessError
    assert errors.load_thickness_map is io.load_thickness_map
    assert errors.resolve_thickness_error is io.resolve_thickness_error


def write_map(path, values, dataset="thickness_residual"):
    with h5py.File(path, "w") as handle:
        handle.create_dataset(dataset, data=values)


def test_loads_canonical_and_alias_datasets_with_units(tmp_path):
    values = np.arange(9.0).reshape(3, 3)
    canonical = tmp_path / "canonical.h5"
    alias = tmp_path / "alias.h5"
    write_map(canonical, values)
    write_map(alias, values, "residual_thickness")

    first = load_thickness_map(canonical, 2e-6, 3e-6, "µm")
    second = load_thickness_map(alias, 2e-6, 3e-6, "nm")

    np.testing.assert_allclose(first.thickness_m, values * 1e-6)
    np.testing.assert_allclose(second.thickness_m, values * 1e-9)
    assert first.dataset_name == "thickness_residual"
    assert second.dataset_name == "residual_thickness"


def test_loads_numeric_csv_and_txt_profiles(tmp_path):
    csv_path = tmp_path / "map.csv"
    txt_path = tmp_path / "profile.txt"
    values = np.arange(12.0).reshape(3, 4)
    np.savetxt(csv_path, values, delimiter=",")
    np.savetxt(txt_path, values[1])

    csv_map = load_thickness_map(csv_path, 2e-6, 3e-6, "nm")
    txt_map = load_thickness_map(txt_path, 2e-6, 3e-6, "µm")

    np.testing.assert_allclose(csv_map.thickness_m, values * 1e-9)
    np.testing.assert_allclose(txt_map.thickness_m[0], values[1] * 1e-6)
    assert csv_map.dataset_name == "text_data"
    assert txt_map.dataset_name == "text_data"


def test_text_profile_rejects_non_numeric_content(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("x,value\n0,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="only numeric"):
        load_thickness_map(path, 1e-6, 1e-6, "m")


def test_loads_comma_separated_xyz_grid_with_embedded_coordinates(tmp_path):
    path = tmp_path / "profile.txt"
    x = np.linspace(-2e-6, 2e-6, 5)
    y = np.linspace(-3e-6, 3e-6, 4)
    rows = np.array([(xx, yy, 2.0 * xx - yy) for xx in x for yy in y])
    np.savetxt(path, rows, delimiter=",")

    error_map = load_thickness_map(path, 99.0, 99.0, "m")
    samples = error_map.sample(np.array([0.5e-6]), np.array([1e-6]))

    assert error_map.dataset_name == "xyz_text_data"
    assert error_map.pixel_size_x_m == pytest.approx(1e-6)
    assert error_map.pixel_size_y_m == pytest.approx(2e-6)
    assert samples.thickness_m[0] == pytest.approx(0.0, abs=1e-18)
    assert samples.gradient_x[0] == pytest.approx(2.0)
    assert samples.gradient_y[0] == pytest.approx(-1.0)


def test_anisotropic_map_interpolation_and_gradient():
    x = (np.arange(7) - 3) * 2e-6
    y = (np.arange(5) - 2) * 3e-6
    values = 0.02 * x[None, :] - 0.03 * y[:, None]
    error_map = ThicknessMap(values, 2e-6, 3e-6, "map.h5", "thickness_residual")

    samples = error_map.sample(np.array([1e-6]), np.array([-1.5e-6]))

    assert samples.thickness_m[0] == pytest.approx(0.02e-6 + 0.045e-6)
    assert samples.gradient_x[0] == pytest.approx(0.02)
    assert samples.gradient_y[0] == pytest.approx(-0.03)


def test_native_1d_profile_interpolation_and_gradient():
    x = (np.arange(7) - 3) * 2e-6
    error_map = ThicknessMap(0.04 * x, 2e-6, 1e-6, "profile.h5", "thickness_residual")

    samples = error_map.sample(np.array([1e-6]), np.array([25e-6]))

    assert samples.thickness_m[0] == pytest.approx(0.04e-6)
    assert samples.gradient_x[0] == pytest.approx(0.04)
    assert samples.gradient_y[0] == 0.0


def test_2d_map_uses_y_zero_center_cut_for_1d_sampling():
    x = (np.arange(5) - 2) * 2e-6
    y = (np.arange(4) - 1.5) * 4e-6
    values = x[None, :] + 3.0 * y[:, None]
    error_map = ThicknessMap(values, 2e-6, 4e-6, "map.h5", "thickness_residual")

    samples = error_map.sample(np.array([1e-6]), np.array([0.0]))

    assert samples.thickness_m[0] == pytest.approx(1e-6)
    assert samples.gradient_x[0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("relation", "expected"),
    [("out_of_phase", np.sqrt(5.0)), ("in_phase", 5.0)],
)
def test_single_lens_error_scaling(tmp_path, relation, expected):
    path = tmp_path / "lens.h5"
    write_map(path, np.ones((3, 3)))

    resolved = resolve_thickness_error(
        [str(path)], 1e-6, 1e-6, "nm", "single_lens", relation, 5.0
    )

    assert resolved is not None
    assert resolved.scale == pytest.approx(expected)
    assert resolved.sample(np.array([0.0]), np.array([0.0])).thickness_m[0] == (
        pytest.approx(expected * 1e-9)
    )


def test_stack_error_is_not_scaled(tmp_path):
    path = tmp_path / "stack.h5"
    write_map(path, np.ones((3, 3)))

    resolved = resolve_thickness_error(
        [str(path)], 1e-6, 1e-6, "µm", "stack", "in_phase", 20.0
    )

    assert resolved is not None
    assert resolved.scale == 1.0


def test_ray_error_gradient_changes_direction():
    x = (np.arange(7) - 3) * 2e-6
    y = (np.arange(7) - 3) * 2e-6
    error_map = ThicknessMap(
        0.04 * x[None, :] + 0.02 * y[:, None],
        2e-6,
        2e-6,
        "map.h5",
        "thickness_residual",
    )
    from crlsim.thickness_errors import ResolvedThicknessError

    error = ResolvedThicknessError((error_map,), 1.0, "stack", "out_of_phase")
    stack = LensStack(0.0, BERYLLIUM, 1, 1.0, 1e-3, thickness_error=error)
    rays = RayBundle(np.array([[0.0, 0.0]]), np.zeros((1, 2)), np.ones(1))

    apply_thickness_error(rays, stack, delta=1e-6)

    np.testing.assert_allclose(rays.angle[0], [-4e-8, -2e-8], atol=1e-14)


def test_wavefront_ramp_error_changes_propagated_centroid():
    x = (np.arange(65) - 32) * 2e-6
    values = 0.1 * x[None, :] + np.zeros((65, 1))
    error_map = ThicknessMap(values, 2e-6, 2e-6, "map.h5", "thickness_residual")
    from crlsim.thickness_errors import ResolvedThicknessError

    error = ResolvedThicknessError((error_map,), 1.0, "stack", "out_of_phase")
    source = Source(
        dimension=2,
        spatial="point",
        divergence="gaussian",
        angular_size=(20e-6, 20e-6),
    )
    ideal = LensStack(0.01, BERYLLIUM, 1, 1.0, 200e-6, axis="2D")
    errored = LensStack(
        0.01,
        BERYLLIUM,
        1,
        1.0,
        200e-6,
        axis="2D",
        thickness_error=error,
    )

    baseline = simulate_wavefront(source, [ideal], [], Detector(0.1), 12.0, 128, 400e-6)
    shifted = simulate_wavefront(
        source, [errored], [], Detector(0.1), 12.0, 128, 400e-6
    )

    assert shifted.stats["centroid"][0] < baseline.stats["centroid"][0]


def test_simulator_reports_error_metadata():
    error_map = ThicknessMap(
        np.zeros((3, 3)), 1e-6, 1e-6, "map.h5", "thickness_residual"
    )
    from crlsim.thickness_errors import ResolvedThicknessError

    error = ResolvedThicknessError((error_map,), 1.0, "stack", "out_of_phase")
    stack = LensStack(0.0, BERYLLIUM, 1, 1.0, 1e-3, thickness_error=error)
    rays = RayBundle(np.zeros((1, 2)), np.zeros((1, 2)), np.ones(1))

    result = Simulator(12.0).run(rays, [stack], Detector(0.1))

    assert result.metadata["thickness_errors"][0]["mode"] == "stack"
