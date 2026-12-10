import numpy as np

from ..models import Aperture, Detector, LensStack
from ..profiles import (
    gaussian_fit_fwhm,
    interpolated_fwhm,
    profile_crop_slice,
    statistics2d,
)
from ..results import WavefrontResult
from ..sources import Source
from .abcd import magnification as _magnification
from .abcd import stack_focal_positions as _stack_focal_positions
from .diagnostics import field_phase_space as _field_phase_space
from .diagnostics import field_waist_positions as _field_waist_positions
from .grid import axis as _axis
from .grid import normalize_wave_points
from .propagation import centered_convolve as _centered_convolve
from .propagation import propagate as _propagate
from .source import angular_capture as _angular_capture
from .source import point_source_field as _point_source_field
from .source import source_kernel as _source_kernel
from .transfers import aperture_transfer as _aperture_transfer
from .transfers import detector_transfer as _detector_transfer
from .transfers import lens_transfer as _lens_transfer


def simulate_wavefront(
    source: Source,
    stacks: list[LensStack],
    apertures: list[Aperture],
    detector: Detector,
    energy_keV: float,
    points: int = 512,
    window_m: float = 2e-3,
    source_offset: np.ndarray | None = None,
    apply_source_convolution: bool = True,
) -> WavefrontResult:
    points = normalize_wave_points(points)
    if source.dimension == 2 and points > 2048:
        raise ValueError(
            "2D wavefront points cannot exceed 2048; reduce the window to improve "
            "sampling"
        )
    if window_m <= 0:
        raise ValueError("wavefront window must be positive")
    wavelength = 1.239841984e-9 / energy_keV
    axis = _axis(window_m, points)
    axes = (axis,) if source.dimension == 1 else (axis, axis)
    spacing = window_m / points
    captured_power, angular_aliasing = _angular_capture(source, wavelength, spacing)
    if captured_power <= 0:
        raise ValueError("source divergence is outside the wavefront Nyquist range")
    source_center = np.broadcast_to(
        np.asarray(source.center, dtype=float), source.dimension
    )
    effective_offset = source_offset
    if effective_offset is None and source.spatial == "point":
        effective_offset = source_center
    field = _point_source_field(source, points, spacing, wavelength, effective_offset)
    initial_power = float(np.sum(np.abs(field) ** 2))
    if initial_power <= 0:
        raise ValueError("source divergence is not represented by the wavefront grid")
    field *= np.sqrt(captured_power / initial_power)
    acceptance_field = field.copy()
    initial_power = captured_power
    aperture_loss = 0.0
    absorption_loss = 0.0
    explicit_aperture_clipped = False
    envelope_z = [float(source.z)]
    envelope_lower: dict[str, list[float]] = {
        name: [] for name in ("x", "y")[: source.dimension]
    }
    envelope_upper: dict[str, list[float]] = {
        name: [] for name in ("x", "y")[: source.dimension]
    }

    def record_envelope() -> None:
        intensity_now = np.abs(field) ** 2
        for axis_index, name in enumerate(("x", "y")[: source.dimension]):
            marginal = (
                intensity_now
                if intensity_now.ndim == 1
                else np.sum(intensity_now, axis=0 if axis_index == 0 else 1)
            )
            if np.any(marginal > 0):
                support = profile_crop_slice(marginal, threshold=0.005, padding=0.0)
                envelope_lower[name].append(float(axis[support.start]))
                envelope_upper[name].append(float(axis[support.stop - 1]))
            else:
                envelope_lower[name].append(np.nan)
                envelope_upper[name].append(np.nan)

    record_envelope()
    events: list[tuple[float, float, int, int]] = []
    constants = {}
    stack_last_lens = {}
    for stack_index, stack in enumerate(stacks):
        constants[stack_index] = stack.material.optical_constants(energy_keV)
        for lens_index, z in enumerate(stack.centers):
            events.append((float(z), 1, stack_index, lens_index))
        if stack.thickness_error is not None:
            events.append((float(stack.z), 1.5, stack_index, -1))
        stack_last_lens[stack_index] = stack.element_count - 1
    for aperture_index, aperture in enumerate(apertures):
        events.append((float(aperture.z), 2, aperture_index, -1))
    events.append((float(detector.z), 0, -1, -1))
    events.sort(key=lambda event: (event[0], event[1]))
    current_z = source.z
    numerical_focal_positions = []
    for z, kind, element_index, sub_index in events:
        if z < current_z:
            raise ValueError("wavefront elements cannot precede the source")
        field = _propagate(field, spacing, wavelength, z - current_z)
        acceptance_field = _propagate(
            acceptance_field, spacing, wavelength, z - current_z
        )
        current_z = z
        if kind == 0:
            detector_mask = _detector_transfer(axes, detector)
            power_before = float(np.sum(np.abs(field) ** 2))
            field *= detector_mask
            acceptance_field *= detector_mask
            aperture_loss += power_before - float(np.sum(np.abs(field) ** 2))
            envelope_z.append(z)
            record_envelope()
            break
        if kind == 1:
            stack = stacks[element_index]
            optical = constants[element_index]
            transfer = _lens_transfer(
                axes,
                stack,
                optical.delta,
                optical.mu,
                stack.surface_factor(sub_index),
                wavelength,
            )
            power_before = float(np.sum(np.abs(field) ** 2))
            lens_mask = np.abs(transfer) > 0.0
            masked_field = field * lens_mask
            power_masked = float(np.sum(np.abs(masked_field) ** 2))
            field *= transfer
            acceptance_field *= _lens_transfer(
                axes,
                stack,
                optical.delta,
                0.0,
                stack.surface_factor(sub_index),
                wavelength,
            )
            power_after = float(np.sum(np.abs(field) ** 2))
            aperture_loss += power_before - power_masked
            absorption_loss += power_masked - power_after
            if sub_index == stack_last_lens[element_index]:
                numerical_focal_positions.append(
                    {
                        "label": f"stack_{element_index}",
                        "z_m": z,
                        "focus_m": _field_waist_positions(field, axis, wavelength, z),
                    }
                )
        elif kind == 1.5:
            stack = stacks[element_index]
            optical = constants[element_index]
            if stack.thickness_error is not None:
                x_grid, y_grid = (
                    np.meshgrid(*axes, indexing="xy")
                    if len(axes) == 2
                    else (axes[0], np.zeros_like(axes[0]))
                )
                error = stack.thickness_error.sample(x_grid, y_grid).thickness_m
                phase = np.exp(-1j * 2.0 * np.pi / wavelength * optical.delta * error)
                field *= phase
                acceptance_field *= phase
        else:
            envelope_z.append(z)
            record_envelope()
            aperture_mask = _aperture_transfer(axes, apertures[element_index])
            power_before = float(np.sum(np.abs(field) ** 2))
            field *= aperture_mask
            acceptance_field *= aperture_mask
            blocked_power = power_before - float(np.sum(np.abs(field) ** 2))
            aperture_loss += blocked_power
            explicit_aperture_clipped |= blocked_power > 1e-8 * initial_power
        envelope_z.append(z)
        record_envelope()
    point_intensity = np.abs(field) ** 2
    acceptance_point_intensity = np.abs(acceptance_field) ** 2
    optical_transmission = float(np.sum(point_intensity))
    magnification = _magnification(source, stacks, detector, energy_keV)
    focal_positions = (
        numerical_focal_positions
        if explicit_aperture_clipped
        else _stack_focal_positions(source, stacks, energy_keV)
    )
    if apply_source_convolution and source.spatial != "point":
        source_kernel = _source_kernel(source, axis, magnification)
        intensity = _centered_convolve(point_intensity, source_kernel)
        acceptance_intensity = _centered_convolve(
            acceptance_point_intensity, source_kernel
        )
    else:
        intensity = point_intensity.copy()
        acceptance_intensity = acceptance_point_intensity.copy()
    intensity = np.maximum(intensity, 0.0)
    intensity *= _detector_transfer(axes, detector)
    acceptance_intensity *= _detector_transfer(axes, detector)
    convolved_power = float(np.sum(intensity))
    convolution_boundary_loss = max(optical_transmission - convolved_power, 0.0)
    transmission = convolved_power
    acceptance_power = float(np.sum(acceptance_intensity))
    acceptance_fraction = acceptance_power
    transmission_within_acceptance = (
        transmission / acceptance_power if acceptance_power > 0 else np.nan
    )
    if source.dimension == 1:
        total = float(np.sum(intensity))
        centroid = float(np.sum(axis * intensity) / total)
        sigma = float(np.sqrt(np.sum(intensity * (axis - centroid) ** 2) / total))
        stats: dict[str, object] = {
            "centroid": centroid,
            "sigma": sigma,
            "rms": float(np.sqrt(np.sum(intensity * axis**2) / total)),
            "fwhm": interpolated_fwhm(axis, intensity),
            "gaussian_fwhm": gaussian_fit_fwhm(axis, intensity),
            "weight": total,
            "transmission": transmission,
            "acceptance_fraction": acceptance_fraction,
            "transmission_within_acceptance": transmission_within_acceptance,
            "aperture_loss": aperture_loss,
            "absorption_loss": absorption_loss,
            "angular_spectrum_loss": 1.0 - captured_power,
            "convolution_boundary_loss": convolution_boundary_loss,
        }
        stats.update(_field_phase_space(field, axis, wavelength, detector.z))
        pixel_size = window_m / points
        fwhm_value = stats["fwhm"]
        if not isinstance(fwhm_value, (int, float, np.floating)):
            raise RuntimeError("Invalid wavefront FWHM statistic")
        fwhm_pixels = float(fwhm_value) / pixel_size
        stats["wave_pixel_size"] = pixel_size
        stats["fwhm_pixels"] = fwhm_pixels
        if not np.isfinite(fwhm_pixels) or fwhm_pixels < 4.0:
            stats["sampling_warning"] = (
                "Under-resolved wavefront result: increase Wave points or reduce "
                "Wave window until FWHM pixels is at least 4"
            )
        if angular_aliasing:
            stats["angular_sampling_warning"] = (
                "Wavefront grid does not capture the full source angular spectrum; "
                "reduce the grid spacing"
            )
        return WavefrontResult(
            intensity,
            axis,
            None,
            detector.z,
            stats,
            transmission,
            {
                "engine": "wavefront",
                "wavelength_m": wavelength,
                "window_m": window_m,
                "points": points,
                "source_model": (
                    "point-source angular spectrum plus intensity convolution"
                ),
                "magnification": magnification,
                "point_source_transmission": optical_transmission,
                "captured_angular_power": captured_power,
                "aperture_loss": aperture_loss,
                "absorption_loss": absorption_loss,
                "acceptance_power": acceptance_power,
                "acceptance_fraction": acceptance_fraction,
                "transmission_within_acceptance": transmission_within_acceptance,
                "convolution_boundary_loss": convolution_boundary_loss,
                "focal_position_method": (
                    "numerical covariance after explicit aperture clipping"
                    if explicit_aperture_clipped
                    else "ABCD (lens-aperture diffraction not included)"
                ),
                "focal_positions": focal_positions,
                "thickness_errors": [
                    stack.thickness_error.metadata
                    if stack.thickness_error is not None
                    else None
                    for stack in stacks
                ],
                "boundary_z": envelope_z,
                "boundary_lower_x": envelope_lower["x"],
                "boundary_upper_x": envelope_upper["x"],
            },
            profile_coordinates=axis,
        )
    x, y = np.meshgrid(axis, axis, indexing="xy")
    stats = statistics2d(
        np.column_stack((x.ravel(), y.ravel())),
        intensity.ravel(),
        initial_weight=initial_power,
    )
    stats.update(_field_phase_space(field, axis, wavelength, detector.z))
    pixel_size = window_m / points
    x_profile = np.sum(intensity, axis=0)
    y_profile = np.sum(intensity, axis=1)
    x_fwhm = interpolated_fwhm(axis, x_profile)
    y_fwhm = interpolated_fwhm(axis, y_profile)
    stats.update(
        {
            "x_fwhm": x_fwhm,
            "y_fwhm": y_fwhm,
            "x_gaussian_fwhm": gaussian_fit_fwhm(axis, x_profile),
            "y_gaussian_fwhm": gaussian_fit_fwhm(axis, y_profile),
            "wave_pixel_size": pixel_size,
            "x_fwhm_pixels": x_fwhm / pixel_size,
            "y_fwhm_pixels": y_fwhm / pixel_size,
            "transmission": transmission,
            "acceptance_fraction": acceptance_fraction,
            "transmission_within_acceptance": transmission_within_acceptance,
            "aperture_loss": aperture_loss,
            "absorption_loss": absorption_loss,
            "acceptance_power": acceptance_power,
            "angular_spectrum_loss": 1.0 - captured_power,
            "convolution_boundary_loss": convolution_boundary_loss,
        }
    )
    if (
        not np.isfinite(x_fwhm)
        or not np.isfinite(y_fwhm)
        or min(x_fwhm, y_fwhm) / pixel_size < 4.0
    ):
        stats["sampling_warning"] = (
            "Under-resolved 2D wavefront result: increase Wave points or reduce "
            "Wave window until both FWHM values span at least 4 pixels"
        )
    if angular_aliasing:
        stats["angular_sampling_warning"] = (
            "Wavefront grid does not capture the full source angular spectrum; "
            "reduce the grid spacing"
        )
    return WavefrontResult(
        intensity,
        axis,
        axis,
        detector.z,
        stats,
        transmission,
        {
            "engine": "wavefront",
            "wavelength_m": wavelength,
            "window_m": window_m,
            "points": points,
            "source_model": (
                "point-source angular spectrum plus intensity convolution"
            ),
            "magnification": magnification,
            "point_source_transmission": optical_transmission,
            "captured_angular_power": captured_power,
            "aperture_loss": aperture_loss,
            "absorption_loss": absorption_loss,
            "convolution_boundary_loss": convolution_boundary_loss,
            "focal_position_method": (
                "numerical covariance after explicit aperture clipping"
                if explicit_aperture_clipped
                else "ABCD (lens-aperture diffraction not included)"
            ),
            "focal_positions": focal_positions,
            "thickness_errors": [
                stack.thickness_error.metadata
                if stack.thickness_error is not None
                else None
                for stack in stacks
            ],
            "boundary_z": envelope_z,
            "boundary_lower_x": envelope_lower["x"],
            "boundary_upper_x": envelope_upper["x"],
            "boundary_lower_y": envelope_lower["y"],
            "boundary_upper_y": envelope_upper["y"],
        },
        profile_extent=(axis[0], axis[-1], axis[0], axis[-1]),
    )
