import numpy as np

from ..profiles import gaussian_fit_fwhm, interpolated_fwhm
from .propagation import phase_gradient


def field_phase_space(
    field: np.ndarray, axis: np.ndarray, wavelength: float, detector_z: float
) -> dict[str, object]:
    intensity = np.abs(field) ** 2
    wave_number = 2.0 * np.pi / wavelength
    spacing = axis[1] - axis[0]
    results: dict[str, object] = {}
    dimensions = 1 if field.ndim == 1 else 2
    for dimension, name in enumerate(("x", "y")[:dimensions]):
        derivative_axis = 0 if field.ndim == 1 or dimension == 1 else 1
        local_angle = phase_gradient(field, spacing, derivative_axis) / wave_number
        coordinate = (
            axis
            if field.ndim == 1
            else (axis[None, :] if dimension == 0 else axis[:, None])
        )
        total = np.sum(intensity)
        mean_x = np.sum(intensity * coordinate) / total
        mean_angle = np.sum(intensity * local_angle) / total
        angle_variance = np.sum(intensity * (local_angle - mean_angle) ** 2) / total
        covariance = (
            np.sum(intensity * (coordinate - mean_x) * (local_angle - mean_angle))
            / total
        )
        virtual_source = (
            detector_z - covariance / angle_variance if angle_variance > 0 else np.nan
        )
        spectrum = np.abs(np.fft.fftn(field)) ** 2
        frequency = np.fft.fftfreq(field.shape[derivative_axis], spacing)
        spectral_marginal = np.sum(
            spectrum,
            axis=tuple(
                axis_index
                for axis_index in range(field.ndim)
                if axis_index != derivative_axis
            ),
        )
        spectral_total = np.sum(spectral_marginal)
        theta = wavelength * frequency
        spectral_mean = np.sum(spectral_marginal * theta) / spectral_total
        spectral_variance = (
            np.sum(spectral_marginal * (theta - spectral_mean) ** 2) / spectral_total
        )
        results[f"wavefront_divergence_{name}"] = float(np.sqrt(spectral_variance))
        order = np.argsort(theta)
        results[f"wavefront_divergence_fwhm_{name}"] = interpolated_fwhm(
            theta[order], spectral_marginal[order]
        )
        results[f"wavefront_divergence_gaussian_fwhm_{name}"] = gaussian_fit_fwhm(
            theta[order], spectral_marginal[order]
        )
        results[f"wavefront_virtual_source_{name}"] = float(virtual_source)
    return results


def field_waist_positions(
    field: np.ndarray, axis: np.ndarray, wavelength: float, z: float
) -> dict[str, float]:
    intensity = np.abs(field) ** 2
    wave_number = 2.0 * np.pi / wavelength
    spacing = axis[1] - axis[0]
    focus = {}
    dimensions = 1 if field.ndim == 1 else 2
    for dimension, name in enumerate(("x", "y")[:dimensions]):
        derivative_axis = 0 if field.ndim == 1 or dimension == 1 else 1
        local_angle = phase_gradient(field, spacing, derivative_axis) / wave_number
        coordinate = (
            axis
            if field.ndim == 1
            else (axis[None, :] if dimension == 0 else axis[:, None])
        )
        total = np.sum(intensity)
        mean_x = np.sum(intensity * coordinate) / total
        mean_angle = np.sum(intensity * local_angle) / total
        variance_x = np.sum(intensity * (coordinate - mean_x) ** 2) / total
        angle_variance = np.sum(intensity * (local_angle - mean_angle) ** 2) / total
        covariance = (
            np.sum(intensity * (coordinate - mean_x) * (local_angle - mean_angle))
            / total
        )
        threshold = (
            64.0
            * np.finfo(float).eps
            * np.sqrt(max(float(variance_x * angle_variance), 0.0))
        )
        focus[name] = (
            float(z - covariance / angle_variance)
            if (angle_variance > 0.0 and abs(covariance) > threshold)
            else np.nan
        )
    return focus
