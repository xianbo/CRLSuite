import numpy as np
from scipy.special import ndtr

from ..sources import Source


def point_source_field(
    source: Source,
    points: int,
    spacing: float,
    wavelength: float,
    source_offset: np.ndarray | None = None,
) -> np.ndarray:
    angular_size = np.broadcast_to(
        np.asarray(source.angular_size, dtype=float), source.dimension
    )
    mean_angle = np.broadcast_to(
        np.asarray(source.mean_angle, dtype=float), source.dimension
    )
    bounds = source._bounds(source.angular_bounds, "angular_bounds")
    frequency = np.fft.fftfreq(points, spacing)

    def amplitude(index: int) -> np.ndarray:
        theta = wavelength * frequency
        centered = theta - mean_angle[index]
        if source.divergence == "uniform":
            spectrum = (np.abs(centered) <= angular_size[index]).astype(float)
        elif angular_size[index] > 0:
            spectrum = np.exp(-(centered**2) / (4.0 * angular_size[index] ** 2))
        else:
            spectrum = np.zeros(points)
            spectrum[int(np.argmin(np.abs(centered)))] = 1.0
        if bounds is not None:
            spectrum *= (theta >= bounds[index, 0]) & (theta <= bounds[index, 1])
        return np.asarray(spectrum)

    spectrum_x = amplitude(0)
    if source_offset is not None:
        spectrum_x = spectrum_x * np.exp(-2j * np.pi * frequency * source_offset[0])
    if source.dimension == 1:
        return np.asarray(np.fft.fftshift(np.fft.ifft(spectrum_x)))
    spectrum_y = amplitude(1)
    if source_offset is not None:
        spectrum_y = spectrum_y * np.exp(-2j * np.pi * frequency * source_offset[1])
    return np.asarray(
        np.fft.fftshift(np.fft.ifft2(spectrum_y[:, None] * spectrum_x[None, :]))
    )


def source_kernel(
    source: Source, axis: np.ndarray, magnification: np.ndarray
) -> np.ndarray:
    size = np.broadcast_to(np.asarray(source.size, dtype=float), source.dimension)
    center = np.broadcast_to(np.asarray(source.center, dtype=float), source.dimension)
    bounds = source._bounds(source.spatial_bounds, "spatial_bounds")

    def kernel_axis(index: int) -> np.ndarray:
        scale = float(magnification[index])
        image_center = scale * center[index]
        if source.spatial == "point" or scale == 0 or size[index] == 0:
            kernel = np.zeros_like(axis)
            kernel[int(np.argmin(np.abs(axis - image_center)))] = 1.0
            return np.asarray(kernel)
        source_coordinate = axis / scale
        if source.spatial == "uniform":
            kernel = (np.abs(source_coordinate - center[index]) <= size[index]).astype(
                float
            )
        else:
            kernel = np.exp(
                -((source_coordinate - center[index]) ** 2) / (2.0 * size[index] ** 2)
            )
        if bounds is not None:
            kernel *= (source_coordinate >= bounds[index, 0]) & (
                source_coordinate <= bounds[index, 1]
            )
        total = np.sum(kernel)
        return np.asarray(kernel / total if total > 0 else kernel)

    kernel_x = kernel_axis(0)
    if source.dimension == 1:
        return kernel_x
    return np.asarray(kernel_axis(1)[:, None] * kernel_x[None, :])


def angular_capture(
    source: Source, wavelength: float, spacing: float
) -> tuple[float, bool]:
    sizes = np.broadcast_to(
        np.asarray(source.angular_size, dtype=float), source.dimension
    )
    means = np.broadcast_to(
        np.asarray(source.mean_angle, dtype=float), source.dimension
    )
    bounds = source._bounds(source.angular_bounds, "angular_bounds")
    nyquist = wavelength / (2.0 * spacing)
    captured = 1.0
    for index in range(source.dimension):
        lower = -np.inf if bounds is None else bounds[index, 0]
        upper = np.inf if bounds is None else bounds[index, 1]
        clipped_lower = max(lower, -nyquist)
        clipped_upper = min(upper, nyquist)
        if sizes[index] == 0:
            fraction = float(clipped_lower <= means[index] <= clipped_upper)
        elif source.divergence == "uniform":
            support_lower = max(lower, means[index] - sizes[index])
            support_upper = min(upper, means[index] + sizes[index])
            denominator = max(support_upper - support_lower, 0.0)
            numerator = max(
                min(support_upper, nyquist) - max(support_lower, -nyquist), 0.0
            )
            fraction = numerator / denominator if denominator > 0 else 0.0
        else:
            denominator = ndtr((upper - means[index]) / sizes[index]) - ndtr(
                (lower - means[index]) / sizes[index]
            )
            numerator = ndtr((clipped_upper - means[index]) / sizes[index]) - ndtr(
                (clipped_lower - means[index]) / sizes[index]
            )
            fraction = float(numerator / denominator) if denominator > 0 else 0.0
        captured *= fraction
    return float(captured), captured < 1.0 - 1e-6
