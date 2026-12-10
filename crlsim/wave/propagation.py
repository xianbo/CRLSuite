import numpy as np
from scipy.signal import fftconvolve


def propagate(
    field: np.ndarray, spacing: float, wavelength: float, distance: float
) -> np.ndarray:
    if distance == 0:
        return field
    if field.ndim == 1:
        frequency2 = np.fft.fftfreq(field.shape[0], spacing) ** 2
    else:
        fx = np.fft.fftfreq(field.shape[1], spacing)
        fy = np.fft.fftfreq(field.shape[0], spacing)
        frequency2 = fy[:, None] ** 2 + fx[None, :] ** 2
    transfer = np.exp(-1j * np.pi * wavelength * distance * frequency2)
    return np.asarray(np.fft.ifftn(np.fft.fftn(field) * transfer))


def phase_gradient(field: np.ndarray, spacing: float, axis: int) -> np.ndarray:
    forward = np.roll(field, -1, axis=axis)
    backward = np.roll(field, 1, axis=axis)
    gradient = np.angle(forward * np.conj(backward)) / (2.0 * spacing)
    first: list[slice | int] = [slice(None)] * field.ndim
    second: list[slice | int] = [slice(None)] * field.ndim
    last: list[slice | int] = [slice(None)] * field.ndim
    previous: list[slice | int] = [slice(None)] * field.ndim
    first[axis], second[axis] = 0, 1
    last[axis], previous[axis] = -1, -2
    gradient[tuple(first)] = (
        np.angle(field[tuple(second)] * np.conj(field[tuple(first)])) / spacing
    )
    gradient[tuple(last)] = (
        np.angle(field[tuple(last)] * np.conj(field[tuple(previous)])) / spacing
    )
    return np.asarray(gradient)


def centered_convolve(intensity: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    full = fftconvolve(intensity, kernel, mode="full")
    starts = tuple(size // 2 for size in kernel.shape)
    slices = tuple(
        slice(start, start + size)
        for start, size in zip(starts, intensity.shape, strict=False)
    )
    result: np.ndarray = np.asarray(full[slices])
    return result
