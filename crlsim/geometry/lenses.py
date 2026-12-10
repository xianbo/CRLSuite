import numpy as np


def active_axes_and_radial2(
    coordinates: tuple[np.ndarray, ...], axis: str | None
) -> tuple[np.ndarray, tuple[int, ...]]:
    if axis in ("x", "y") and len(coordinates) == 2:
        index = 0 if axis == "x" else 1
        return np.asarray(coordinates[index] ** 2), (index,)
    radial2 = np.zeros_like(coordinates[0], dtype=float)
    for coordinate in coordinates:
        radial2 += coordinate**2
    return np.asarray(radial2), tuple(range(len(coordinates)))


def nominal_lens_geometry(
    radial2: np.ndarray,
    shape: str,
    radius: float,
    apex_thickness: float,
    surface_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    if shape == "parabolic":
        thickness = apex_thickness + surface_factor * radial2 / radius
        denominator = np.full(radial2.shape, radius / surface_factor)
    else:
        root = np.sqrt(np.maximum(radius**2 - radial2, 0.0))
        thickness = apex_thickness + surface_factor * 2.0 * (radius - root)
        denominator = root / surface_factor
    return np.asarray(thickness), np.asarray(denominator)
