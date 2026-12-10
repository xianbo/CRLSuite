import numpy as np


def lens_aperture_mask(
    coordinates: tuple[np.ndarray, ...],
    size_x: float,
    size_y: float,
    shape: str,
) -> np.ndarray:
    x = coordinates[0]
    if len(coordinates) == 1:
        return np.asarray(np.abs(x) <= size_x * 0.5, dtype=bool)
    y = coordinates[1]
    if shape == "rectangular":
        return np.asarray(
            (np.abs(x) <= size_x * 0.5) & (np.abs(y) <= size_y * 0.5),
            dtype=bool,
        )
    return np.asarray(
        (x / (size_x * 0.5)) ** 2 + (y / (size_y * 0.5)) ** 2 <= 1.0,
        dtype=bool,
    )


def explicit_aperture_mask(
    coordinates: tuple[np.ndarray, ...],
    size_x: float,
    size_y: float,
    shape: str,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> np.ndarray:
    x = coordinates[0] - offset_x
    y = coordinates[1] - offset_y if len(coordinates) == 2 else np.zeros_like(x)
    if shape == "rectangular":
        return np.asarray(
            (np.abs(x) <= size_x * 0.5) & (np.abs(y) <= size_y * 0.5),
            dtype=bool,
        )
    return np.asarray(
        (x / (size_x * 0.5)) ** 2 + (y / (size_y * 0.5)) ** 2 <= 1.0,
        dtype=bool,
    )


def detector_aperture_mask(
    coordinates: tuple[np.ndarray, ...], aperture: float | None
) -> np.ndarray:
    x = coordinates[0]
    if aperture is None:
        return np.ones(x.shape, dtype=bool)
    if len(coordinates) == 1:
        return np.asarray(np.abs(x) <= aperture * 0.5, dtype=bool)
    y = coordinates[1]
    return np.asarray(x**2 + y**2 <= (aperture * 0.5) ** 2, dtype=bool)
