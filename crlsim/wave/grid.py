import numpy as np


def axis(size: float, points: int) -> np.ndarray:
    return np.asarray((np.arange(points) - points // 2) * (size / points))


def normalize_wave_points(points: int) -> int:
    if not isinstance(points, int) or points <= 0:
        raise ValueError("wavefront points must be a positive integer")
    return max(32, 1 << (points - 1).bit_length())
