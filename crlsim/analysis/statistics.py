import numpy as np

from .profiles import _arrays, gaussian_fit_fwhm, interpolated_fwhm, weighted_profile


def statistics(
    values: np.ndarray,
    weights: np.ndarray | None = None,
    bins: int = 100,
    initial_weight: float | None = None,
    aperture_loss: float = 0.0,
    absorption_loss: float = 0.0,
) -> dict[str, object]:
    values, weights = _arrays(values, weights)
    total = float(np.sum(weights))
    centroid = float(np.sum(weights * values) / total)
    sigma = float(np.sqrt(np.sum(weights * (values - centroid) ** 2) / total))
    rms = float(np.sqrt(np.sum(weights * values**2) / total))
    centers, histogram, _ = weighted_profile(values, weights, bins)
    base = np.nan if initial_weight is None else float(initial_weight)
    return {
        "centroid": centroid,
        "sigma": sigma,
        "rms": rms,
        "fwhm": interpolated_fwhm(centers, histogram),
        "gaussian_fwhm": gaussian_fit_fwhm(centers, histogram),
        "weight": total,
        "transmission": total / base if base > 0 else np.nan,
        "aperture_loss": float(aperture_loss),
        "absorption_loss": float(absorption_loss),
    }


def statistics2d(
    position: np.ndarray,
    weights: np.ndarray | None = None,
    initial_weight: float | None = None,
    aperture_loss: float = 0.0,
    absorption_loss: float = 0.0,
    encircled: tuple[float, ...] = (0.5, 0.8, 0.9),
) -> dict[str, object]:
    position = np.asarray(position, dtype=float)
    if position.ndim != 2 or position.shape[1] != 2:
        raise ValueError("position must have shape (n, 2)")
    weights = (
        np.ones(len(position)) if weights is None else np.asarray(weights, dtype=float)
    )
    valid = np.all(np.isfinite(position), axis=1) & np.isfinite(weights) & (weights > 0)
    p, w = position[valid], weights[valid]
    if not len(p):
        raise ValueError("no positively weighted finite samples")
    total = np.sum(w)
    centroid = np.sum(p * w[:, None], axis=0) / total
    centered = p - centroid
    covariance = (centered * w[:, None]).T @ centered / total
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    radii = np.sqrt(np.sum(centered**2, axis=1))
    sorted_order = np.argsort(radii)
    cumulative = np.cumsum(w[sorted_order]) / total
    sorted_radii = radii[sorted_order]
    interpolation_cumulative = np.concatenate(([0.0], cumulative))
    interpolation_radii = np.concatenate(([0.0], sorted_radii))
    enclosed = {}
    for fraction in encircled:
        if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            enclosed[float(fraction)] = np.nan
        elif fraction > cumulative[-1]:
            enclosed[float(fraction)] = np.nan
        else:
            enclosed[float(fraction)] = float(
                np.interp(fraction, interpolation_cumulative, interpolation_radii)
            )
    base = np.nan if initial_weight is None else float(initial_weight)
    return {
        "centroid": centroid,
        "sigma": np.sqrt(np.diag(covariance)),
        "rms": np.sqrt(np.sum(p**2 * w[:, None], axis=0) / total),
        "covariance": covariance,
        "correlation": float(
            covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1])
        )
        if covariance[0, 0] * covariance[1, 1] > 0
        else np.nan,
        "principal_rms": np.sqrt(np.maximum(eigenvalues[order], 0)),
        "principal_axes": eigenvectors[:, order],
        "encircled_radii": enclosed,
        "weight": float(total),
        "transmission": float(total / base) if base > 0 else np.nan,
        "aperture_loss": float(aperture_loss),
        "absorption_loss": float(absorption_loss),
    }
