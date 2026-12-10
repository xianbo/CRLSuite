import numpy as np

from ..models import Aperture, Detector, LensStack
from ..results import WavefrontResult
from ..sources import Source
from .engine import simulate_wavefront
from .grid import normalize_wave_points


def simulate_wavefront_adaptive(
    source: Source,
    stacks: list[LensStack],
    apertures: list[Aperture],
    detector: Detector,
    energy_keV: float,
    points: int = 512,
    window_m: float = 2e-3,
    minimum_fwhm_pixels: float = 4.0,
) -> WavefrontResult:
    requested_points = points
    points = normalize_wave_points(points)
    requested_window = window_m
    maximum_points = 1048576 if source.dimension == 1 else 2048
    refinements = 0
    window_expansions = 0

    def numeric_stat(result: WavefrontResult, name: str) -> float:
        value = result.stats.get(name, 0.0)
        if isinstance(value, (int, float, np.floating)):
            return float(value)
        return 0.0

    while True:
        result = simulate_wavefront(
            source,
            stacks,
            apertures,
            detector,
            energy_keV,
            points,
            window_m,
        )
        profile = np.asarray(result.profile)
        if profile.ndim == 1:
            edge_power = float(profile[0] + profile[-1])
        else:
            edge_power = float(
                np.sum(profile[0, :])
                + np.sum(profile[-1, :])
                + np.sum(profile[:, 0])
                + np.sum(profile[:, -1])
            )
        edge_fraction = edge_power / max(float(np.sum(profile)), np.finfo(float).tiny)
        if edge_fraction > 1e-6 and points < maximum_points:
            points = min(points * 2, maximum_points)
            window_m *= 2.0
            window_expansions += 1
            continue
        if source.dimension == 1:
            resolved_pixels = numeric_stat(result, "fwhm_pixels")
        else:
            resolved_pixels = min(
                numeric_stat(result, "x_fwhm_pixels"),
                numeric_stat(result, "y_fwhm_pixels"),
            )
        if np.isfinite(resolved_pixels) and resolved_pixels >= minimum_fwhm_pixels:
            result.stats.pop("sampling_warning", None)
            break
        if points >= maximum_points:
            result.stats["sampling_warning"] = (
                f"Wavefront remains under-resolved at the automatic {maximum_points} "
                "point limit; reduce Wave window"
            )
            break
        points = min(points * 2, maximum_points)
        refinements += 1
    result.stats["requested_wave_points"] = requested_points
    result.stats["selected_wave_points"] = points
    result.stats["automatic_refinements"] = refinements
    result.stats["selected_wave_window"] = window_m
    result.stats["automatic_window_expansions"] = window_expansions
    result.metadata["requested_points"] = requested_points
    result.metadata["selected_points"] = points
    result.metadata["automatic_refinements"] = refinements
    result.metadata["requested_window_m"] = requested_window
    result.metadata["selected_window_m"] = window_m
    result.metadata["automatic_window_expansions"] = window_expansions
    return result
