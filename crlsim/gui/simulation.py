from typing import Any

import numpy as np

from ..materials import Material
from ..models import Aperture, Detector, LensStack, RayBundle
from ..profiles import (
    gaussian_fit_fwhm,
    interpolated_fwhm,
    statistics,
    statistics2d,
    weighted_profile,
    weighted_profile2d,
)
from ..results import SimulationResult, WavefrontResult
from ..simulator import Simulator
from ..sources import Source
from ..thickness_errors import resolve_thickness_error
from ..wavefront import simulate_wavefront_adaptive


def build_domain_configuration(
    data: dict[str, Any],
) -> tuple[Source, list[LensStack], list[Aperture], Detector]:
    dimension = 1 if data["mode"] == "1D" else 2
    spatial_size = np.asarray((data["size_x"], data["size_y"])[:dimension]) * 1e-6
    angular_size = np.asarray((data["div_x"], data["div_y"])[:dimension]) * 1e-6
    spatial_limit = data["spatial_bound"] * 1e-6
    angular_limit = data["div_bound"] * 1e-6
    divergence = data["divergence_kind"]
    if divergence == "collimated":
        divergence = "uniform"
        angular_size[:] = 0.0
    source = Source(
        z=data["source_z"],
        dimension=dimension,
        spatial=data["spatial_kind"],
        size=spatial_size,
        divergence=divergence,
        angular_size=angular_size,
        spatial_bounds=np.tile(
            (-spatial_limit, spatial_limit), (dimension, 1)
        ).tolist(),
        angular_bounds=np.tile(
            (-angular_limit, angular_limit), (dimension, 1)
        ).tolist(),
    )
    stacks = []
    for item in data["stacks"]:
        if not item["enabled"]:
            continue
        stacks.append(
            LensStack(
                z=item["location"],
                material=Material.preset(item["material"]),
                count=item["count"],
                radius=item["radius"] * 1e-3,
                aperture=item["aperture"] * 1e-3,
                aperture_y=item["aperture_y"] * 1e-3,
                aperture_shape=item["aperture_shape"],
                thickness_error=resolve_thickness_error(
                    item["error_files"],
                    item["error_pixel_x_um"] * 1e-6,
                    item["error_pixel_y_um"] * 1e-6,
                    item["error_unit"],
                    item["error_mode"],
                    item["error_phase"],
                    item["count"],
                    item["error_dataset"] or None,
                ),
                apex_thickness=item["apex"] * 1e-3,
                pitch=item["pitch"] * 1e-3,
                shape=item["shape"],
                axis="x" if dimension == 1 else item["axis"],
            )
        )
    apertures = [
        Aperture(
            item["location"],
            item["shape"],
            item["size_x"] * 1e-3,
            item["size_y"] * 1e-3,
            item["offset_x"] * 1e-3,
            item["offset_y"] * 1e-3,
        )
        for item in data["apertures"]
        if item["enabled"]
    ]
    return source, stacks, apertures, Detector(data["detector_z"])


def source_boundary(kind: str, size: float, bound: float) -> float:
    if kind in ("point", "collimated"):
        return 0.0
    if kind == "uniform":
        return min(size, bound)
    return min(3.0 * size, bound)


def angular_statistics(angle: np.ndarray, weight: np.ndarray) -> dict[str, Any]:
    valid = np.all(np.isfinite(angle), axis=1) & (weight > 0)
    values = angle[valid]
    weights = weight[valid]
    if not len(values):
        return {
            "angular_centroid": np.full(angle.shape[1], np.nan),
            "angular_sigma": np.full(angle.shape[1], np.nan),
            "angular_rms": np.full(angle.shape[1], np.nan),
        }
    total = np.sum(weights)
    centroid = np.sum(values * weights[:, None], axis=0) / total
    sigma = np.sqrt(
        np.sum((values - centroid) ** 2 * weights[:, None], axis=0) / total
    )
    rms = np.sqrt(np.sum(values**2 * weights[:, None], axis=0) / total)
    if angle.shape[1] == 1:
        centroid = float(centroid[0])
        sigma = float(sigma[0])
        rms = float(rms[0])
    result = {
        "angular_centroid": centroid,
        "angular_sigma": sigma,
        "angular_rms": rms,
    }
    for axis in range(angle.shape[1]):
        centers, profile, _ = weighted_profile(values[:, axis], weights, bins=256)
        result[f"angular_fwhm_{('x', 'y')[axis]}"] = interpolated_fwhm(
            centers, profile
        )
        result[f"angular_gaussian_fwhm_{('x', 'y')[axis]}"] = gaussian_fit_fwhm(
            centers, profile
        )
    return result


def add_stack_focus_statistics(result: Any, data: dict[str, Any]) -> None:
    focal_positions = result.metadata.get("focal_positions", [])
    if not isinstance(focal_positions, list):
        raise RuntimeError("Invalid focal-position results")
    for focal in focal_positions:
        if not isinstance(focal, dict) or not isinstance(focal.get("focus_m"), dict):
            continue
        label_value = str(focal["label"])
        try:
            active_index = int(label_value.removeprefix("stack_"))
            active_labels = [
                f"CRL{index + 1}"
                for index, row in enumerate(data["stacks"])
                if row["enabled"]
            ]
            label = "+".join(active_labels[: active_index + 1])
        except ValueError:
            label = label_value.replace("stack_", "Stack ")
        for axis, position in focal["focus_m"].items():
            result.stats[f"{label} focus {axis}"] = position


def calculate_one(data: dict[str, Any]) -> SimulationResult | WavefrontResult:
    source, stacks, apertures, detector = build_domain_configuration(data)
    if data["engine"] == "wavefront":
        wave_result = simulate_wavefront_adaptive(
            source,
            stacks,
            apertures,
            detector,
            data["energy"],
            data["wave_points"],
            data["wave_window"] * 1e-3,
        )
        wave_result.stats["engine"] = "Coherent Fresnel wavefront"
        wave_result.stats["transmission"] = wave_result.transmission
        add_stack_focus_statistics(wave_result, data)
        return wave_result
    result: SimulationResult = Simulator(data["energy"]).run(
        source,
        stacks,
        detector,
        data["ray_count"],
        data["seed"],
        apertures=apertures,
    )
    boundary_count = 401 * source.dimension
    boundary_positions = np.zeros((boundary_count, source.dimension))
    boundary_angles = np.zeros((boundary_count, source.dimension))
    for axis_index in range(source.dimension):
        start = axis_index * 401
        stop = start + 401
        angular_boundary = source_boundary(
            data["divergence_kind"],
            data["div_x"] if axis_index == 0 else data["div_y"],
            data["div_bound"],
        )
        boundary_angles[start:stop, axis_index] = np.linspace(
            -angular_boundary, angular_boundary, 401
        )
    boundary_bundle = RayBundle(
        boundary_positions * 1e-6,
        boundary_angles * 1e-6,
        np.ones(boundary_count),
    )
    boundary_result = Simulator(data["energy"]).run(
        boundary_bundle,
        stacks,
        detector,
        source_plane=data["source_z"],
        apertures=apertures,
    )
    result.metadata["boundary_z"] = boundary_result.trajectory.z
    for axis_index, axis_name in enumerate(("x", "y")[: source.dimension]):
        start = axis_index * 401
        stop = start + 401
        lower = []
        upper = []
        for position, weight in zip(
            boundary_result.trajectory.position,
            boundary_result.trajectory.weight,
            strict=False,
        ):
            surviving = weight[start:stop] > 0
            values = position[start:stop, axis_index][surviving]
            lower.append(float(np.min(values)) if len(values) else np.nan)
            upper.append(float(np.max(values)) if len(values) else np.nan)
        result.metadata[f"boundary_lower_{axis_name}"] = lower
        result.metadata[f"boundary_upper_{axis_name}"] = upper
    bundle = result.detector
    if data["mode"] == "1D":
        centers, profile, _ = weighted_profile(
            bundle.position[:, 0], bundle.weight, data["bins_x"]
        )
        result.profile = profile
        result.profile_coordinates = centers
        result.stats = statistics(
            bundle.position[:, 0],
            bundle.weight,
            data["bins_x"],
            result.initial_weight,
            result.aperture_loss,
            result.absorption_loss,
        )
        result.stats.update(angular_statistics(bundle.angle, bundle.weight))
    else:
        profile, xedges, yedges = weighted_profile2d(
            bundle.position[:, 0],
            bundle.position[:, 1],
            bundle.weight,
            (data["bins_x"], data["bins_y"]),
        )
        result.profile = profile.T
        result.profile_extent = (xedges[0], xedges[-1], yedges[0], yedges[-1])
        result.stats = statistics2d(
            bundle.position,
            bundle.weight,
            result.initial_weight,
            result.aperture_loss,
            result.absorption_loss,
        )
        x_centers = 0.5 * (xedges[:-1] + xedges[1:])
        y_centers = 0.5 * (yedges[:-1] + yedges[1:])
        x_profile = np.sum(profile, axis=1)
        y_profile = np.sum(profile, axis=0)
        result.stats.update(
            {
                "x_fwhm": interpolated_fwhm(x_centers, x_profile),
                "y_fwhm": interpolated_fwhm(y_centers, y_profile),
                "x_gaussian_fwhm": gaussian_fit_fwhm(x_centers, x_profile),
                "y_gaussian_fwhm": gaussian_fit_fwhm(y_centers, y_profile),
            }
        )
        result.stats.update(angular_statistics(bundle.angle, bundle.weight))
    result.stats["acceptance_fraction"] = result.metadata["acceptance_fraction"]
    result.stats["transmission_within_acceptance"] = result.metadata[
        "transmission_within_acceptance"
    ]
    result.stats["attenuation_model"] = result.metadata["attenuation_model"]
    result.stats["mu_total_m_inv"] = result.metadata["mu_total_m_inv"]
    add_stack_focus_statistics(result, data)
    return result


def calculate_all_detectors(data: dict[str, Any]) -> list[Any]:
    completed = []
    for detector in data["detectors"]:
        detector_data = {
            **data,
            "detector_z": detector["location"],
            "bins_x": detector["bins_x"],
            "bins_y": detector["bins_y"],
        }
        result = calculate_one(detector_data)
        if result is None:
            raise RuntimeError("Detector calculation did not produce a result")
        completed.append(result)
    return completed
