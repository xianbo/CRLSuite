from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np

from ..profiles import profile_crop_slice
from .theme import BLUE, INK, MUTED


def format_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{value:.5g}"
    if isinstance(value, np.ndarray):
        return np.array2string(
            value,
            precision=5,
            suppress_small=False,
            separator=", ",
            max_line_width=30,
        )
    return str(value)


def format_statistic(key: str, value: Any) -> str:
    array = (
        np.asarray(value) if isinstance(value, (np.ndarray, list, tuple)) else None
    )
    if key.startswith("angular_"):
        scaled = array * 1e6 if array is not None else float(value) * 1e6
        return f"{format_value(scaled)} µrad"
    if key.startswith("wavefront_divergence_"):
        return f"{format_value(float(value) * 1e6)} µrad"
    if key.startswith("wavefront_virtual_source_"):
        return f"{format_value(value)} m"
    if key in {
        "centroid",
        "sigma",
        "rms",
        "fwhm",
        "gaussian_fwhm",
        "x_fwhm",
        "y_fwhm",
        "x_gaussian_fwhm",
        "y_gaussian_fwhm",
    }:
        scaled = array * 1e6 if array is not None else float(value) * 1e6
        return f"{format_value(scaled)} µm"
    if key == "principal_rms":
        return f"{format_value(np.asarray(value) * 1e6)} µm"
    if key == "encircled_radii":
        return ", ".join(
            f"{fraction:g}: {radius * 1e6:.5g} µm"
            for fraction, radius in value.items()
        )
    if key == "covariance":
        return f"{format_value(np.asarray(value) * 1e12)} µm²"
    if key == "wave_pixel_size":
        return f"{format_value(float(value) * 1e6)} µm"
    if key.endswith(" focus x") or key.endswith(" focus y"):
        return f"{format_value(value)} m"
    return format_value(value)


def detector_statistics_text(result: Any, mode: str) -> str:
    stats = getattr(result, "stats", None) if result is not None else None
    hidden_2d_stats = {
        "covariance",
        "correlation",
        "principal_rms",
        "principal_axes",
    }
    hidden_stats = {
        "attenuation_model",
        "mu_total_m_inv",
        "encircled_radii",
        "weight",
    }
    if stats is None:
        return "No simulation results"
    if isinstance(stats, dict):
        return "\n".join(
            "{}: {}".format(
                str(key).replace("_", " ").title(),
                format_statistic(str(key), value),
            )
            for key, value in stats.items()
            if key not in hidden_stats
            and not (mode == "2D" and key in hidden_2d_stats)
        )
    if is_dataclass(stats):
        return "\n".join(
            "{}: {}".format(
                item.name.replace("_", " ").title(),
                format_value(getattr(stats, item.name)),
            )
            for item in fields(stats)
        )
    entries = (
        [
            (key, value)
            for key, value in vars(stats).items()
            if not key.startswith("_")
        ]
        if hasattr(stats, "__dict__")
        else [("Result", stats)]
    )
    return "\n".join(
        "{}: {}".format(key.replace("_", " ").title(), format_value(value))
        for key, value in entries
    )


def all_detector_statistics_text(results: list[Any], locations: list[str]) -> str:
    sections = []
    keys = (
        "fwhm",
        "gaussian_fwhm",
        "x_fwhm",
        "y_fwhm",
        "x_gaussian_fwhm",
        "y_gaussian_fwhm",
        "transmission",
        "acceptance_fraction",
        "transmission_within_acceptance",
        "angular_fwhm_x",
        "angular_fwhm_y",
        "angular_gaussian_fwhm_x",
        "angular_gaussian_fwhm_y",
        "wavefront_divergence_fwhm_x",
        "wavefront_divergence_fwhm_y",
        "wavefront_divergence_gaussian_fwhm_x",
        "wavefront_divergence_gaussian_fwhm_y",
    )
    for index, result in enumerate(results):
        stats = result.stats or {}
        lines = [f"Detector {index + 1} ({locations[index]} m)"]
        for key in keys:
            if key in stats:
                lines.append(
                    f"{key.replace('_', ' ').title()}: "
                    f"{format_statistic(key, stats[key])}"
                )
        sections.append("\n".join(lines))
    if results:
        focus_stats = results[-1].stats or {}
        focus_lines = [
            f"{key.replace('_', ' ').title()}: {format_statistic(key, value)}"
            for key, value in focus_stats.items()
            if " focus " in key
        ]
        if focus_lines:
            sections.append("Stack Foci\n" + "\n".join(focus_lines))
    return "\n\n".join(sections)


def draw_result(
    result: Any,
    data: dict[str, Any],
    ax: Any,
    right_ax: Any,
    bottom_ax: Any,
    corner_ax: Any,
) -> str:
    ax.clear()
    right_ax.clear()
    bottom_ax.clear()
    corner_ax.clear()
    corner_ax.axis("off")
    is_2d = data["mode"] == "2D"
    right_ax.set_visible(is_2d)
    bottom_ax.set_visible(is_2d)
    corner_ax.set_visible(is_2d)
    profile = getattr(result, "profile", None) if result is not None else None
    if profile is None:
        ax.text(
            0.5,
            0.5,
            "Run Calculate to display the profile",
            ha="center",
            va="center",
            color=MUTED,
            transform=ax.transAxes,
        )
    else:
        array = np.asarray(profile)
        if data["mode"] == "2D" or array.ndim == 2:
            image = array if array.ndim == 2 else np.atleast_2d(array)
            raw_extent = result.profile_extent or (
                0,
                image.shape[1],
                0,
                image.shape[0],
            )
            extent = np.asarray(raw_extent) * 1e6
            x_slice = profile_crop_slice(image)
            y_slice = profile_crop_slice(image.T)
            x_step = (extent[1] - extent[0]) / image.shape[1]
            y_step = (extent[3] - extent[2]) / image.shape[0]
            full_x = extent[0] + (np.arange(image.shape[1]) + 0.5) * x_step
            full_y = extent[2] + (np.arange(image.shape[0]) + 0.5) * y_step
            image = image[y_slice, x_slice]
            x_centers = full_x[x_slice]
            y_centers = full_y[y_slice]
            display_extent = (
                x_centers[0],
                x_centers[-1],
                y_centers[0],
                y_centers[-1],
            )
            ax.imshow(
                image,
                origin="lower",
                aspect="auto",
                cmap="magma",
                extent=display_extent,
            )
            x_integrated = np.sum(image, axis=0)
            y_integrated = np.sum(image, axis=1)
            bottom_ax.plot(x_centers, x_integrated, color=BLUE)
            bottom_ax.fill_between(x_centers, x_integrated, color=BLUE, alpha=0.12)
            right_ax.plot(y_integrated, y_centers, color=BLUE)
            right_ax.fill_betweenx(y_centers, y_integrated, color=BLUE, alpha=0.12)
            bottom_ax.set_xlabel("X (µm)")
            bottom_ax.set_ylabel("ΣY", fontsize=8)
            right_ax.set_xlabel("ΣX", fontsize=8)
            bottom_ax.tick_params(labelsize=7)
            right_ax.tick_params(labelsize=7)
            ax.tick_params(labelbottom=False)
            right_ax.tick_params(labelleft=False)
            ax.set_xlabel("X (µm)")
            ax.set_ylabel("Y (µm)")
        else:
            line = array.ravel()
            coordinate = (
                np.asarray(
                    getattr(result, "profile_coordinates", np.arange(line.size))
                )
                * 1e6
            )
            crop = profile_crop_slice(line)
            line = line[crop]
            coordinate = coordinate[crop]
            ax.plot(coordinate, line, color=BLUE, linewidth=1.7)
            ax.fill_between(coordinate, line, color=BLUE, alpha=0.12)
            peak = float(np.max(line)) if len(line) else 0.0
            if peak > 0:
                ax.set_ylim(0.0, peak * 1.08)
            if len(coordinate) > 1:
                ax.set_xlim(float(coordinate[0]), float(coordinate[-1]))
            ax.set_xlabel("Position (µm)")
            ax.set_ylabel("Intensity")
            right_ax.set_visible(False)
            bottom_ax.set_visible(False)
            corner_ax.set_visible(False)
    if is_2d:
        right_ax.set_visible(True)
        bottom_ax.set_visible(True)
        corner_ax.set_visible(True)
        corner_ax.axis("off")
    ax.set_title(
        "Detector profile",
        loc="left",
        color=INK,
        fontsize=11,
        fontweight="semibold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    return detector_statistics_text(result, data["mode"])
