from typing import Any

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.patches import Rectangle as PlotRectangle
from matplotlib.path import Path as PlotPath

from .theme import BLUE, MUTED, RED


def merge_schematic_envelope(
    schematic_result, detector_results, axis_name, data
):
    results = detector_results or [schematic_result]
    farthest = max(results, key=lambda result: result.detector_z)
    z = np.asarray(farthest.metadata["boundary_z"], dtype=float)
    lower = np.asarray(farthest.metadata[f"boundary_lower_{axis_name}"], dtype=float)
    upper = np.asarray(farthest.metadata[f"boundary_upper_{axis_name}"], dtype=float)
    points = list(zip(z.tolist(), lower.tolist(), upper.tolist(), strict=False))
    for result in results:
        detector_z = float(result.detector_z)
        result_z = np.asarray(result.metadata["boundary_z"], dtype=float)
        detector_index = int(np.argmin(np.abs(result_z - detector_z)))
        result_lower = np.asarray(
            result.metadata[f"boundary_lower_{axis_name}"], dtype=float
        )
        result_upper = np.asarray(
            result.metadata[f"boundary_upper_{axis_name}"], dtype=float
        )
        points = [point for point in points if not np.isclose(point[0], detector_z)]
        points.append(
            (
                detector_z,
                float(result_lower[detector_index]),
                float(result_upper[detector_index]),
            )
        )
    if data["engine"] == "wavefront":
        source_z = float(data["source_z"])
        points = [point for point in points if not np.isclose(point[0], source_z)]
        points.append((source_z, 0.0, 0.0))
    points.sort(key=lambda point: point[0])
    merged = tuple(np.asarray(values) for values in zip(*points, strict=False))
    return merged[0], merged[1] * 1e6, merged[2] * 1e6


def insert_focus_crossings(
    boundary_z, lower, upper, focal_positions, axis_name, data
):
    points = list(
        zip(boundary_z.tolist(), lower.tolist(), upper.tolist(), strict=False)
    )
    active_positions = sorted(
        [item["location"] for item in data["stacks"] if item["enabled"]]
        + [item["location"] for item in data["apertures"] if item["enabled"]]
    )
    for focal in focal_positions:
        if not isinstance(focal, dict):
            continue
        stack_z = float(focal.get("z_m", np.nan))
        focus_values = focal.get("focus_m", {})
        if not isinstance(focus_values, dict):
            continue
        focus_z = float(focus_values.get(axis_name, np.nan))
        if not np.isfinite(focus_z) or focus_z <= stack_z:
            continue
        next_optic = min(
            (
                position
                for position in active_positions
                if position > stack_z + 1e-9
            ),
            default=np.inf,
        )
        if focus_z >= next_optic or focus_z > float(np.max(boundary_z)):
            continue
        points.append((focus_z, 0.0, 0.0))
    points.sort(key=lambda point: point[0])
    return tuple(np.asarray(values) for values in zip(*points, strict=False))


def schematic_label_positions(items, zmin, zmax):
    span = max(zmax - zmin, 1e-9)
    minimum_gap = span * 0.12
    shift = span * 0.065
    positions = {}
    ordered = sorted(items, key=lambda item: item[2])
    cluster: list[tuple[str, int, float]] = []
    for item in ordered:
        if cluster and item[2] - cluster[-1][2] >= minimum_gap:
            for offset_index, clustered in enumerate(cluster):
                centered = offset_index - (len(cluster) - 1) / 2
                positions[(clustered[0], clustered[1])] = (
                    clustered[2] + centered * shift,
                    offset_index % 2,
                )
            cluster = []
        cluster.append(item)
    for offset_index, clustered in enumerate(cluster):
        centered = offset_index - (len(cluster) - 1) / 2
        positions[(clustered[0], clustered[1])] = (
            clustered[2] + centered * shift,
            offset_index % 2,
        )
    return positions


def schematic_annotation(ax, label_x, lane, element_x, text, ymax, color):
    shifted = not np.isclose(label_x, element_x)
    ax.annotate(
        text,
        xy=(element_x, ymax * 0.74),
        xytext=(label_x, ymax * (1.08 + 0.16 * lane)),
        color=color,
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="semibold",
        clip_on=False,
        arrowprops=(
            {"arrowstyle": "-", "color": color, "linewidth": 0.8}
            if shifted
            else None
        ),
    )


def draw_schematic_axis(
    data: dict[str, Any],
    selected_detector: int,
    detector_results: list[Any],
    fallback_result: Any,
    ax: Any,
    axis_name: str,
    detector_artists: list[Any] | None = None,
) -> None:
    ax.clear()
    schematic_result = (
        max(detector_results, key=lambda result: result.detector_z)
        if detector_results
        else fallback_result
    )
    detectors = data["detectors"]
    detector = detectors[selected_detector]["location"]
    source_z = data["source_z"]
    active_stacks = [item for item in data["stacks"] if item["enabled"]]
    locations = [item["location"] for item in data["stacks"]]
    zmax = max([item["location"] for item in detectors] + [1.0] + locations) * 1.08
    zmin = min(source_z, 0.0)
    margin = max((zmax - zmin) * 0.03, 0.01)
    ax.set_xlim(zmin - margin, zmax)
    envelope = max(data[f"size_{axis_name}"], 0.05)
    slope = data[f"div_{axis_name}"] * 0.025
    zpoints = [source_z]
    upper = [envelope]
    focus_marks = []
    last_z = source_z
    for _index, item in sorted(
        enumerate(active_stacks), key=lambda pair: pair[1]["location"]
    ):
        z = item["location"]
        before = upper[-1] + slope * (z - last_z)
        zpoints.append(z)
        upper.append(before)
        powered = data["mode"] == "1D" or item["axis"] in ("2D", axis_name)
        power = (
            item["count"] / max(item["radius"], 1e-9) * 0.0008 if powered else 0.0
        )
        slope -= power * before
        if slope < 0:
            focus = z - before / slope
            if z < focus <= zmax * 1.3:
                focus_marks.append(focus)
        last_z = z
    zpoints.append(detector)
    upper.append(upper[-1] + slope * (detector - last_z))
    ax.fill_between(
        zpoints, upper, [-value for value in upper], color="#dce9fb", alpha=0.75
    )
    ax.plot(zpoints, upper, color=BLUE, linewidth=1.6)
    ax.plot(zpoints, [-value for value in upper], color=BLUE, linewidth=1.6)
    if schematic_result is not None and "boundary_z" in schematic_result.metadata:
        boundary_z, lower, boundary_upper = merge_schematic_envelope(
            schematic_result, detector_results, axis_name, data
        )
        boundary_z, lower, boundary_upper = insert_focus_crossings(
            boundary_z,
            lower,
            boundary_upper,
            schematic_result.metadata.get("focal_positions", []),
            axis_name,
            data,
        )
        for artist in list(ax.collections) + list(ax.lines):
            artist.remove()
        ax.fill_between(
            boundary_z,
            lower,
            boundary_upper,
            color="#dce9fb",
            alpha=0.35,
            interpolate=True,
        )
        ax.plot(boundary_z, boundary_upper, color=BLUE, linewidth=1.6)
        ax.plot(boundary_z, lower, color=BLUE, linewidth=1.6)
        ymax = max(float(np.nanmax(np.abs(np.r_[boundary_upper, lower]))), 0.1) * 1.5
        result_focus = getattr(schematic_result, "focus", {})
        axis_focus = result_focus.get(axis_name, np.nan)
        focus_marks = [axis_focus] if np.isfinite(axis_focus) else []
    ax.axhline(0, color="#aab3c2", linewidth=0.8)
    ax.plot(source_z, 0, marker="o", color="#25845b", markersize=6)
    aperture_um = [
        item["aperture" if axis_name == "x" else "aperture_y"] * 1000.0
        for item in data["stacks"]
    ]
    if schematic_result is not None and "boundary_z" in schematic_result.metadata:
        beam_values = np.r_[lower, boundary_upper]
        finite_beam_values = beam_values[np.isfinite(beam_values)]
        beam_half_height = (
            float(np.max(np.abs(finite_beam_values)))
            if len(finite_beam_values)
            else 0.1
        )
    else:
        beam_half_height = max(max(abs(value) for value in upper), 0.1)
    lens_half_height = max(aperture_um, default=0.0) * 0.5
    aperture_extent = max(
        (
            abs(item[f"offset_{axis_name}"]) * 1000.0
            + item[f"size_{axis_name}"] * 500.0
            for item in data["apertures"]
        ),
        default=0.0,
    )
    ymax = max(
        beam_half_height * 1.15,
        lens_half_height * 1.15,
        aperture_extent * 1.15,
        0.1,
    )
    label_items = [("source", 0, source_z)]
    label_items.extend(
        ("crl", index, item["location"]) for index, item in enumerate(data["stacks"])
    )
    label_items.extend(
        ("aperture", index, item["location"])
        for index, item in enumerate(data["apertures"])
    )
    label_items.extend(
        ("detector", index, item["location"])
        for index, item in enumerate(detectors)
    )
    label_x = schematic_label_positions(label_items, zmin, zmax)
    source_label_x, source_lane = label_x[("source", 0)]
    schematic_annotation(
        ax,
        source_label_x,
        source_lane,
        source_z,
        f"Source\n{source_z:.4g} m",
        ymax,
        "#25845b",
    )
    for index, item in enumerate(data["stacks"]):
        z = item["location"]
        height = item["aperture" if axis_name == "x" else "aperture_y"] * 1000.0
        enabled = item["enabled"]
        powered = data["mode"] == "1D" or item["axis"] in ("2D", axis_name)
        half_width = zmax * 0.008
        waist = half_width * 0.22
        half_height = height * 0.5
        lens_path = PlotPath(
            [
                (z - half_width, half_height),
                (z - waist, half_height * 0.45),
                (z - waist, -half_height * 0.45),
                (z - half_width, -half_height),
                (z + half_width, -half_height),
                (z + waist, -half_height * 0.45),
                (z + waist, half_height * 0.45),
                (z + half_width, half_height),
                (z - half_width, half_height),
            ],
            [
                PlotPath.MOVETO,
                PlotPath.CURVE4,
                PlotPath.CURVE4,
                PlotPath.CURVE4,
                PlotPath.LINETO,
                PlotPath.CURVE4,
                PlotPath.CURVE4,
                PlotPath.CURVE4,
                PlotPath.CLOSEPOLY,
            ],
        )
        patch = (
            PathPatch(lens_path)
            if powered
            else PlotRectangle((z - half_width, -half_height), 2 * half_width, height)
        )
        patch.set_facecolor("#7ba6e6" if enabled else "#c2c6cc")
        patch.set_edgecolor(BLUE if enabled else "#7b818a")
        patch.set_linewidth(1.2)
        patch.set_alpha(1.0 if enabled else 0.45)
        ax.add_patch(patch)
        crl_label_x, crl_lane = label_x[("crl", index)]
        schematic_annotation(
            ax,
            crl_label_x,
            crl_lane,
            z,
            f"CRL{index + 1}\n{z:.4g} m"
            if enabled
            else f"CRL{index + 1} hidden\n{z:.4g} m",
            ymax,
            color=MUTED if enabled else "#9aa0a8",
        )
    for index, item in enumerate(data["apertures"]):
        z = item["location"]
        height = item[f"size_{axis_name}"] * 1000.0
        enabled = item["enabled"]
        ax.add_patch(
            PlotRectangle(
                (z - zmax * 0.003, -height * 0.5),
                zmax * 0.006,
                height,
                facecolor="#31363f" if enabled else "#b6bac0",
                edgecolor="#111318" if enabled else "#7b818a",
                alpha=0.8 if enabled else 0.4,
            )
        )
        aperture_label_x, aperture_lane = label_x[("aperture", index)]
        schematic_annotation(
            ax,
            aperture_label_x,
            aperture_lane,
            z,
            f"A{index + 1}\n{z:.4g} m"
            if enabled
            else f"A{index + 1} hidden\n{z:.4g} m",
            ymax,
            color=MUTED,
        )
    for focus in focus_marks:
        ax.plot(focus, 0, marker="x", color="#6c3bbd", markersize=8)
    for detector_index, detector_item in enumerate(detectors):
        detector_z = detector_item["location"]
        selected = detector_index == selected_detector
        artist = ax.plot(
            [detector_z, detector_z],
            [-ymax * 0.72, ymax * 0.72],
            color=RED if selected else "#d77a1f",
            linewidth=3 if selected else 1.8,
            picker=8,
        )[0]
        if detector_artists is not None:
            detector_artists.append(artist)
        detector_label_x, detector_lane = label_x[("detector", detector_index)]
        schematic_annotation(
            ax,
            detector_label_x,
            detector_lane,
            detector_z,
            f"D{detector_index + 1}\n{detector_z:.4g} m",
            ymax,
            color=RED if selected else "#d77a1f",
        )
    ax.set_ylim(-ymax, ymax * 1.45)
    ax.set_xlabel("z (m)")
    ax.set_ylabel(f"{axis_name.upper()} envelope (µm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e8ebf0", linewidth=0.7)
