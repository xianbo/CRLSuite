import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..wavefront import normalize_wave_points

STACK_DEFAULTS = {
    "location": "2.0",
    "material": "Be",
    "shape": "parabolic",
    "count": "10",
    "radius": "0.05",
    "aperture": "0.5",
    "aperture_y": "0.5",
    "aperture_shape": "elliptical",
    "apex": "0.03",
    "pitch": "0.08",
    "axis": "2D",
    "enabled": "true",
    "error_files": "",
    "error_dataset": "thickness_residual",
    "error_pixel_x_um": "1.0",
    "error_pixel_y_um": "1.0",
    "error_unit": "µm",
    "error_mode": "stack",
    "error_phase": "out_of_phase",
}

APERTURE_DEFAULTS = {
    "location": "1.0",
    "shape": "rectangular",
    "size_x": "1.0",
    "size_y": "1.0",
    "offset_x": "0.0",
    "offset_y": "0.0",
    "enabled": "true",
}

DETECTOR_DEFAULTS = {"location": "10.0", "bins_x": "256", "bins_y": "256"}


@dataclass(frozen=True)
class PreparedConfiguration:
    values: dict[str, Any]
    detectors: list[dict[str, Any]]
    optics: list[tuple[str, dict[str, Any]]]


def number(
    raw: str, name: str, positive: bool = False, integer: bool = False
) -> float | int:
    raw = raw.strip()
    try:
        value = int(raw) if integer else float(raw)
    except ValueError as exc:
        label = name.replace("_", " ").title()
        raise ValueError(f"{label} must be a number") from exc
    if not math.isfinite(value) or positive and value <= 0:
        raise ValueError(f"{name.replace('_', ' ')} must be a positive number")
    return value


def stack_values(rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    output = []
    for index, row in enumerate(rows):
        try:
            item: dict[str, Any] = {key: value.strip() for key, value in row.items()}
            for key in (
                "location",
                "radius",
                "aperture",
                "aperture_y",
                "apex",
                "pitch",
            ):
                item[key] = float(item[key])
            item["count"] = float(item["count"])
            item["error_pixel_x_um"] = float(item["error_pixel_x_um"])
            item["error_pixel_y_um"] = float(item["error_pixel_y_um"])
            item["error_files"] = [
                path for path in item["error_files"].split("|") if path
            ]
            if item["shape"] == "cylindrical":
                item["shape"] = "parabolic"
            if item["axis"] == "both":
                item["axis"] = "2D"
            item["enabled"] = item["enabled"].lower() == "true"
            if (
                item["count"] < 0.5
                or not np.isclose(item["count"] * 2.0, round(item["count"] * 2.0))
                or item["radius"] <= 0
                or item["aperture"] <= 0
                or item["aperture_y"] <= 0
                or item["pitch"] <= 0
                or item["error_files"]
                and (item["error_pixel_x_um"] <= 0 or item["error_pixel_y_um"] <= 0)
            ):
                raise ValueError
            output.append(item)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Stack {index + 1} contains an invalid value") from exc
    return output


def aperture_values(rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    output = []
    for index, row in enumerate(rows):
        try:
            item: dict[str, Any] = {key: value.strip() for key, value in row.items()}
            for key in ("location", "size_x", "size_y", "offset_x", "offset_y"):
                item[key] = float(item[key])
            item["enabled"] = item["enabled"].lower() == "true"
            if item["size_x"] <= 0 or item["size_y"] <= 0:
                raise ValueError
            output.append(item)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Aperture {index + 1} contains an invalid value") from exc
    return output


def detector_values(rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    values = []
    for index, row in enumerate(rows):
        try:
            item = {
                "location": float(row["location"]),
                "bins_x": int(row["bins_x"]),
                "bins_y": int(row["bins_y"]),
            }
            if item["bins_x"] <= 0 or item["bins_y"] <= 0:
                raise ValueError
            values.append(item)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Detector {index + 1} contains an invalid value") from exc
    return values


def build_configuration(
    values: Mapping[str, str],
    stacks: Sequence[Mapping[str, str]],
    apertures: Sequence[Mapping[str, str]],
    detectors: Sequence[Mapping[str, str]],
    optic_order: Sequence[tuple[str, int]],
) -> dict[str, Any]:
    stack_data = stack_values(stacks)
    aperture_data = aperture_values(apertures)
    detector_data = detector_values(detectors)
    optics = [
        {"type": kind, **(stack_data if kind == "stack" else aperture_data)[index]}
        for kind, index in optic_order
    ]
    requested_wave_points = int(
        number(values["wave_points"], "wave_points", True, True)
    )
    wave_points = normalize_wave_points(requested_wave_points)
    data = {
        "mode": values["mode"],
        "energy": number(values["energy"], "energy", True),
        "engine": values["engine"],
        "wave_points": wave_points,
        "wave_window": number(values["wave_window"], "wave_window", True),
        "spatial_kind": values["spatial_kind"],
        "size_x": 0.0
        if values["spatial_kind"] == "point"
        else number(values["size_x"], "size_x", True),
        "size_y": 0.0
        if values["spatial_kind"] == "point"
        else number(values["size_y"], "size_y", True),
        "spatial_bound": number(values["spatial_bound"], "spatial_bound", True),
        "divergence_kind": values["divergence_kind"],
        "div_x": 0.0
        if values["divergence_kind"] == "collimated"
        else number(values["div_x"], "div_x"),
        "div_y": 0.0
        if values["divergence_kind"] == "collimated"
        else number(values["div_y"], "div_y"),
        "div_bound": number(values["div_bound"], "div_bound", True),
        "source_z": number(values["source_z"], "source_z"),
        "ray_count": number(values["ray_count"], "ray_count", True, True),
        "seed": number(values["seed"], "seed", integer=True),
        "detector_z": detector_data[0]["location"],
        "bins_x": detector_data[0]["bins_x"],
        "bins_y": detector_data[0]["bins_y"],
        "detectors": detector_data,
        "stacks": stack_data,
        "apertures": aperture_data,
        "optics": optics,
    }
    if any(item["location"] <= 0 for item in detector_data):
        raise ValueError("Every detector location must be greater than zero")
    return data


def _normalized_stack(stack: Mapping[str, Any]) -> dict[str, Any]:
    source = deepcopy(dict(stack))
    result = {**STACK_DEFAULTS, **source}
    if result["error_files"] in (None, "[]"):
        result["error_files"] = []
    result["aperture_y"] = source.get("aperture_y", result["aperture"])
    if result["shape"] == "cylindrical":
        result["shape"] = "parabolic"
    if result["axis"] == "both":
        result["axis"] = "2D"
    return result


def _normalized_aperture(aperture: Mapping[str, Any]) -> dict[str, Any]:
    return {**APERTURE_DEFAULTS, **deepcopy(dict(aperture))}


def validate_configuration_rows(
    detectors: Sequence[Mapping[str, Any]],
    optics: Sequence[tuple[str, Mapping[str, Any]]],
) -> None:
    for detector in detectors:
        try:
            if float(detector["location"]) <= 0:
                raise ValueError
            if int(detector["bins_x"]) <= 0 or int(detector["bins_y"]) <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid detector in configuration") from exc
    stack_count = 0
    for kind, optic in optics:
        required = (
            ("location", "count", "radius", "aperture", "apex", "pitch")
            if kind == "stack"
            else ("location", "size_x", "size_y", "offset_x", "offset_y")
        )
        text_required = ("material", "shape", "axis") if kind == "stack" else ("shape",)
        try:
            values = {key: float(optic[key]) for key in required}
            if any(not str(optic[key]).strip() for key in text_required):
                raise ValueError
            if kind == "stack":
                aperture_y = float(optic.get("aperture_y", optic["aperture"]))
                aperture_shape = str(optic.get("aperture_shape", "elliptical"))
                stack_count += 1
                if (
                    values["count"] < 0.5
                    or any(values[key] <= 0 for key in ("radius", "aperture", "pitch"))
                    or aperture_y <= 0
                ):
                    raise ValueError
                if aperture_shape not in ("elliptical", "rectangular"):
                    raise ValueError
            elif values["size_x"] <= 0 or values["size_y"] <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {kind} in configuration") from exc
    if stack_count == 0:
        raise ValueError("Configuration requires at least one CRL stack")


def prepare_configuration(data: Mapping[str, Any]) -> PreparedConfiguration:
    if not isinstance(data, dict):
        raise ValueError("Configuration must be an object")
    stacks = data.get("stacks")
    if not isinstance(stacks, list) or not stacks:
        raise ValueError("Configuration requires at least one CRL stack")
    detector_data = data.get("detectors")
    if isinstance(detector_data, list) and detector_data:
        if not all(isinstance(detector, dict) for detector in detector_data):
            raise ValueError("Invalid detector in configuration")
        detectors = [deepcopy(detector) for detector in detector_data]
    else:
        detectors = [
            {
                "location": data.get("detector_z", 10.0),
                "bins_x": data.get("bins_x", 256),
                "bins_y": data.get("bins_y", 256),
            }
        ]
    optics = data.get("optics")
    prepared_optics = []
    if isinstance(optics, list):
        for optic in optics:
            if not isinstance(optic, dict):
                raise ValueError("Invalid optic in configuration")
            kind = optic.get("type")
            if kind not in ("stack", "aperture"):
                raise ValueError("Invalid optic type in configuration")
            normalized = (
                _normalized_stack(optic)
                if kind == "stack"
                else _normalized_aperture(optic)
            )
            prepared_optics.append((kind, normalized))
        if not any(kind == "stack" for kind, _ in prepared_optics):
            raise ValueError("Configuration requires at least one CRL stack")
    else:
        for stack in stacks:
            if not isinstance(stack, dict):
                raise ValueError("Invalid CRL stack in configuration")
            prepared_optics.append(("stack", _normalized_stack(stack)))
        for aperture in data.get("apertures", []):
            if not isinstance(aperture, dict):
                raise ValueError("Invalid aperture in configuration")
            prepared_optics.append(("aperture", _normalized_aperture(aperture)))
    validate_configuration_rows(detectors, prepared_optics)
    return PreparedConfiguration(deepcopy(dict(data)), detectors, prepared_optics)
