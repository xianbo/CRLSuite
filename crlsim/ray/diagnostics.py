from typing import Any

import numpy as np

from ..models import RayBundle, Trajectory


def envelope(trajectory: Trajectory) -> dict[str, np.ndarray]:
    centroid = []
    sigma = []
    for position, weight in zip(
        trajectory.position, trajectory.weight, strict=False
    ):
        total = np.sum(weight)
        if total <= 0:
            centroid.append(np.full(position.shape[1], np.nan))
            sigma.append(np.full(position.shape[1], np.nan))
        else:
            mean = np.sum(position * weight[:, None], axis=0) / total
            centroid.append(mean)
            sigma.append(
                np.sqrt(
                    np.sum((position - mean) ** 2 * weight[:, None], axis=0) / total
                )
            )
    centroid_array = np.asarray(centroid)
    sigma_array = np.asarray(sigma)
    return {
        "z": trajectory.z.copy(),
        "centroid": centroid_array,
        "sigma": sigma_array,
        "lower": centroid_array - sigma_array,
        "upper": centroid_array + sigma_array,
    }


def focus(bundle: RayBundle, z: float) -> dict[str, float]:
    result = {}
    names = ("x", "y")
    valid = bundle.weight > 0
    for axis in range(bundle.dimension):
        position = bundle.position[valid, axis]
        angle = bundle.angle[valid, axis]
        weight = bundle.weight[valid]
        if np.sum(weight) <= 0:
            result[names[axis]] = np.nan
            continue
        mean_position = np.average(position, weights=weight)
        mean_angle = np.average(angle, weights=weight)
        variance_angle = np.average((angle - mean_angle) ** 2, weights=weight)
        covariance = np.average(
            (position - mean_position) * (angle - mean_angle), weights=weight
        )
        result[names[axis]] = (
            float(z - covariance / variance_angle) if variance_angle > 0 else np.nan
        )
    return result


def focal_positions(trajectory: Trajectory) -> list[dict[str, Any]]:
    positions = []
    last_by_stack = {}
    for index, label in enumerate(trajectory.labels):
        if not label.startswith("stack_"):
            continue
        stack_label = label.split("_lens_", 1)[0]
        last_by_stack[stack_label] = index
    for stack_label, index in last_by_stack.items():
        bundle = RayBundle(
            trajectory.position[index],
            trajectory.angle[index],
            trajectory.weight[index],
        )
        positions.append(
            {
                "label": stack_label,
                "z_m": float(trajectory.z[index]),
                "focus_m": focus(bundle, trajectory.z[index]),
            }
        )
    return positions
