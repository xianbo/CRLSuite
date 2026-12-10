import numpy as np

from ..models import Detector, LensStack
from ..sources import Source


def _lens_events(
    stacks: list[LensStack], energy_keV: float
) -> list[tuple[float, int, LensStack, float, float]]:
    events: list[tuple[float, int, LensStack, float, float]] = []
    for stack_index, stack in enumerate(stacks):
        delta = stack.material.optical_constants(energy_keV).delta
        for lens_index, z in enumerate(stack.centers):
            events.append(
                (
                    float(z),
                    stack_index,
                    stack,
                    stack.surface_factor(lens_index),
                    delta,
                )
            )
    events.sort(key=lambda event: event[0])
    return events


def _drift_matrices(matrices: np.ndarray, distance: float) -> np.ndarray:
    drift = np.array(((1.0, distance), (0.0, 1.0)))
    return np.asarray([drift @ matrix for matrix in matrices])


def _active_axes(source: Source, stack: LensStack) -> tuple[int, ...]:
    active: tuple[int, ...] = tuple(range(source.dimension))
    if source.dimension > 1 and stack.axis in ("x", "y"):
        active = (0,) if stack.axis == "x" else (1,)
    return active


def _apply_lens(
    matrices: np.ndarray,
    source: Source,
    stack: LensStack,
    factor: float,
    delta: float,
) -> tuple[int, ...]:
    lens = np.array(((1.0, 0.0), (-2.0 * delta * factor / stack.radius, 1.0)))
    active = _active_axes(source, stack)
    for index in active:
        matrices[index] = lens @ matrices[index]
    return active


def magnification(
    source: Source,
    stacks: list[LensStack],
    detector: Detector,
    energy_keV: float,
) -> np.ndarray:
    matrices = np.repeat(np.eye(2)[None, :, :], source.dimension, axis=0)
    current_z = source.z
    for z, _, stack, factor, delta in _lens_events(stacks, energy_keV):
        if z >= detector.z:
            break
        matrices = _drift_matrices(matrices, z - current_z)
        _apply_lens(matrices, source, stack, factor, delta)
        current_z = z
    matrices = _drift_matrices(matrices, detector.z - current_z)
    return np.asarray(matrices[:, 0, 0])


def stack_focal_positions(
    source: Source, stacks: list[LensStack], energy_keV: float
) -> list[dict[str, object]]:
    matrices = np.repeat(np.eye(2)[None, :, :], source.dimension, axis=0)
    events = _lens_events(stacks, energy_keV)
    last_element = {
        stack_index: stack.element_count - 1
        for stack_index, stack in enumerate(stacks)
    }
    current_z = source.z
    focal_positions = []
    powered_axes = np.zeros(source.dimension, dtype=bool)
    seen_counts = {index: 0 for index in range(len(stacks))}
    for z, stack_index, stack, factor, delta in events:
        matrices = _drift_matrices(matrices, z - current_z)
        active = _apply_lens(matrices, source, stack, factor, delta)
        for axis in active:
            powered_axes[axis] = True
        if seen_counts[stack_index] == last_element[stack_index]:
            focus = {}
            for axis, name in enumerate(("x", "y")[: source.dimension]):
                d = matrices[axis, 1, 1]
                focus[name] = (
                    float(z - matrices[axis, 0, 1] / d)
                    if powered_axes[axis] and d != 0
                    else np.nan
                )
            focal_positions.append(
                {"label": f"stack_{stack_index}", "z_m": z, "focus_m": focus}
            )
        seen_counts[stack_index] += 1
        current_z = z
    return focal_positions
