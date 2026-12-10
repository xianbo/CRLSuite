import numpy as np

from .geometry import (
    active_axes_and_radial2,
    explicit_aperture_mask,
    lens_aperture_mask,
    nominal_lens_geometry,
)
from .models import Aperture, LensStack, RayBundle


def drift(bundle: RayBundle, distance: float) -> None:
    bundle.position += np.tan(bundle.angle) * distance


def _coordinates(
    bundle: RayBundle, stack: LensStack
) -> tuple[np.ndarray, tuple[int, ...]]:
    coordinates = tuple(bundle.position[:, index] for index in range(bundle.dimension))
    return active_axes_and_radial2(coordinates, stack.axis)


def apply_lens(
    bundle: RayBundle,
    stack: LensStack,
    delta: float,
    mu: float,
    surface_factor: float = 1.0,
) -> tuple[float, float]:
    assert bundle.alive is not None
    radial2, active = _coordinates(bundle, stack)
    before = float(np.sum(bundle.weight))
    coordinates = tuple(bundle.position[:, index] for index in range(bundle.dimension))
    inside = lens_aperture_mask(
        coordinates,
        stack.aperture,
        stack.resolved_aperture_y,
        stack.aperture_shape,
    )
    clipped = bundle.alive & ~inside
    bundle.alive[clipped] = False
    bundle.weight[clipped] = 0.0
    aperture_loss = before - float(np.sum(bundle.weight))
    valid = bundle.alive
    thickness, denominator = nominal_lens_geometry(
        radial2,
        stack.shape,
        stack.radius,
        stack.apex_thickness,
        surface_factor,
    )
    pre_absorption = float(np.sum(bundle.weight))
    bundle.weight[valid] *= np.exp(-mu * thickness[valid])
    absorption_loss = pre_absorption - float(np.sum(bundle.weight))
    for axis in active:
        bundle.angle[valid, axis] -= (
            2.0 * delta * bundle.position[valid, axis] / denominator[valid]
        )
    return aperture_loss, absorption_loss


def apply_thickness_error(bundle: RayBundle, stack: LensStack, delta: float) -> None:
    if stack.thickness_error is None:
        return
    assert bundle.alive is not None
    valid = bundle.alive
    x = bundle.position[:, 0]
    y = (
        bundle.position[:, 1]
        if bundle.dimension == 2
        else np.zeros(len(bundle.position))
    )
    error = stack.thickness_error.sample(x, y)
    bundle.angle[valid, 0] -= delta * error.gradient_x[valid]
    if bundle.dimension == 2:
        bundle.angle[valid, 1] -= delta * error.gradient_y[valid]


def apply_aperture(bundle: RayBundle, aperture: Aperture) -> float:
    assert bundle.alive is not None
    coordinates = tuple(bundle.position[:, index] for index in range(bundle.dimension))
    inside = explicit_aperture_mask(
        coordinates,
        aperture.size_x,
        aperture.size_y,
        aperture.shape,
        aperture.offset_x,
        aperture.offset_y,
    )
    rejected = bundle.alive & ~inside
    loss = float(np.sum(bundle.weight[rejected]))
    bundle.alive[rejected] = False
    bundle.weight[rejected] = 0.0
    return loss
