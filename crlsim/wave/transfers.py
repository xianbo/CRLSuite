import numpy as np

from ..geometry import (
    active_axes_and_radial2,
    detector_aperture_mask,
    explicit_aperture_mask,
    lens_aperture_mask,
    nominal_lens_geometry,
)
from ..models import Aperture, Detector, LensStack


def lens_transfer(
    axes: tuple[np.ndarray, ...],
    stack: LensStack,
    delta: float,
    mu: float,
    factor: float,
    wavelength: float,
) -> np.ndarray:
    grids = np.meshgrid(*axes, indexing="xy") if len(axes) == 2 else axes
    coordinates = tuple(grids)
    radial2, _ = active_axes_and_radial2(coordinates, stack.axis)
    inside = lens_aperture_mask(
        coordinates,
        stack.aperture,
        stack.resolved_aperture_y,
        stack.aperture_shape,
    )
    thickness, _ = nominal_lens_geometry(
        radial2, stack.shape, stack.radius, stack.apex_thickness, factor
    )
    if stack.shape == "spherical":
        inside &= radial2 < stack.radius**2
    wave_number = 2.0 * np.pi / wavelength
    return np.asarray(
        inside * np.exp(-0.5 * mu * thickness - 1j * wave_number * delta * thickness)
    )


def aperture_transfer(
    axes: tuple[np.ndarray, ...], aperture: Aperture
) -> np.ndarray:
    grids = np.meshgrid(*axes, indexing="xy") if len(axes) == 2 else axes
    return explicit_aperture_mask(
        tuple(grids),
        aperture.size_x,
        aperture.size_y,
        aperture.shape,
        aperture.offset_x,
        aperture.offset_y,
    )


def detector_transfer(
    axes: tuple[np.ndarray, ...], detector: Detector
) -> np.ndarray:
    grids = np.meshgrid(*axes, indexing="xy") if len(axes) == 2 else axes
    return detector_aperture_mask(tuple(grids), detector.aperture)
