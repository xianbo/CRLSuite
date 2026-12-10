from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .models import RayBundle


@dataclass
class Trajectory:
    z: np.ndarray
    position: np.ndarray
    angle: np.ndarray
    weight: np.ndarray
    labels: tuple[str, ...]


@dataclass
class SimulationResult:
    source: RayBundle
    detector: RayBundle
    detector_z: float
    trajectory: Trajectory
    envelope: dict[str, np.ndarray]
    focus: dict[str, float]
    initial_weight: float
    aperture_loss: float
    absorption_loss: float
    metadata: dict[str, object] = field(default_factory=dict)
    profile: np.ndarray | None = None
    stats: dict[str, object] | None = None
    profile_coordinates: np.ndarray | None = None
    profile_extent: tuple[float, float, float, float] | None = None


@dataclass
class WavefrontResult:
    profile: np.ndarray
    coordinates_x: np.ndarray
    coordinates_y: np.ndarray | None
    detector_z: float
    stats: dict[str, object]
    transmission: float
    metadata: dict[str, object] = field(default_factory=dict)
    profile_coordinates: np.ndarray | None = None
    profile_extent: tuple[float, float, float, float] | None = None
