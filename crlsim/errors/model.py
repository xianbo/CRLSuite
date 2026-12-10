from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class ThicknessSamples:
    thickness_m: np.ndarray
    gradient_x: np.ndarray
    gradient_y: np.ndarray


@dataclass(frozen=True)
class ThicknessMap:
    thickness_m: np.ndarray
    pixel_size_x_m: float
    pixel_size_y_m: float
    source_path: str
    dataset_name: str

    def __post_init__(self) -> None:
        data = np.asarray(self.thickness_m, dtype=float)
        if data.ndim == 1:
            data = data[None, :]
        if data.ndim != 2 or data.shape[1] < 2 or data.shape[0] < 1:
            raise ValueError("thickness error profile must be a 1D or 2D array")
        if not np.isfinite(self.pixel_size_x_m) or self.pixel_size_x_m <= 0:
            raise ValueError("thickness error X pixel size must be positive")
        if not np.isfinite(self.pixel_size_y_m) or self.pixel_size_y_m <= 0:
            raise ValueError("thickness error Y pixel size must be positive")
        valid = np.isfinite(data)
        if not np.any(valid):
            raise ValueError("thickness error map has no finite samples")
        if not np.all(valid):
            nearest = distance_transform_edt(
                ~valid, return_distances=False, return_indices=True
            )
            data = data[tuple(nearest)]
        object.__setattr__(self, "thickness_m", data)

    @property
    def x_m(self) -> np.ndarray:
        count = self.thickness_m.shape[1]
        return np.asarray((np.arange(count) - (count - 1) / 2.0) * self.pixel_size_x_m)

    @property
    def y_m(self) -> np.ndarray:
        count = self.thickness_m.shape[0]
        return np.asarray((np.arange(count) - (count - 1) / 2.0) * self.pixel_size_y_m)

    def sample(self, x_m: np.ndarray, y_m: np.ndarray) -> ThicknessSamples:
        x = np.asarray(x_m, dtype=float)
        y = np.asarray(y_m, dtype=float)
        x, y = np.broadcast_arrays(x, y)
        if self.thickness_m.shape[0] == 1:
            gradient_x = np.gradient(
                self.thickness_m[0], self.pixel_size_x_m, edge_order=2
            )
            thickness = np.interp(
                x.ravel(), self.x_m, self.thickness_m[0], left=0.0, right=0.0
            ).reshape(x.shape)
            sampled_gradient_x = np.interp(
                x.ravel(), self.x_m, gradient_x, left=0.0, right=0.0
            ).reshape(x.shape)
            return ThicknessSamples(
                thickness,
                sampled_gradient_x,
                np.zeros_like(sampled_gradient_x),
            )
        gradient_y, gradient_x = np.gradient(
            self.thickness_m,
            self.pixel_size_y_m,
            self.pixel_size_x_m,
            edge_order=2,
        )
        points = np.column_stack((y.ravel(), x.ravel()))

        def interpolate(values: np.ndarray) -> np.ndarray:
            interpolator = RegularGridInterpolator(
                (self.y_m, self.x_m),
                values,
                method="linear",
                bounds_error=False,
                fill_value=0.0,
            )
            return np.asarray(interpolator(points)).reshape(x.shape)

        return ThicknessSamples(
            interpolate(self.thickness_m),
            interpolate(gradient_x),
            interpolate(gradient_y),
        )


@dataclass(frozen=True)
class ResolvedThicknessError:
    maps: tuple[ThicknessMap, ...]
    scale: float
    mode: str
    phase_relation: str

    def sample(self, x_m: np.ndarray, y_m: np.ndarray) -> ThicknessSamples:
        shape = np.broadcast_shapes(np.shape(x_m), np.shape(y_m))
        thickness = np.zeros(shape, dtype=float)
        gradient_x = np.zeros(shape, dtype=float)
        gradient_y = np.zeros(shape, dtype=float)
        for error_map in self.maps:
            samples = error_map.sample(x_m, y_m)
            thickness += samples.thickness_m
            gradient_x += samples.gradient_x
            gradient_y += samples.gradient_y
        return ThicknessSamples(
            thickness * self.scale,
            gradient_x * self.scale,
            gradient_y * self.scale,
        )

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "phase_relation": self.phase_relation,
            "scale": self.scale,
            "files": [error_map.source_path for error_map in self.maps],
            "datasets": [error_map.dataset_name for error_map in self.maps],
        }
