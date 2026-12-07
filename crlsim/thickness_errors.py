from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

_UNIT_SCALE = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
}
_DATASET_ALIASES = ("thickness_residual", "residual_thickness")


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


def load_thickness_map(
    path: str | Path,
    pixel_size_x_m: float,
    pixel_size_y_m: float,
    thickness_unit: str,
    dataset_name: str | None = None,
) -> ThicknessMap:
    source_path = Path(path).expanduser().resolve()
    if thickness_unit not in _UNIT_SCALE:
        raise ValueError(f"unsupported thickness error unit: {thickness_unit}")
    suffix = source_path.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        with h5py.File(source_path, "r") as handle:
            candidates = (dataset_name,) if dataset_name else _DATASET_ALIASES
            selected = next(
                (name for name in candidates if name and name in handle), None
            )
            if selected is None:
                names = ", ".join(name for name in candidates if name)
                raise ValueError(f"thickness error dataset not found: {names}")
            data = np.asarray(handle[selected], dtype=float)
            if "mask" in handle and np.shape(handle["mask"]) == data.shape:
                data = np.where(np.asarray(handle["mask"], dtype=bool), data, np.nan)
    elif suffix in (".csv", ".txt", ".dat"):
        selected = "text_data"
        text = source_path.read_text(encoding="utf-8", errors="ignore")
        first_line = text.splitlines()[0]
        delimiter = "," if "," in first_line else None
        try:
            data = np.asarray(
                np.loadtxt(source_path, delimiter=delimiter, dtype=float), dtype=float
            )
        except ValueError as exc:
            raise ValueError(
                "thickness error text file must contain only numeric values"
            ) from exc
        data = np.squeeze(data)
        if data.ndim not in (1, 2):
            raise ValueError("thickness error text data must be a 1D or 2D array")
        if data.ndim == 2 and data.shape[1] == 3:
            data, pixel_size_x_m, pixel_size_y_m = _xyz_to_grid(data)
            selected = "xyz_text_data"
    else:
        raise ValueError(
            "unsupported thickness error file type; use HDF5, CSV, TXT, or DAT"
        )
    return ThicknessMap(
        data * _UNIT_SCALE[thickness_unit],
        float(pixel_size_x_m),
        float(pixel_size_y_m),
        str(source_path),
        selected,
    )


def _xyz_to_grid(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    x = np.unique(values[:, 0])
    y = np.unique(values[:, 1])
    if len(x) < 2 or len(y) < 2 or len(x) * len(y) != len(values):
        raise ValueError("XYZ thickness data must form a complete 2D grid")
    dx = np.diff(x)
    dy = np.diff(y)
    if not np.allclose(dx, dx[0], rtol=1e-6, atol=0.0) or not np.allclose(
        dy, dy[0], rtol=1e-6, atol=0.0
    ):
        raise ValueError("XYZ thickness coordinates must be uniformly spaced")
    x_indices = np.searchsorted(x, values[:, 0])
    y_indices = np.searchsorted(y, values[:, 1])
    grid = np.full((len(y), len(x)), np.nan)
    grid[y_indices, x_indices] = values[:, 2]
    if np.any(~np.isfinite(grid)):
        raise ValueError("XYZ thickness data contains missing or duplicate grid points")
    return grid, float(dx[0]), float(dy[0])


def resolve_thickness_error(
    paths: list[str] | tuple[str, ...],
    pixel_size_x_m: float,
    pixel_size_y_m: float,
    thickness_unit: str,
    mode: str,
    phase_relation: str,
    lens_count: float,
    dataset_name: str | None = None,
) -> ResolvedThicknessError | None:
    clean_paths = tuple(path for path in paths if str(path).strip())
    if not clean_paths:
        return None
    if mode not in ("stack", "single_lens"):
        raise ValueError("thickness error mode must be stack or single_lens")
    if phase_relation not in ("out_of_phase", "in_phase"):
        raise ValueError("thickness error phase relation is invalid")
    if mode == "stack" and len(clean_paths) != 1:
        raise ValueError("stack thickness error requires exactly one file")
    maps = tuple(
        load_thickness_map(
            path,
            pixel_size_x_m,
            pixel_size_y_m,
            thickness_unit,
            dataset_name,
        )
        for path in clean_paths
    )
    scale = 1.0
    if mode == "single_lens" and len(maps) < lens_count:
        ratio = lens_count / len(maps)
        scale = np.sqrt(ratio) if phase_relation == "out_of_phase" else ratio
    return ResolvedThicknessError(maps, float(scale), mode, phase_relation)
