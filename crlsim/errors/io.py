from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from .model import ResolvedThicknessError, ThicknessMap

_UNIT_SCALE = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
}
_DATASET_ALIASES = ("thickness_residual", "residual_thickness")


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
