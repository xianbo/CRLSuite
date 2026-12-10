import math
from typing import Any

from matplotlib.figure import Figure

from .schematic import draw_schematic_axis


def _report_number(value, scale):
    return "—" if value is None else f"{float(value) * scale:.5g}"


def _draw_report_tables(axis, tables):
    required_rows = sum(len(rows) + 1 for _, _, rows in tables)
    row_height = min(0.042, 0.82 / max(required_rows, 1))
    title_height = min(0.032, row_height * 0.8)
    section_gap = min(0.018, row_height * 0.45)
    top = 1.0
    for title, headers, rows in tables:
        axis.text(
            0.0,
            top,
            title,
            fontsize=9,
            fontweight="semibold",
            ha="left",
            va="top",
            transform=axis.transAxes,
        )
        table_height = row_height * (len(rows) + 1)
        table_top = top - title_height
        table = axis.table(
            cellText=rows,
            colLabels=headers,
            cellLoc="center",
            bbox=(0.0, table_top - table_height, 1.0, table_height),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        for cell in table.get_celld().values():
            cell.set_height(row_height)
        top = table_top - table_height - section_gap


def _focus_sort_key(name):
    numbers = []
    for part in str(name).split("+"):
        suffix = part.rsplit("CRL", 1)[-1]
        numbers.append(int(suffix) if suffix.isdigit() else math.inf)
    return numbers, str(name)


def _report_parameter_tables(data):
    source_headers = ["Energy (keV)", "z (m)", "Spatial", "X size (µm)"]
    source_row = [
        f"{data['energy']:.6g}",
        f"{data['source_z']:.6g}",
        data["spatial_kind"],
        f"{data['size_x']:.6g}",
    ]
    if data["mode"] == "2D":
        source_headers.append("Y size (µm)")
        source_row.append(f"{data['size_y']:.6g}")
    source_headers.extend(["Divergence", "X div. (µrad)"])
    source_row.extend([data["divergence_kind"], f"{data['div_x']:.6g}"])
    if data["mode"] == "2D":
        source_headers.append("Y div. (µrad)")
        source_row.append(f"{data['div_y']:.6g}")
    crl_rows = []
    for index, stack in enumerate(data["stacks"]):
        aperture_y = stack.get("aperture_y", stack["aperture"])
        aperture_shape = stack.get("aperture_shape", "elliptical")
        crl_rows.append(
            [
                f"CRL{index + 1}",
                f"{stack['location']:.5g}",
                "On" if stack["enabled"] else "Off",
                stack["axis"],
                stack["material"],
                stack["shape"],
                f"{stack['count']:.5g}",
                f"{stack['radius']:.5g}",
                f"{stack['aperture']:.5g}",
                f"{aperture_y:.5g}",
                aperture_shape,
                f"{stack['apex']:.5g}",
                f"{stack['pitch']:.5g}",
            ]
        )
    tables = [
        ("Source", source_headers, [source_row]),
        (
            "CRLs",
            [
                "CRL",
                "z (m)",
                "State",
                "Axis",
                "Material",
                "Shape",
                "N",
                "R (mm)",
                "Ap. X (mm)",
                "Ap. Y (mm)",
                "Ap. shape",
                "Apex (mm)",
                "Pitch (mm)",
            ],
            crl_rows,
        ),
    ]
    aperture_rows = []
    for index, aperture in enumerate(data["apertures"]):
        aperture_rows.append(
            [
                f"A{index + 1}",
                f"{aperture['location']:.5g}",
                "On" if aperture["enabled"] else "Off",
                aperture["shape"],
                f"{aperture['size_x']:.5g}",
                f"{aperture['size_y']:.5g}",
                f"{aperture['offset_x']:.5g}",
                f"{aperture['offset_y']:.5g}",
            ]
        )
    if aperture_rows:
        tables.append(
            (
                "Apertures",
                [
                    "Aperture",
                    "z (m)",
                    "State",
                    "Shape",
                    "X size (mm)",
                    "Y size (mm)",
                    "X offset (mm)",
                    "Y offset (mm)",
                ],
                aperture_rows,
            )
        )
    return tables


def _report_results_table(data, results, detector_positions):
    headers = ["Item", "Position (m)", "X FWHM (µm)", "X Gauss (µm)"]
    headers += ["X div. FWHM (µrad)", "X div. Gauss (µrad)"]
    headers += ["Acceptance", "T within acceptance"]
    if data["mode"] == "2D":
        headers += [
            "Y FWHM (µm)",
            "Y Gauss (µm)",
            "Y div. FWHM (µrad)",
            "Y div. Gauss (µrad)",
        ]
    rows = []
    for index, (result, position) in enumerate(
        zip(results, detector_positions, strict=True)
    ):
        stats = result.stats or {}
        row = [
            f"Detector {index + 1}",
            _report_number(position, 1.0),
            _report_number(
                stats.get("fwhm" if data["mode"] == "1D" else "x_fwhm"), 1e6
            ),
            _report_number(
                stats.get(
                    "gaussian_fwhm"
                    if data["mode"] == "1D"
                    else "x_gaussian_fwhm"
                ),
                1e6,
            ),
            _report_number(
                stats.get(
                    "angular_fwhm_x",
                    stats.get("wavefront_divergence_fwhm_x"),
                ),
                1e6,
            ),
            _report_number(
                stats.get(
                    "angular_gaussian_fwhm_x",
                    stats.get("wavefront_divergence_gaussian_fwhm_x"),
                ),
                1e6,
            ),
            _report_number(stats.get("acceptance_fraction"), 1.0),
            _report_number(stats.get("transmission_within_acceptance"), 1.0),
        ]
        if data["mode"] == "2D":
            row += [
                _report_number(stats.get("y_fwhm"), 1e6),
                _report_number(stats.get("y_gaussian_fwhm"), 1e6),
                _report_number(
                    stats.get(
                        "angular_fwhm_y",
                        stats.get("wavefront_divergence_fwhm_y"),
                    ),
                    1e6,
                ),
                _report_number(
                    stats.get(
                        "angular_gaussian_fwhm_y",
                        stats.get("wavefront_divergence_gaussian_fwhm_y"),
                    ),
                    1e6,
                ),
            ]
        rows.append(row)
    return "Results", headers, rows


def _report_focus_table(data, result):
    focus_stats = result.stats or {}
    stack_names = sorted(
        {key.split(" focus ", 1)[0] for key in focus_stats if " focus " in key},
        key=_focus_sort_key,
    )
    headers = ["CRL combination", "X focus (m)"]
    if data["mode"] == "2D":
        headers.append("Y focus (m)")
    rows = []
    for stack_name in stack_names:
        row = [
            stack_name,
            _report_number(focus_stats.get(f"{stack_name} focus x"), 1.0),
        ]
        if data["mode"] == "2D":
            row.append(
                _report_number(focus_stats.get(f"{stack_name} focus y"), 1.0)
            )
        rows.append(row)
    return "CRL Focus Positions", headers, rows


def build_report_figure(
    data: dict[str, Any],
    results: list[Any],
    detector_positions: list[Any],
    selected_detector: int,
    fallback_schematic_result: Any,
) -> Figure:
    report = Figure(figsize=(12, 10), dpi=150, constrained_layout=True)
    grid = report.add_gridspec(2, 1, height_ratios=(3, 4))
    if data["mode"] == "2D":
        subgrid = grid[0].subgridspec(2, 1)
        layout_axes = [
            report.add_subplot(subgrid[0]),
            report.add_subplot(subgrid[1]),
        ]
    else:
        layout_axes = [report.add_subplot(grid[0])]
    draw_schematic_axis(
        data,
        selected_detector,
        results,
        fallback_schematic_result,
        layout_axes[0],
        "x",
    )
    if len(layout_axes) == 2:
        draw_schematic_axis(
            data,
            selected_detector,
            results,
            fallback_schematic_result,
            layout_axes[1],
            "y",
        )
    table_axis = report.add_subplot(grid[1])
    table_axis.axis("off")
    tables = _report_parameter_tables(data)
    tables.append(_report_results_table(data, results, detector_positions))
    focus_table = _report_focus_table(data, results[-1])
    if focus_table[2]:
        tables.append(focus_table)
    _draw_report_tables(table_axis, tables)
    return report
