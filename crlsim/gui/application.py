import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..config_io import (
    append_history,
    load_configuration,
    load_history,
    save_configuration,
)
from ..export import save_hdf5
from .config_model import (
    APERTURE_DEFAULTS,
    DETECTOR_DEFAULTS,
    STACK_DEFAULTS,
    aperture_values,
    build_configuration,
    detector_values,
    number,
    prepare_configuration,
    stack_values,
    validate_configuration_rows,
)
from .controls import ControlsView
from .report import (
    _draw_report_tables,
    _focus_sort_key,
    _report_number,
    _report_parameter_tables,
    build_report_figure,
)
from .results_view import (
    all_detector_statistics_text,
    draw_result,
    format_statistic,
    format_value,
)
from .schematic import (
    draw_schematic_axis,
    insert_focus_crossings,
    merge_schematic_envelope,
    schematic_label_positions,
)
from .simulation import (
    add_stack_focus_statistics,
    angular_statistics,
    build_domain_configuration,
    calculate_all_detectors,
    calculate_one,
    source_boundary,
)
from .theme import BG, INK, PANEL, configure_style
from .theme import BLUE as _BLUE
from .theme import MUTED as _MUTED
from .theme import RED as _RED

BLUE = _BLUE
MUTED = _MUTED
RED = _RED

__all__ = ["CRLSuiteApp", "main"]


class CRLSuiteApp(tk.Tk):
    _report_number = staticmethod(_report_number)
    _focus_sort_key = staticmethod(_focus_sort_key)
    _report_parameter_tables = staticmethod(_report_parameter_tables)
    _draw_report_tables = staticmethod(_draw_report_tables)
    _insert_focus_crossings = staticmethod(insert_focus_crossings)
    _schematic_label_positions = staticmethod(schematic_label_positions)
    _validate_configuration_rows = staticmethod(validate_configuration_rows)
    _config = staticmethod(build_domain_configuration)
    _calculate_data = staticmethod(calculate_all_detectors)
    _calculate_one = staticmethod(calculate_one)
    _add_stack_focus_statistics = staticmethod(add_stack_focus_statistics)
    _source_boundary = staticmethod(source_boundary)
    _angular_statistics = staticmethod(angular_statistics)

    def __init__(self):
        super().__init__()
        self.title("CRL Suite")
        self.geometry("1800x1000")
        self.minsize(1120, 720)
        self.configure(background=BG)
        self.pending = None
        self.drag_detector = False
        self.result: Any = None
        self.stack_rows = []
        self.aperture_rows = []
        self.optic_rows = []
        self.detector_rows = []
        self.detector_results: list[Any] = []
        self.selected_detector = 0
        self._calculation_executor = ThreadPoolExecutor(max_workers=1)
        self._calculation_future: Future[list[Any]] | None = None
        self._calculation_job_id = 0
        self.vars = {}
        self.input_widgets = {}
        self.field_labels = {}
        self.error_label: ttk.Label
        self.history = load_history()
        self.last_mode = "1D"
        self.applying_configuration = False
        self.controls = ControlsView(self)
        self._style()
        self._layout()
        try:
            if not self.history:
                raise ValueError
            self._apply_configuration(self.history[0]["configuration"])
        except Exception:
            self.history = []
            self.add_stack()
            self.after(200, self.preview)

    def _style(self):
        configure_style(self)

    def _layout(self):
        header = ttk.Frame(self, style="Page.TFrame", padding=(20, 14, 20, 10))
        header.pack(fill="x")
        ttk.Label(header, text="CRL Suite", style="Heading.TLabel").pack(side="left")
        ttk.Label(
            header, text="Compound refractive lens simulation", style="Sub.TLabel"
        ).pack(side="left", padx=14, pady=(7, 0))
        self.status = ttk.Label(
            header,
            text="Ready",
            style="Sub.TLabel",
            anchor="w",
            width=18,
        )
        self.status.pack(side="left", padx=(12, 0), pady=(7, 0))
        self.calculate_button = ttk.Button(
            header,
            text="Calculate",
            style="Accent.TButton",
            command=lambda: self.calculate(False),
        )
        self.calculate_button.pack(side="right")
        self.cancel_button = ttk.Button(
            header,
            text="Cancel",
            command=self.cancel_calculation,
            state="disabled",
        )
        self.cancel_button.pack(side="right", padx=(0, 5))
        ttk.Button(header, text="Save", command=self.save_configuration).pack(
            side="right", padx=(0, 5)
        )
        ttk.Button(header, text="Generate Report", command=self.generate_report).pack(
            side="right", padx=(0, 5)
        )
        ttk.Button(header, text="Save Results", command=self.save_results).pack(
            side="right", padx=(0, 5)
        )
        ttk.Button(header, text="Load", command=self.load_configuration).pack(
            side="right", padx=(0, 5)
        )
        ttk.Button(header, text="Restore", command=self.restore_history).pack(
            side="right", padx=(0, 5)
        )
        self.history_var = tk.StringVar()
        self.history_combo = ttk.Combobox(
            header, textvariable=self.history_var, state="readonly", width=24
        )
        self.history_combo.pack(side="right", padx=(0, 5))
        self._refresh_history()
        self.control_body = ttk.Frame(self, style="Page.TFrame")
        self.control_body.pack(fill="x", padx=16, pady=(0, 10))
        self.card_column = 0
        self._source_card()
        self._optics_card()
        self._detector_card()
        output = ttk.Panedwindow(self, orient="horizontal")
        output.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        schematic_panel = ttk.Frame(output, style="Card.TFrame")
        output.add(schematic_panel, weight=3)
        result_panel = ttk.Panedwindow(output, orient="horizontal")
        output.add(result_panel, weight=2)
        profile_panel = ttk.Frame(result_panel, style="Card.TFrame")
        result_panel.add(profile_panel, weight=4)
        statistics_panel = ttk.Frame(result_panel, style="Card.TFrame", padding=8)
        result_panel.add(statistics_panel, weight=2)
        self.figure = Figure(
            figsize=(7, 6), dpi=100, facecolor=PANEL, constrained_layout=True
        )
        scheme_grid = self.figure.add_gridspec(2, 1, hspace=0.28)
        self.ax_scheme = self.figure.add_subplot(scheme_grid[0, 0])
        self.ax_scheme_y = self.figure.add_subplot(
            scheme_grid[1, 0], sharex=self.ax_scheme
        )
        schematic_toolbar = ttk.Frame(schematic_panel, style="Card.TFrame")
        schematic_toolbar.pack(fill="x", padx=6, pady=(6, 0))
        ttk.Button(
            schematic_toolbar,
            text="Save layout PNG",
            command=self.save_schematic_png,
        ).pack(side="right")
        self.canvas = FigureCanvasTkAgg(self.figure, master=schematic_panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self._plot_press)
        self.canvas.mpl_connect("motion_notify_event", self._plot_motion)
        self.canvas.mpl_connect("button_release_event", self._plot_release)
        self.profile_figure = Figure(
            figsize=(5, 3), dpi=100, facecolor=PANEL, constrained_layout=True
        )
        profile_grid = self.profile_figure.add_gridspec(
            2,
            2,
            width_ratios=(4, 1),
            height_ratios=(4, 1),
            hspace=0.05,
            wspace=0.05,
        )
        self.ax_profile = self.profile_figure.add_subplot(profile_grid[0, 0])
        self.ax_profile_right = self.profile_figure.add_subplot(
            profile_grid[0, 1], sharey=self.ax_profile
        )
        self.ax_profile_bottom = self.profile_figure.add_subplot(
            profile_grid[1, 0], sharex=self.ax_profile
        )
        self.ax_profile_corner = self.profile_figure.add_subplot(profile_grid[1, 1])
        self.ax_profile_corner.axis("off")
        profile_toolbar = ttk.Frame(profile_panel, style="Card.TFrame")
        profile_toolbar.pack(fill="x", padx=6, pady=(6, 0))
        self.detector_selector = ttk.Frame(profile_toolbar, style="Card.TFrame")
        self.detector_selector.pack(side="left")
        ttk.Button(
            profile_toolbar,
            text="Save profile PNG",
            command=self.save_profile_png,
        ).pack(side="right")
        self.profile_canvas = FigureCanvasTkAgg(
            self.profile_figure, master=profile_panel
        )
        self.profile_canvas.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(statistics_panel, text="Statistics", style="Section.TLabel").pack(
            anchor="w", pady=(0, 4)
        )
        text_frame = ttk.Frame(statistics_panel, style="Card.TFrame")
        text_frame.pack(fill="both", expand=True)
        statistics_scroll = ttk.Scrollbar(text_frame, orient="vertical")
        statistics_scroll.pack(side="right", fill="y")
        self.statistics_text = tk.Text(
            text_frame,
            wrap="word",
            relief="flat",
            borderwidth=0,
            background=PANEL,
            foreground=INK,
            font=("Segoe UI", 9),
            padx=3,
            pady=3,
            yscrollcommand=statistics_scroll.set,
            state="disabled",
        )
        self.statistics_text.pack(side="left", fill="both", expand=True)
        statistics_scroll.configure(command=self.statistics_text.yview)

    def _card(self, title, weight=1):
        return self.controls.card(title, weight)

    def _var(self, name, value):
        return self.controls.var(name, value)

    def _field(
        self, parent, label, name, default, row, column=0, width=12, options=None
    ):
        return self.controls.field(
            parent, label, name, default, row, column, width, options
        )

    def _source_card(self):
        return self.controls.source_card()

    def _optics_card(self):
        return self.controls.optics_card()

    def add_aperture(self, data=None):
        self.controls.add_aperture(data or dict(APERTURE_DEFAULTS))

    def _render_aperture_card(self, index, row, column):
        return self.controls.render_aperture_card(index, row, column)

    def toggle_aperture(self, index):
        row = self.aperture_rows[index]
        enabled = row["enabled"].get().lower() == "true"
        row["enabled"].set("false" if enabled else "true")
        self._render_optics()

    def remove_aperture(self, index):
        row = self.aperture_rows.pop(index)
        self.optic_rows = [
            item
            for item in self.optic_rows
            if not (item[0] == "aperture" and item[1] is row)
        ]
        self._render_optics()
        self.schedule_preview()

    def _detector_card(self):
        return self.controls.detector_card()

    def add_detector(self, data=None):
        self.controls.add_detector(data or dict(DETECTOR_DEFAULTS))

    def _render_detectors(self):
        return self.controls.render_detectors()

    def remove_detector(self, index):
        self.detector_rows.pop(index)
        self.selected_detector = max(
            0, min(self.selected_detector, len(self.detector_rows) - 1)
        )
        self._invalidate_results()
        self._render_detectors()
        self._refresh_detector_selector()
        self.schedule_preview()

    def _detector_values(self):
        return detector_values(self._snapshot_rows(self.detector_rows))

    def add_stack(self, data=None, index=None):
        self.controls.add_stack({**STACK_DEFAULTS, **(data or {})}, index)

    def _render_optics(self):
        return self.controls.render_optics()

    def _render_stack_card(self, index, row, column):
        return self.controls.render_stack_card(index, row, column)

    def _remove_error_profile(self, index):
        self.stack_rows[index]["error_files"].set("")
        self._render_optics()
        self.schedule_preview()

    def _open_error_profile_dialog(self, index):
        return self.controls.open_error_profile_dialog(index)

    def move_optic(self, index, delta):
        target = index + delta
        if 0 <= target < len(self.optic_rows):
            self.optic_rows[index], self.optic_rows[target] = (
                self.optic_rows[target],
                self.optic_rows[index],
            )
            self._render_optics()
            self.schedule_preview()

    def toggle_stack(self, index):
        row = self.stack_rows[index]
        enabled = row["enabled"].get().lower() == "true"
        row["enabled"].set("false" if enabled else "true")
        self._render_optics()
        self.schedule_preview()

    def duplicate_stack(self, index):
        source = self.stack_rows[index]
        self.add_stack({key: value.get() for key, value in source.items()}, index + 1)
        duplicate = self.stack_rows[index + 1]
        self.optic_rows.remove(("stack", duplicate))
        optic_index = next(
            i for i, item in enumerate(self.optic_rows) if item[1] is source
        )
        self.optic_rows.insert(optic_index + 1, ("stack", duplicate))
        self._render_optics()

    def remove_stack(self, index):
        if len(self.stack_rows) > 1:
            row = self.stack_rows.pop(index)
            self.optic_rows = [item for item in self.optic_rows if item[1] is not row]
            self._render_optics()
            self.schedule_preview()

    def _changed(self, *args):
        if self.applying_configuration:
            return
        if self._calculation_future is not None:
            self.cancel_calculation()
        self._invalidate_results()
        mode_variable = self.vars.get("mode")
        points_variable = self.vars.get("wave_points")
        if mode_variable is not None and points_variable is not None:
            mode = mode_variable.get()
            self._update_source_field_labels()
            if mode != self.last_mode:
                self.last_mode = mode
                is_1d = mode == "1D"
                for name in ("size_y", "div_y"):
                    widget = self.input_widgets.get(name)
                    if widget is not None:
                        widget.configure(state="disabled" if is_1d else "normal")
                if hasattr(self, "stack_holder"):
                    self._render_optics()
                if hasattr(self, "detector_holder"):
                    self._render_detectors()
        self.schedule_preview()

    def _invalidate_results(self):
        self.result = None
        self.detector_results = []
        self.selected_detector = max(
            0, min(self.selected_detector, len(self.detector_rows) - 1)
        )

    def _update_source_field_labels(self):
        return self.controls.update_source_field_labels()

    def schedule_preview(self):
        if self.applying_configuration:
            return
        if self.pending is not None:
            self.after_cancel(self.pending)
        self.pending = self.after(450, self.preview)

    def _number(self, name, positive=False, integer=False):
        return number(self.vars[name].get(), name, positive, integer)

    @staticmethod
    def _snapshot_rows(rows):
        return [{key: value.get() for key, value in row.items()} for row in rows]

    def _stack_values(self):
        return stack_values(self._snapshot_rows(self.stack_rows))

    def _aperture_values(self):
        return aperture_values(self._snapshot_rows(self.aperture_rows))

    def _inputs(self):
        values = {name: variable.get() for name, variable in self.vars.items()}
        stack_rows = self._snapshot_rows(self.stack_rows)
        aperture_rows = self._snapshot_rows(self.aperture_rows)
        detector_rows = self._snapshot_rows(self.detector_rows)
        optic_order = []
        for kind, row in self.optic_rows:
            rows = self.stack_rows if kind == "stack" else self.aperture_rows
            optic_order.append((kind, rows.index(row)))
        data = build_configuration(
            values, stack_rows, aperture_rows, detector_rows, optic_order
        )
        if str(data["wave_points"]) != values["wave_points"].strip():
            self.applying_configuration = True
            try:
                self.vars["wave_points"].set(str(data["wave_points"]))
            finally:
                self.applying_configuration = False
        return data

    def _refresh_history(self):
        labels = [entry.get("timestamp", "Unknown") for entry in self.history]
        self.history_combo.configure(values=labels)
        if labels:
            self.history_combo.current(0)

    def _apply_configuration(self, data):
        prepared = prepare_configuration(data)
        self.applying_configuration = True
        try:
            for name, variable in self.vars.items():
                if name in prepared.values and name not in (
                    "stacks",
                    "apertures",
                    "optics",
                ):
                    variable.set(str(prepared.values[name]))
            self.stack_rows.clear()
            self.aperture_rows.clear()
            self.optic_rows.clear()
            self.detector_rows.clear()
            for detector in prepared.detectors:
                self.add_detector(detector)
            for kind, optic in prepared.optics:
                values = {
                    key: value if key == "error_files" else str(value)
                    for key, value in optic.items()
                    if key != "type"
                }
                if kind == "aperture":
                    self.add_aperture(values)
                else:
                    self.add_stack(values)
        finally:
            self.applying_configuration = False
        self._invalidate_results()
        self._render_optics()
        self._render_detectors()
        self.schedule_preview()

    def save_configuration(self):
        try:
            data = self._inputs()
            selected = filedialog.asksaveasfilename(
                parent=self,
                title="Save CRL configuration",
                defaultextension=".json",
                filetypes=(("JSON configuration", "*.json"),),
            )
            if selected:
                save_configuration(Path(selected), data)
                self.status.configure(text="Configuration saved")
        except Exception as exc:
            self._show_error(exc)

    def load_configuration(self):
        try:
            selected = filedialog.askopenfilename(
                parent=self,
                title="Load CRL configuration",
                filetypes=(("JSON configuration", "*.json"),),
            )
            if selected:
                self._apply_configuration(load_configuration(Path(selected)))
                self.status.configure(text="Configuration loaded")
        except Exception as exc:
            self._show_error(exc)

    def save_results(self):
        try:
            if self.result is None:
                raise ValueError("Run Calculate before saving results")
            selected = filedialog.asksaveasfilename(
                parent=self,
                title="Save CRLSuite results",
                defaultextension=".h5",
                filetypes=(("HDF5 results", "*.h5"), ("HDF5 results", "*.hdf5")),
            )
            if selected:
                results = self.detector_results or [self.result]
                if len(results) == 1:
                    save_hdf5(Path(selected), self._inputs(), results[0])
                else:
                    from ..export import save_hdf5_multiple

                    save_hdf5_multiple(Path(selected), self._inputs(), results)
                self.status.configure(text="Results saved")
        except Exception as exc:
            self._show_error(exc)

    def generate_report(self):
        try:
            results = self.detector_results or ([self.result] if self.result else [])
            if not results:
                raise ValueError("Run Calculate before generating a report")
            selected = filedialog.asksaveasfilename(
                parent=self,
                title="Save CRLSuite report",
                defaultextension=".png",
                filetypes=(("PNG image", "*.png"),),
            )
            if not selected:
                return
            data = self._inputs()
            detector_positions = [
                detector["location"] for detector in data["detectors"][: len(results)]
            ]
            report = build_report_figure(
                data,
                results,
                detector_positions,
                self.selected_detector,
                results[-1],
            )
            report.savefig(selected, dpi=300, bbox_inches="tight", facecolor=PANEL)
            self.status.configure(text="Report saved")
        except Exception as exc:
            self._show_error(exc)

    def _save_figure(self, figure, title):
        selected = filedialog.asksaveasfilename(
            parent=self,
            title=title,
            defaultextension=".png",
            filetypes=(("PNG image", "*.png"),),
        )
        if selected:
            figure.savefig(selected, dpi=300, bbox_inches="tight", facecolor=PANEL)
            self.status.configure(text="Image saved")

    def save_schematic_png(self):
        try:
            self._save_figure(self.figure, "Save schematic image")
        except Exception as exc:
            self._show_error(exc)

    def save_profile_png(self):
        try:
            self._save_figure(self.profile_figure, "Save profile image")
        except Exception as exc:
            self._show_error(exc)

    def restore_history(self):
        try:
            index = self.history_combo.current()
            if index < 0 or index >= len(self.history):
                raise ValueError("Select a history entry to restore")
            self._apply_configuration(self.history[index]["configuration"])
            self.status.configure(text="History restored")
        except Exception as exc:
            self._show_error(exc)

    def preview(self):
        self.pending = None
        try:
            data = self._inputs()
            self.error_label.configure(text="")
            self.status.configure(text="Preview")
            self._draw_schematic(data)
            self._draw_result(self.result, data)
            if self.detector_results:
                self._draw_all_statistics()
        except Exception as exc:
            self._show_error(exc)

    def calculate(self, automatic=False):
        try:
            data = self._inputs()
        except Exception as exc:
            self._show_error(exc)
            return
        self.cancel_calculation(update_status=False)
        self._calculation_job_id += 1
        job_id = self._calculation_job_id
        self.calculate_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.error_label.configure(text="")
        self.status.configure(text="Calculating…")
        future = self._calculation_executor.submit(calculate_all_detectors, data)
        self._calculation_future = future
        self.after(25, self._poll_calculation, job_id, future, data)

    def cancel_calculation(self, update_status=True):
        future = self._calculation_future
        if future is None:
            return
        self._calculation_job_id += 1
        future.cancel()
        self._calculation_future = None
        self.calculate_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        if update_status:
            self.status.configure(text="Cancelled")

    def destroy(self):
        self._calculation_job_id += 1
        self._calculation_executor.shutdown(wait=False, cancel_futures=True)
        super().destroy()

    def _poll_calculation(self, job_id, future, data):
        if job_id != self._calculation_job_id:
            return
        if not future.done():
            self.after(25, self._poll_calculation, job_id, future, data)
            return
        self._calculation_future = None
        self.calculate_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        try:
            completed = future.result()
            self.detector_results = completed
            self.selected_detector = max(
                0, min(self.selected_detector, len(completed) - 1)
            )
            self.result = completed[self.selected_detector]
            self._draw_schematic(data)
            self._draw_result(self.result, data)
            self._draw_all_statistics()
            self.history = append_history(data)
            self._refresh_history()
            self._refresh_detector_selector()
            self.status.configure(text="Complete")
        except Exception as exc:
            self.result = None
            self.detector_results = []
            self._show_error(exc)

    def _refresh_detector_selector(self):
        return self.controls.refresh_detector_selector()

    def select_detector(self, index):
        try:
            if 0 <= index < len(self.detector_results):
                self.selected_detector = index
                self.result = self.detector_results[index]
                self._draw_result(self.result, self._inputs())
                self._draw_all_statistics()
                self._refresh_detector_selector()
        except Exception as exc:
            self._show_error(exc)

    def _draw_all_statistics(self):
        text = all_detector_statistics_text(
            self.detector_results,
            [row["location"].get() for row in self.detector_rows],
        )
        self.statistics_text.configure(state="normal")
        self.statistics_text.delete("1.0", "end")
        self.statistics_text.insert("1.0", text)
        self.statistics_text.configure(state="disabled")

    def _show_error(self, exc):
        return self.controls.show_error(exc)

    def _draw_schematic(self, data):
        self.detector_artists = []
        self._draw_schematic_axis(data, self.ax_scheme, "x")
        if data["mode"] == "2D":
            self.ax_scheme_y.set_visible(True)
            self._draw_schematic_axis(data, self.ax_scheme_y, "y")
        else:
            self.ax_scheme_y.set_visible(False)
        self.canvas.draw_idle()

    def _draw_schematic_axis(self, data, ax, axis_name):
        collector = (
            self.detector_artists
            if ax in (self.ax_scheme, self.ax_scheme_y)
            else None
        )
        draw_schematic_axis(
            data,
            self.selected_detector,
            self.detector_results,
            self.result,
            ax,
            axis_name,
            collector,
        )

    def _merged_schematic_envelope(self, schematic_result, axis_name, data):
        return merge_schematic_envelope(
            schematic_result, self.detector_results, axis_name, data
        )

    def _draw_result(self, result, data):
        text = draw_result(
            result,
            data,
            self.ax_profile,
            self.ax_profile_right,
            self.ax_profile_bottom,
            self.ax_profile_corner,
        )
        self.statistics_text.configure(state="normal")
        self.statistics_text.delete("1.0", "end")
        self.statistics_text.insert("1.0", text)
        self.statistics_text.configure(state="disabled")
        self.profile_canvas.draw_idle()

    def _format_value(self, value):
        return format_value(value)

    def _format_statistic(self, key, value):
        return format_statistic(key, value)

    def _plot_press(self, event):
        if (
            event.inaxes in (self.ax_scheme, self.ax_scheme_y)
            and event.xdata is not None
        ):
            span = self.ax_scheme.get_xlim()[1] - self.ax_scheme.get_xlim()[0]
            try:
                locations = [float(row["location"].get()) for row in self.detector_rows]
            except ValueError:
                self._show_error(ValueError("Detector locations must be numbers"))
                return
            nearest = int(np.argmin(np.abs(np.asarray(locations) - event.xdata)))
            if abs(event.xdata - locations[nearest]) < span * 0.025:
                self.selected_detector = nearest
                self.drag_detector = True

    def _plot_motion(self, event):
        if (
            self.drag_detector
            and event.inaxes in (self.ax_scheme, self.ax_scheme_y)
            and event.xdata is not None
        ):
            value = max(0.001, event.xdata)
            self.detector_rows[self.selected_detector]["location"].set(f"{value:.4g}")
            for artist in getattr(self, "detector_artists", []):
                artist.set_xdata([value, value])
            self.canvas.draw_idle()

    def _plot_release(self, event):
        if self.drag_detector:
            self.drag_detector = False
            self.schedule_preview()


def main():
    app = CRLSuiteApp()
    app.mainloop()


if __name__ == "__main__":
    main()
