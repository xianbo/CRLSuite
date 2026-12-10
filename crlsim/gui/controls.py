import tkinter as tk
from functools import partial
from tkinter import filedialog, ttk
from typing import Any

from .theme import MUTED, PANEL


class ControlsView:
    def __init__(self, controller: Any):
        self.app = controller

    def card(self, title, weight=1):
        app = self.app
        outer = ttk.Frame(app.control_body, style="Card.TFrame", padding=14)
        outer.grid(
            row=0,
            column=app.card_column,
            sticky="nsew",
            padx=(0, 10) if app.card_column < 2 else 0,
        )
        app.control_body.columnconfigure(app.card_column, weight=weight)
        app.card_column += 1
        ttk.Label(outer, text=title, style="Section.TLabel").pack(
            anchor="w", pady=(0, 9)
        )
        return outer

    def var(self, name, value):
        app = self.app
        variable = tk.StringVar(value=str(value))
        variable.trace_add("write", app._changed)
        app.vars[name] = variable
        return variable

    def field(
        self, parent, label, name, default, row, column=0, width=12, options=None
    ):
        app = self.app
        box = ttk.Frame(parent, style="Card.TFrame")
        box.grid(row=row, column=column, sticky="ew", padx=(0, 8), pady=3)
        field_label = ttk.Label(box, text=label, style="Muted.TLabel")
        field_label.pack(anchor="w")
        variable = self.var(name, default)
        control: tk.Widget
        if options:
            control = ttk.Combobox(
                box,
                textvariable=variable,
                values=options,
                state="readonly",
                width=width,
            )
        else:
            control = ttk.Entry(box, textvariable=variable, width=width)
        control.pack(fill="x", pady=(2, 0))
        app.input_widgets[name] = control
        app.field_labels[name] = field_label
        parent.columnconfigure(column, weight=1)
        return variable

    def source_card(self):
        card = self.card("Source and sampling")
        form = ttk.Frame(card, style="Card.TFrame")
        form.pack(fill="x")
        self.field(form, "Mode", "mode", "1D", 0, 0, options=("1D", "2D"))
        self.field(form, "Energy (keV)", "energy", "12.0", 0, 1)
        self.field(
            form,
            "Engine",
            "engine",
            "ray tracing",
            1,
            0,
            options=("ray tracing", "wavefront"),
        )
        self.field(
            form,
            "Spatial kind",
            "spatial_kind",
            "gaussian",
            1,
            1,
            options=("gaussian", "uniform", "point"),
        )
        self.field(form, "Size X (µm)", "size_x", "0.10", 2, 0)
        self.field(form, "Size Y (µm)", "size_y", "0.10", 2, 1)
        self.field(
            form,
            "Spatial boundary ± half-width (µm)",
            "spatial_bound",
            "0.30",
            3,
            0,
        )
        self.field(
            form,
            "Divergence kind",
            "divergence_kind",
            "gaussian",
            3,
            1,
            options=("gaussian", "uniform", "collimated"),
        )
        self.field(form, "Divergence X (µrad)", "div_x", "0.05", 4, 0)
        self.field(form, "Divergence Y (µrad)", "div_y", "0.05", 4, 1)
        self.field(
            form,
            "Angular boundary ± half-width (µrad)",
            "div_bound",
            "0.15",
            5,
            0,
        )
        self.field(form, "Source offset (m)", "source_z", "0.0", 5, 1)
        self.field(form, "Ray count", "ray_count", "20000", 6, 0)
        self.field(form, "Seed", "seed", "1", 6, 1)
        self.field(
            form, "Wave points (rounded to 2ⁿ)", "wave_points", "65536", 7, 0
        )
        self.field(form, "Wave window (mm)", "wave_window", "2.0", 7, 1)
        self.update_source_field_labels()

    def optics_card(self):
        app = self.app
        card = self.card("Optics", weight=4)
        stack_canvas = tk.Canvas(
            card, height=220, highlightthickness=0, background=PANEL
        )
        stack_scroll = ttk.Scrollbar(
            card, orient="horizontal", command=stack_canvas.xview
        )
        app.stack_holder = ttk.Frame(stack_canvas, style="Card.TFrame")
        app.aperture_holder = app.stack_holder
        stack_canvas.create_window((0, 0), window=app.stack_holder, anchor="nw")
        app.stack_holder.bind(
            "<Configure>",
            lambda event: stack_canvas.configure(scrollregion=stack_canvas.bbox("all")),
        )
        stack_canvas.configure(xscrollcommand=stack_scroll.set)
        stack_canvas.pack(fill="both", expand=True)
        stack_scroll.pack(fill="x", pady=(3, 0))
        buttons = ttk.Frame(card, style="Card.TFrame")
        buttons.pack(fill="x", pady=(5, 0))
        ttk.Button(buttons, text="＋ Add CRL", command=app.add_stack).pack(side="left")
        ttk.Button(buttons, text="＋ Add aperture", command=app.add_aperture).pack(
            side="left", padx=(5, 0)
        )

    def detector_card(self):
        app = self.app
        card = self.card("Detectors")
        app.detector_holder = ttk.Frame(card, style="Card.TFrame")
        app.detector_holder.pack(fill="x")
        app.add_detector()
        ttk.Button(card, text="＋ Add detector", command=app.add_detector).pack(
            anchor="w", pady=(5, 0)
        )
        ttk.Label(
            card,
            text="Drag the red detector bar in the schematic",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(8, 0))
        app.error_label = ttk.Label(
            card, text="", style="Error.TLabel", wraplength=370
        )
        app.error_label.pack(fill="x", pady=(8, 0))

    def add_aperture(self, values):
        app = self.app
        values.setdefault("enabled", "true")
        row = {key: tk.StringVar(value=value) for key, value in values.items()}
        for variable in row.values():
            variable.trace_add("write", app._changed)
        app.aperture_rows.append(row)
        app.optic_rows.append(("aperture", row))
        self.render_optics()
        app.schedule_preview()

    def render_aperture_card(self, index, row, column):
        app = self.app
        frame = ttk.Frame(app.aperture_holder, style="Page.TFrame", padding=6)
        frame.grid(row=0, column=column, sticky="ns", padx=(0, 5), pady=2)
        top = ttk.Frame(frame, style="Page.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text=f"Aperture {index + 1}", style="Sub.TLabel").pack(
            side="left"
        )
        for text, command in (
            ("×", partial(app.remove_aperture, index)),
            ("↓", partial(app.move_optic, column, 1)),
            ("↑", partial(app.move_optic, column, -1)),
        ):
            ttk.Button(top, text=text, width=3, command=command).pack(side="right")
        enabled = row["enabled"].get().lower() == "true"
        ttk.Button(
            top,
            text="Hide" if enabled else "Show",
            width=5,
            command=partial(app.toggle_aperture, index),
        ).pack(side="right", padx=2)
        form = ttk.Frame(frame, style="Page.TFrame")
        form.pack(fill="x")
        fieldspec = (
            ("Location (m)", "location", None),
            ("Shape", "shape", ("rectangular", "elliptical")),
            ("X size (mm)", "size_x", None),
            ("Y size (mm)", "size_y", None),
            ("X offset (mm)", "offset_x", None),
            ("Y offset (mm)", "offset_y", None),
        )
        for position, (label, key, options) in enumerate(fieldspec):
            box = ttk.Frame(form, style="Page.TFrame")
            box.grid(row=position, column=0, sticky="ew", pady=1)
            ttk.Label(box, text=label, style="Sub.TLabel").pack(anchor="w")
            control = (
                ttk.Combobox(
                    box, textvariable=row[key], values=options, state="readonly"
                )
                if options
                else ttk.Entry(box, textvariable=row[key])
            )
            control.pack(fill="x")
            if key in ("size_y", "offset_y") and app.vars["mode"].get() == "1D":
                control.configure(state="disabled")

    def add_detector(self, values):
        app = self.app
        row = {key: tk.StringVar(value=str(value)) for key, value in values.items()}
        for variable in row.values():
            variable.trace_add("write", app._changed)
        app.detector_rows.append(row)
        app._invalidate_results()
        self.render_detectors()
        self.refresh_detector_selector()
        app.schedule_preview()

    def render_detectors(self):
        app = self.app
        for child in app.detector_holder.winfo_children():
            child.destroy()
        for index, row in enumerate(app.detector_rows):
            frame = ttk.Frame(app.detector_holder, style="Page.TFrame", padding=5)
            frame.pack(fill="x", pady=2)
            top = ttk.Frame(frame, style="Page.TFrame")
            top.pack(fill="x")
            ttk.Label(top, text=f"Detector {index + 1}", style="Sub.TLabel").pack(
                side="left"
            )
            if len(app.detector_rows) > 1:
                ttk.Button(
                    top,
                    text="×",
                    width=3,
                    command=partial(app.remove_detector, index),
                ).pack(side="right")
            for label, key in (
                ("Location (m)", "location"),
                ("Bins X", "bins_x"),
                ("Bins Y", "bins_y"),
            ):
                ttk.Label(frame, text=label, style="Sub.TLabel").pack(anchor="w")
                entry = ttk.Entry(frame, textvariable=row[key], width=12)
                entry.pack(fill="x")
                mode = app.vars.get("mode")
                if key == "bins_y" and mode is not None and mode.get() == "1D":
                    entry.configure(state="disabled")

    def add_stack(self, values, index=None):
        app = self.app
        values["aperture_y"] = values.get("aperture_y", values["aperture"])
        if isinstance(values["error_files"], (list, tuple)):
            values["error_files"] = "|".join(
                str(path) for path in values["error_files"]
            )
        row = {key: tk.StringVar(value=value) for key, value in values.items()}
        for variable in row.values():
            variable.trace_add("write", app._changed)
        if index is None:
            app.stack_rows.append(row)
        else:
            app.stack_rows.insert(index, row)
        app.optic_rows.append(("stack", row))
        self.render_optics()
        app.schedule_preview()

    def render_optics(self):
        app = self.app
        for child in app.stack_holder.winfo_children():
            child.destroy()
        for column, (kind, row) in enumerate(app.optic_rows):
            if kind == "stack":
                self.render_stack_card(app.stack_rows.index(row), row, column)
            else:
                self.render_aperture_card(app.aperture_rows.index(row), row, column)

    def render_stack_card(self, index, row, column):
        app = self.app
        frame = ttk.Frame(app.stack_holder, style="Page.TFrame", padding=8)
        frame.grid(row=0, column=column, sticky="ns", padx=(0, 5), pady=2)
        top = ttk.Frame(frame, style="Page.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text=f"CRL{index + 1}", style="Sub.TLabel").pack(side="left")
        enabled = row["enabled"].get().lower() == "true"
        ttk.Button(
            top,
            text="Hide" if enabled else "Show",
            width=5,
            command=partial(app.toggle_stack, index),
        ).pack(side="right", padx=1)
        for text, command in (
            ("↑", partial(app.move_optic, column, -1)),
            ("↓", partial(app.move_optic, column, 1)),
            ("⧉", lambda i=index: app.duplicate_stack(i)),
            ("×", lambda i=index: app.remove_stack(i)),
        ):
            ttk.Button(top, text=text, width=3, command=command).pack(
                side="right", padx=1
            )
        form = ttk.Frame(frame, style="Page.TFrame")
        form.pack(fill="x")
        if not enabled:
            ttk.Label(form, text="Excluded from calculation", style="Sub.TLabel").grid(
                row=0, column=0, columnspan=3, sticky="w", padx=3
            )
        fieldspec = (
            ("Location (m)", "location", None),
            ("Focus axis", "axis", ("2D", "x", "y")),
            (
                "Material",
                "material",
                ("Be", "diamond", "Al", "Si", "Ni", "IP-Dip", "IP-S"),
            ),
            ("Shape", "shape", ("parabolic", "spherical")),
            ("Lens count", "count", None),
            ("R (mm)", "radius", None),
            ("Aperture X (mm)", "aperture", None),
            ("Aperture Y (mm)", "aperture_y", None),
            ("Aperture shape", "aperture_shape", ("elliptical", "rectangular")),
            ("Apex (mm)", "apex", None),
            ("Pitch (mm)", "pitch", None),
        )
        for position, (label, key, options) in enumerate(fieldspec):
            box = ttk.Frame(form, style="Page.TFrame")
            box.grid(
                row=1 + position // 2,
                column=position % 2,
                sticky="ew",
                padx=3,
                pady=3,
            )
            ttk.Label(box, text=label, style="Sub.TLabel").pack(anchor="w")
            control: tk.Widget
            if options:
                control = ttk.Combobox(
                    box,
                    textvariable=row[key],
                    values=options,
                    state="readonly",
                    width=10,
                )
            else:
                control = ttk.Entry(box, textvariable=row[key], width=10)
            control.pack(fill="x")
            if (
                key in ("axis", "aperture_y", "aperture_shape")
                and app.vars["mode"].get() == "1D"
            ):
                control.configure(state="disabled")
            form.columnconfigure(position % 2, weight=1)
        error_box = ttk.Frame(form, style="Page.TFrame")
        error_box.grid(
            row=1 + len(fieldspec) // 2,
            column=1,
            sticky="ew",
            padx=3,
            pady=3,
        )
        ttk.Label(error_box, text="Thickness error", style="Sub.TLabel").pack(
            anchor="w"
        )
        error_controls = ttk.Frame(error_box, style="Page.TFrame")
        error_controls.pack(fill="x")
        loaded = bool(row["error_files"].get().strip())
        ttk.Label(
            error_controls,
            text="Loaded" if loaded else "Not loaded",
            foreground="#25845b" if loaded else MUTED,
        ).pack(side="left")
        ttk.Button(
            error_controls,
            text="Edit…" if loaded else "Load…",
            width=7,
            command=partial(app._open_error_profile_dialog, index),
        ).pack(side="right")
        if loaded:
            ttk.Button(
                error_controls,
                text="Remove",
                width=7,
                command=partial(app._remove_error_profile, index),
            ).pack(side="right", padx=(0, 3))

    def open_error_profile_dialog(self, index):
        app = self.app
        row = app.stack_rows[index]
        dialog = tk.Toplevel(app)
        dialog.title(f"CRL{index + 1} thickness error")
        dialog.transient(app)
        dialog.grab_set()
        body = ttk.Frame(dialog, padding=12)
        body.pack(fill="both", expand=True)

        def browse():
            paths = filedialog.askopenfilenames(
                parent=dialog,
                title="Load thickness error profiles",
                filetypes=(
                    ("Thickness profiles", "*.h5 *.hdf5 *.csv *.txt *.dat"),
                    ("HDF5 files", "*.h5 *.hdf5"),
                    ("CSV files", "*.csv"),
                    ("Text files", "*.txt *.dat"),
                    ("All files", "*.*"),
                ),
            )
            if paths:
                row["error_files"].set("|".join(paths))

        def close_dialog():
            dialog.destroy()
            self.render_optics()
            app.schedule_preview()

        ttk.Button(body, text="Load file(s)…", command=browse).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        ttk.Button(body, text="Clear", command=lambda: row["error_files"].set("")).grid(
            row=0, column=1, sticky="w", pady=(0, 6)
        )
        ttk.Label(
            body,
            textvariable=row["error_files"],
            style="Muted.TLabel",
            wraplength=620,
        ).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(
            body,
            text=(
                "CSV/TXT may be a 1D profile, 2D matrix, or X,Y,thickness list. "
                "XYZ coordinates are interpreted as metres and override pixel sizes."
            ),
            style="Muted.TLabel",
            wraplength=620,
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(0, 8))
        fields = (
            ("HDF5 dataset", "error_dataset", None),
            ("Pixel size X (µm)", "error_pixel_x_um", None),
            ("Pixel size Y (µm)", "error_pixel_y_um", None),
            ("Thickness unit", "error_unit", ("m", "mm", "µm", "um", "nm")),
            ("Error type", "error_mode", ("stack", "single_lens")),
            ("Single-lens scaling", "error_phase", ("out_of_phase", "in_phase")),
        )
        for field_index, (label, key, options) in enumerate(fields, start=3):
            ttk.Label(body, text=label).grid(
                row=field_index, column=0, sticky="w", padx=(0, 8), pady=3
            )
            control: tk.Widget
            if options:
                control = ttk.Combobox(
                    body, textvariable=row[key], values=options, state="readonly"
                )
            else:
                control = ttk.Entry(body, textvariable=row[key])
            if key == "error_pixel_y_um" and app.vars["mode"].get() == "1D":
                control.configure(state="disabled")
            control.grid(row=field_index, column=1, sticky="ew", pady=3)
        ttk.Button(body, text="Done", command=close_dialog).grid(
            row=len(fields) + 3, column=1, sticky="e", pady=(10, 0)
        )
        body.columnconfigure(1, weight=1)

    def update_source_field_labels(self):
        app = self.app
        if not app.field_labels:
            return
        spatial_kind = app.vars.get("spatial_kind")
        divergence_kind = app.vars.get("divergence_kind")
        spatial_prefix = (
            "RMS size"
            if spatial_kind is not None and spatial_kind.get() == "gaussian"
            else "Half size"
            if spatial_kind is not None and spatial_kind.get() == "uniform"
            else "Size"
        )
        divergence_prefix = (
            "RMS divergence"
            if divergence_kind is not None and divergence_kind.get() == "gaussian"
            else "Half divergence"
            if divergence_kind is not None and divergence_kind.get() == "uniform"
            else "Divergence"
        )
        point_source = spatial_kind is not None and spatial_kind.get() == "point"
        collimated = (
            divergence_kind is not None and divergence_kind.get() == "collimated"
        )
        engine = app.vars.get("engine")
        wavefront = engine is not None and engine.get() == "wavefront"
        for name in ("ray_count", "seed"):
            widget = app.input_widgets.get(name)
            if widget is not None:
                widget.configure(state="disabled" if wavefront else "normal")
        for name in ("wave_points", "wave_window"):
            widget = app.input_widgets.get(name)
            if widget is not None:
                widget.configure(state="normal" if wavefront else "disabled")
        mode = app.vars.get("mode")
        one_dimensional = mode is not None and mode.get() == "1D"
        for axis in ("x", "y"):
            size_label = app.field_labels.get(f"size_{axis}")
            divergence_label = app.field_labels.get(f"div_{axis}")
            size_widget = app.input_widgets.get(f"size_{axis}")
            divergence_widget = app.input_widgets.get(f"div_{axis}")
            if size_label is not None:
                size_label.configure(text=f"{spatial_prefix} {axis.upper()} (µm)")
            if size_widget is not None:
                size_widget.configure(
                    state="disabled"
                    if point_source or one_dimensional and axis == "y"
                    else "normal"
                )
            if divergence_label is not None:
                divergence_label.configure(
                    text=f"{divergence_prefix} {axis.upper()} (µrad)"
                )
            if divergence_widget is not None:
                divergence_widget.configure(
                    state="disabled"
                    if collimated or one_dimensional and axis == "y"
                    else "normal"
                )

    def refresh_detector_selector(self):
        app = self.app
        if not hasattr(app, "detector_selector"):
            return
        for child in app.detector_selector.winfo_children():
            child.destroy()
        for index in range(len(app.detector_rows)):
            ttk.Button(
                app.detector_selector,
                text=f"D{index + 1}",
                style="Accent.TButton" if index == app.selected_detector else "TButton",
                command=partial(app.select_detector, index),
            ).pack(side="left", padx=(0, 3))

    def show_error(self, exc):
        message = str(exc) or exc.__class__.__name__
        self.app.error_label.configure(text=message)
        self.app.status.configure(text="Input error")
