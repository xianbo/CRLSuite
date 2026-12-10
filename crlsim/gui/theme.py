from tkinter import ttk

BG = "#f3f5f8"
PANEL = "#ffffff"
INK = "#172033"
MUTED = "#687386"
BLUE = "#2367d1"
RED = "#c43d4b"


def configure_style(root):
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
    style.configure("Page.TFrame", background=BG)
    style.configure("Card.TFrame", background=PANEL, relief="flat")
    style.configure("Card.TLabel", background=PANEL, foreground=INK)
    style.configure(
        "Heading.TLabel",
        background=BG,
        foreground=INK,
        font=("Segoe UI Semibold", 18),
    )
    style.configure(
        "Sub.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9)
    )
    style.configure(
        "Section.TLabel",
        background=PANEL,
        foreground=INK,
        font=("Segoe UI Semibold", 11),
    )
    style.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
    style.configure("Error.TLabel", background=PANEL, foreground=RED)
    style.configure(
        "Accent.TButton", background=BLUE, foreground="white", padding=(14, 8)
    )
    style.map("Accent.TButton", background=[("active", "#174fa9")])
    style.configure("TEntry", padding=5)
    style.configure("TCombobox", padding=4)
