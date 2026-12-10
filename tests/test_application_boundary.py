import ast
import tomllib
from pathlib import Path

import crlsim.app as compatibility
import crlsim.gui.application as application
from crlsim.gui import theme

ROOT = Path(__file__).parents[1]


def test_app_facade_preserves_application_identity_and_public_exports():
    assert compatibility.CRLSuiteApp is application.CRLSuiteApp
    assert compatibility.main is application.main
    assert compatibility.__all__ == [
        "BG",
        "BLUE",
        "CRLSuiteApp",
        "INK",
        "MUTED",
        "PANEL",
        "RED",
        "main",
    ]
    for name in ("BG", "BLUE", "INK", "MUTED", "PANEL", "RED"):
        assert getattr(compatibility, name) is getattr(theme, name)


def test_packaged_entry_point_keeps_compatibility_path():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        configuration = tomllib.load(stream)
    assert configuration["project"]["scripts"]["crlsuite"] == "crlsim.app:main"


def test_launchers_import_main_from_compatibility_facade():
    for path in (ROOT / "crlsim" / "__main__.py", ROOT / "run_crlsuite.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        assert any(
            node.module in {"app", "crlsim.app"}
            and any(alias.name == "main" for alias in node.names)
            for node in imports
        )


def test_gui_modules_do_not_import_application():
    for path in (ROOT / "crlsim" / "gui").glob("*.py"):
        if path.name == "application.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert all(
            not (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.endswith("application")
            )
            and not (
                isinstance(node, ast.Import)
                and any(alias.name.endswith("application") for alias in node.names)
            )
            for node in ast.walk(tree)
        )


def test_main_constructs_canonical_application(monkeypatch):
    events = []

    class FakeApplication:
        def __init__(self):
            events.append("init")

        def mainloop(self):
            events.append("mainloop")

    monkeypatch.setattr(application, "CRLSuiteApp", FakeApplication)
    compatibility.main()
    assert events == ["init", "mainloop"]
