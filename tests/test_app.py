"""Smoke tests for the MT-Audit Streamlit application."""

from __future__ import annotations

import ast
from pathlib import Path

from streamlit.testing.v1 import AppTest


def _top_level_imports(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    return imported


def test_app_boots_cleanly_without_eager_torch_load() -> None:
    """Dashboard must render precomputed artifacts without eagerly loading transformers."""
    for mod_path in (Path("app.py"), Path("src/config.py")):
        top_imports = _top_level_imports(mod_path)
        assert "transformers" not in top_imports
        assert "torch" not in top_imports

    at = AppTest.from_file("app.py")
    at.run(timeout=30)

    assert not at.exception
    assert len(at.tabs) == 3
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 2


def test_error_explorer_keyword_filter_and_live_tab_widgets() -> None:
    """Error explorer filters and live-comparison inputs must operate without errors."""
    at = AppTest.from_file("app.py")
    at.run(timeout=30)
    assert not at.exception

    # Filter Error Analysis Explorer via the keyword search box
    search_inputs = [ti for ti in at.text_input if "Keyword" in ti.label]
    assert len(search_inputs) == 1
    search_inputs[0].set_value("Myanmar").run(timeout=15)
    assert not at.exception
    assert any("Matching Candidates" in m.label for m in at.metric)
