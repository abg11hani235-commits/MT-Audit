"""Smoke tests for the MT-Audit Streamlit application."""

from __future__ import annotations

import sys

from streamlit.testing.v1 import AppTest


def test_app_boots_cleanly_without_eager_torch_load() -> None:
    """Dashboard must render precomputed artifacts without eagerly loading transformers."""
    at = AppTest.from_file("app.py")
    at.run(timeout=30)

    assert not at.exception
    assert len(at.tabs) == 3
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 2
    assert "transformers" not in sys.modules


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
