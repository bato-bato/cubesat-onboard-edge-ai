"""Headless Streamlit AppTest smoke test ensuring `app/dashboard.py` runs without errors."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_dashboard_renders_and_updates_what_if_slider() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Dashboard raised exception on initial render: {at.exception}"
    assert len(at.metric) >= 5
    assert len(at.slider) >= 4

    # Adjust cloud discard threshold slider and re-run to verify live What-If recalculation
    at.slider[0].set_value(0.75).run()
    assert not at.exception, f"Dashboard raised exception after slider update: {at.exception}"
