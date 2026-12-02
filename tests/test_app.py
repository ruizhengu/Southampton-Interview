"""Smoke tests for the Streamlit cohort explorer UI using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_app_renders_default_wave2_view() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert len(at.warning) >= 1
    assert "Synthetic Data Only" in at.warning[0].value

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Matched participants"] == "9,170"
    assert metric_values["Recorded deaths (dead = yes)"] == "600"
    assert metric_values["Crude mortality rate"] == "6.54%"


def test_app_unchecking_wave2_shows_full_cohort() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    at.sidebar.checkbox[0].set_value(False).run()
    assert not at.exception

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Matched participants"] == "16,731"
    assert metric_values["Recorded deaths (dead = yes)"] == "654"
