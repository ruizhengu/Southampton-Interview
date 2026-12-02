"""UI smoke and interaction tests for the Streamlit prototype using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
VIEW_MODEL = ":material/analytics: Model & clusters"
VIEW_AI = ":material/smart_toy: AI assistant & trace"
VIEW_COHORT = ":material/table_chart: Cohort & Table 1"


def test_default_risk_explorer_and_example_loader() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.warning) >= 1

    # Both synthetic example cards (3.40% and 9.85%) render alongside calculator metrics
    metric_values = [m.value for m in at.metric]
    assert "3.40%" in metric_values
    assert "9.85%" in metric_values

    # Clicking "Load Example A into calculator" sets the calculator output to 3.40% / 1.00x
    at.button(key="load_example_0").click().run()
    assert not at.exception
    assert at.metric[-4].value == "3.40%"
    assert at.metric[-1].value == "1.00×"


def test_model_and_clusters_view() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    at.segmented_control(key="active_view").set_value(VIEW_MODEL).run()
    assert not at.exception
    assert len(at.info) >= 1
    assert "1.39" in at.info[0].value

    cluster_rates = [m.value for m in at.metric]
    assert cluster_rates == ["7.75%", "8.69%", "14.91%"]


def test_cohort_table1_view_and_wave2_toggle() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    at.segmented_control(key="active_view").set_value(VIEW_COHORT).run()
    assert not at.exception

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Matched participants"] == "9,170"
    assert metric_values["Recorded deaths (dead = yes)"] == "600"
    assert metric_values["Crude mortality rate"] == "6.54%"

    at.sidebar.checkbox[0].set_value(False).run()
    assert not at.exception

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Matched participants"] == "16,731"
    assert metric_values["Recorded deaths (dead = yes)"] == "654"


def test_ai_assistant_view_renders_saved_examples_and_refusal() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    at.segmented_control(key="active_view").set_value(VIEW_AI).run()
    assert not at.exception

    # Default saved example renders telemetry strip with 0 raw rows sent
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Privacy & request ID"] == "0 raw rows sent"

    # Clicking saved example 3 (unsupported prescribing/survival question) shows refusal alert
    at.button(key="saved_ai_example_2").click().run()
    assert not at.exception
    assert any("cannot answer" in w.value.lower() for w in at.warning)


def test_selected_profile_persists_across_view_navigation_and_ai_submit() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    # Select Example A (0 conditions) in Risk explorer, then navigate to AI view and submit
    at.button(key="load_example_0").click().run()
    at.segmented_control(key="active_view").set_value(VIEW_AI).run()
    at.text_input[0].set_value("What is the 2-year survival probability?")
    at.button(key="FormSubmitter:ai_question_form-Ask grounded assistant").click().run()
    assert not at.exception

    active_res = at.session_state["active_ai_result"]
    assert active_res.status == "refused_out_of_scope"
    assert active_res.grounding_payload["active_calculator_profile"]["n_conditions"] == 0
