"""UI smoke and interaction tests for MLTC Studio using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mltc_risk.workspace_db import list_workflow_runs

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(autouse=True)
def isolated_workspace_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point workspace SQLite storage at a fresh temporary DB for every UI test."""
    db_path = tmp_path / "test_workspace.db"
    monkeypatch.setenv("MLTC_WORKSPACE_DB_PATH", str(db_path))
    return db_path


def test_workflow_hub_renders_seeded_workflows() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    assert not at.exception
    assert at.title[0].value == "Workflows"

    # All 4 seeded starter workflows appear in the list with an "Open" button
    button_keys = {b.key for b in at.button if b.key}
    assert "open_wf_wf_cohort_stratification" in button_keys
    assert "open_wf_wf_risk_modeling" in button_keys
    assert "open_wf_wf_risk_simulation" in button_keys
    assert "open_wf_wf_ai_analyst" in button_keys
    assert not any("recent workflow runs" in s.value.lower() for s in at.subheader)


def test_risk_simulation_workflow_and_example_loader() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    at.button(key="open_wf_wf_risk_simulation").click().run()
    assert not at.exception
    assert at.title[0].value == "Counterfactual Patient Risk Simulator"

    metric_values = [m.value for m in at.metric]
    assert "3.40%" in metric_values
    assert "9.85%" in metric_values

    # Clicking "Load Example A into simulator" sets simulator output to 3.40% / 1.00x
    at.button(key="load_example_0").click().run()
    assert not at.exception
    assert at.metric[-4].value == "3.40%"
    assert at.metric[-1].value == "1.00×"

    # "Ask AI Analyst" button opens the contextual side drawer without errors
    at.button(key="open_ai_drawer_wf_risk_simulation").click().run()
    assert not at.exception
    assert at.button(key="drawer_jump_full_ai") is not None


def test_cohort_snapshot_persists_to_sqlite() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    at.button(key="open_wf_wf_cohort_stratification").click().run()
    at.button(key="save_cohort_snapshot_wf_cohort_stratification").click().run()
    assert not at.exception
    assert len(at.success) >= 1

    runs = list_workflow_runs(workflow_id="wf_cohort_stratification")
    assert len(runs) == 1
    assert runs[0].metrics["n_matched"] == 9170

    # Per-workflow Run history tab is present and reflects the newly saved snapshot immediately
    tab_labels = [t.label for t in at.tabs]
    assert any("Workspace" in label for label in tab_labels)
    assert any("Run history" in label for label in tab_labels)
    assert len(at.tabs[1].dataframe) == 1
    assert len(at.tabs[1].dataframe[0].value) == 1


def test_risk_modeling_workflow() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    at.button(key="open_wf_wf_risk_modeling").click().run()
    assert not at.exception

    metric_values = [m.value for m in at.metric]
    assert "1.39×" in metric_values
    assert "7.75%" in metric_values
    assert "8.69%" in metric_values
    assert "14.91%" in metric_values


def test_cohort_profiling_workflow_and_wave2_toggle() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    at.button(key="open_wf_wf_cohort_stratification").click().run()
    assert not at.exception

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Matched participants"] == "9,170"
    assert metric_values["Recorded deaths (dead = yes)"] == "600"
    assert metric_values["Crude mortality rate"] == "6.54%"

    at.toggle(key="wf_wave2_wf_cohort_stratification").set_value(False).run()
    assert not at.exception

    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Matched participants"] == "16,731"
    assert metric_values["Recorded deaths (dead = yes)"] == "654"


def test_ai_analyst_workflow_refusal_and_profile_persistence() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    # Load Example A (0 conditions) in Risk Simulation, go back, open AI Analyst
    at.button(key="open_wf_wf_risk_simulation").click().run()
    at.button(key="load_example_0").click().run()
    at.button(key="btn_back_to_workflows").click().run()
    at.button(key="open_wf_wf_ai_analyst").click().run()
    assert not at.exception

    # Starter chip 3 pastes the prescribing/5-year question into the input box without auto-running
    at.button(key="starter_chip_2").click().run()
    assert not at.exception
    assert "prescribe" in at.text_input(key="ai_question_input").value.lower()

    # Clicking Execute runs the deterministic out-of-scope guardrail refusal
    at.button(key="FormSubmitter:ai_question_form-Execute").click().run()
    assert not at.exception
    assert any("cannot answer" in w.value.lower() for w in at.warning)

    active_res = at.session_state["active_ai_result"]
    assert active_res.status == "refused_out_of_scope"
    assert (
        active_res.grounding_payload["base_summary"]["active_calculator_profile"]["n_conditions"]
        == 0
    )


def test_data_sources_page_renders_quality_and_metrics() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.switch_page("app_pages/data_sources.py").run()

    assert not at.exception
    assert at.title[0].value == "Data sources"
    metric_values = {m.label: m.value for m in at.metric}
    assert metric_values["Raw records"] == "16,731"
    assert metric_values["Wave-2 MLTC cohort"] == "9,170"
    assert metric_values["Complete-case analytic cohort"] == "9,156"
