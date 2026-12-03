"""Unit tests for the SQLite workspace store (workflows and workflow runs)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mltc_risk.workspace_db import (
    create_workflow,
    delete_workflow,
    get_workflow,
    init_workspace_db,
    list_workflow_runs,
    list_workflows,
    log_workflow_run,
    update_workflow_config,
)


def test_init_seeds_four_default_workflows_idempotently(tmp_path: Path) -> None:
    db = tmp_path / "workspace.db"
    init_workspace_db(db)
    init_workspace_db(db)

    workflows = list_workflows(db)
    assert len(workflows) == 4
    types = {w.workflow_type for w in workflows}
    assert types == {"cohort_profiling", "risk_modeling", "risk_simulation", "ai_analyst"}
    assert all(w.is_default for w in workflows)


def test_create_update_and_delete_custom_workflow(tmp_path: Path) -> None:
    db = tmp_path / "workspace.db"
    created = create_workflow(
        name="Frailty Q4 Review",
        workflow_type="cohort_profiling",
        description="Custom subgroup profiling",
        config={"wave2_only": True, "age_min": 65, "age_max": 85},
        db_path=db,
    )
    assert created.name == "Frailty Q4 Review"
    assert not created.is_default

    updated = update_workflow_config(
        created.id,
        {"wave2_only": False, "age_min": 50, "age_max": 90},
        db_path=db,
    )
    assert updated.config["wave2_only"] is False

    assert delete_workflow(created.id, db_path=db) is True
    assert get_workflow(created.id, db_path=db) is None


def test_delete_default_workflow_raises(tmp_path: Path) -> None:
    db = tmp_path / "workspace.db"
    init_workspace_db(db)
    with pytest.raises(ValueError, match="Default starter workflows cannot be deleted"):
        delete_workflow("wf_ai_analyst", db_path=db)


def test_log_and_list_workflow_runs_updates_counts(tmp_path: Path) -> None:
    db = tmp_path / "workspace.db"
    init_workspace_db(db)

    run = log_workflow_run(
        workflow_id="wf_risk_simulation",
        status="completed",
        summary="Age 70 Woman, 2 conds -> 9.85%",
        metrics={"predicted_risk_pct": 9.85},
        db_path=db,
    )
    assert run.workflow_name == "Counterfactual Patient Risk Simulator"
    assert run.metrics["predicted_risk_pct"] == 9.85

    wf = get_workflow("wf_risk_simulation", db_path=db)
    assert wf is not None
    assert wf.run_count == 1
    assert wf.last_run_at is not None

    all_runs = list_workflow_runs(limit=5, db_path=db)
    assert len(all_runs) == 1
    assert all_runs[0].id == run.id
