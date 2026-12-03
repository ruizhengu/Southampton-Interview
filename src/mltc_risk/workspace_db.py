"""Lightweight SQLite persistence for MLTC Studio workflows and run history."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class WorkflowNotFoundError(LookupError):
    """Raised when logging a run against a workflow that does not exist or was deleted."""


WorkflowType = Literal[
    "cohort_profiling",
    "risk_modeling",
    "risk_simulation",
    "ai_analyst",
]

VALID_WORKFLOW_TYPES: tuple[WorkflowType, ...] = (
    "cohort_profiling",
    "risk_modeling",
    "risk_simulation",
    "ai_analyst",
)

DEFAULT_DATA_SOURCE_ID = "elsa_mltc_synthetic_wave2"
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "workspace.db"


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve the workspace SQLite path, honoring MLTC_WORKSPACE_DB_PATH when unset."""
    if db_path is not None:
        return Path(db_path)
    env_override = os.environ.get("MLTC_WORKSPACE_DB_PATH")
    return Path(env_override) if env_override else DEFAULT_DB_PATH


class WorkflowRecord(BaseModel):
    """Persisted analytical workflow bound to a data source."""

    id: str
    name: str
    workflow_type: WorkflowType
    data_source_id: str = DEFAULT_DATA_SOURCE_ID
    description: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    is_default: bool = False
    created_at: str
    updated_at: str
    run_count: int = 0
    last_run_at: str | None = None


class WorkflowRunRecord(BaseModel):
    """Persisted execution snapshot or AI analyst run belonging to a workflow."""

    id: str
    workflow_id: str
    workflow_name: str = ""
    workflow_type: str = ""
    status: str
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    trace_json: str | None = None
    created_at: str


_SEED_WORKFLOWS: tuple[dict[str, Any], ...] = (
    {
        "id": "wf_cohort_stratification",
        "name": "Wave-2 Cohort Stratification",
        "workflow_type": "cohort_profiling",
        "description": (
            "Filter and profile synthetic population subgroups with aggregated KPIs, "
            "condition prevalence, and MLTC count distributions."
        ),
        "config": {"wave2_only": True, "age_min": 50, "age_max": 90},
    },
    {
        "id": "wf_risk_modeling",
        "name": "MLTC Mortality Risk & Phenotyping",
        "workflow_type": "risk_modeling",
        "description": (
            "Inspect unadjusted vs. sociodemographic-adjusted logistic regression odds ratios, "
            "ROC-AUC discrimination, and co-occurring condition clusters."
        ),
        "config": {},
    },
    {
        "id": "wf_risk_simulation",
        "name": "Counterfactual Patient Risk Simulator",
        "workflow_type": "risk_simulation",
        "description": (
            "Compare synthetic 70-year-old benchmark profiles and simulate how accumulating "
            "long-term conditions shifts estimated mortality risk."
        ),
        "config": {},
    },
    {
        "id": "wf_ai_analyst",
        "name": "Population Health AI Analyst",
        "workflow_type": "ai_analyst",
        "description": (
            "Ask natural-language cohort and what-if questions through the bounded 4-tool agent "
            "with live traces, numeric grounding audit, and OTel export."
        ),
        "config": {},
    },
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect(db_path: Path | str | None) -> sqlite3.Connection:
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_workspace_db(db_path: Path | str | None = None) -> Path:
    """Create workspace tables and idempotently seed the 4 default workflows."""
    path = resolve_db_path(db_path)
    now = _utc_now()
    with _connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS workflows (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                workflow_type TEXT NOT NULL,
                data_source_id TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                config_json TEXT NOT NULL DEFAULT '{}',
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS workflow_runs (
                id TEXT PRIMARY KEY,
                workflow_id TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL,
                metrics_json TEXT NOT NULL DEFAULT '{}',
                trace_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (workflow_id) REFERENCES workflows(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_workflow_runs_wf_created
                ON workflow_runs (workflow_id, created_at DESC);
            """
        )

        for item in _SEED_WORKFLOWS:
            conn.execute(
                """
                INSERT OR IGNORE INTO workflows (
                    id, name, workflow_type, data_source_id, description,
                    config_json, is_default, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    item["id"],
                    item["name"],
                    item["workflow_type"],
                    DEFAULT_DATA_SOURCE_ID,
                    item["description"],
                    json.dumps(item["config"]),
                    now,
                    now,
                ),
            )
    return path


def _row_to_workflow(row: sqlite3.Row) -> WorkflowRecord:
    return WorkflowRecord(
        id=row["id"],
        name=row["name"],
        workflow_type=row["workflow_type"],
        data_source_id=row["data_source_id"],
        description=row["description"],
        config=json.loads(row["config_json"] or "{}"),
        is_default=bool(row["is_default"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        run_count=int(row["run_count"]),
        last_run_at=row["last_run_at"],
    )


def list_workflows(
    db_path: Path | str | None = None,
    workflow_type: WorkflowType | None = None,
) -> list[WorkflowRecord]:
    """Return all workflows with run counts and last-run timestamps."""
    init_workspace_db(db_path)
    query = """
        SELECT
            w.*,
            COUNT(r.id) AS run_count,
            MAX(r.created_at) AS last_run_at
        FROM workflows w
        LEFT JOIN workflow_runs r ON r.workflow_id = w.id
    """
    params: list[Any] = []
    if workflow_type is not None:
        query += " WHERE w.workflow_type = ?"
        params.append(workflow_type)
    query += " GROUP BY w.id ORDER BY w.is_default DESC, w.updated_at DESC, w.name ASC"

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_workflow(r) for r in rows]


def get_workflow(
    workflow_id: str,
    db_path: Path | str | None = None,
) -> WorkflowRecord | None:
    """Fetch a single workflow by ID, or None if it does not exist."""
    init_workspace_db(db_path)
    query = """
        SELECT
            w.*,
            COUNT(r.id) AS run_count,
            MAX(r.created_at) AS last_run_at
        FROM workflows w
        LEFT JOIN workflow_runs r ON r.workflow_id = w.id
        WHERE w.id = ?
        GROUP BY w.id
    """
    with _connect(db_path) as conn:
        row = conn.execute(query, (workflow_id,)).fetchone()
    return _row_to_workflow(row) if row is not None else None


def create_workflow(
    name: str,
    workflow_type: WorkflowType,
    description: str = "",
    data_source_id: str = DEFAULT_DATA_SOURCE_ID,
    config: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> WorkflowRecord:
    """Create and persist a new user workflow."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Workflow name cannot be empty.")
    if workflow_type not in VALID_WORKFLOW_TYPES:
        raise ValueError(f"Unsupported workflow_type: {workflow_type}")

    init_workspace_db(db_path)
    wf_id = f"wf_{uuid4().hex[:10]}"
    now = _utc_now()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO workflows (
                id, name, workflow_type, data_source_id, description,
                config_json, is_default, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (
                wf_id,
                clean_name,
                workflow_type,
                data_source_id,
                description.strip(),
                json.dumps(config or {}),
                now,
                now,
            ),
        )
    created = get_workflow(wf_id, db_path=db_path)
    assert created is not None
    return created


def update_workflow_config(
    workflow_id: str,
    config: dict[str, Any],
    db_path: Path | str | None = None,
) -> WorkflowRecord:
    """Persist updated configuration JSON for an existing workflow."""
    init_workspace_db(db_path)
    now = _utc_now()
    with _connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE workflows SET config_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(config), now, workflow_id),
        )
        if cur.rowcount == 0:
            raise ValueError(f"Workflow not found: {workflow_id}")
    updated = get_workflow(workflow_id, db_path=db_path)
    assert updated is not None
    return updated


def delete_workflow(
    workflow_id: str,
    db_path: Path | str | None = None,
) -> bool:
    """Delete a custom workflow (default workflows are protected)."""
    init_workspace_db(db_path)
    existing = get_workflow(workflow_id, db_path=db_path)
    if existing is None:
        return False
    if existing.is_default:
        raise ValueError("Default starter workflows cannot be deleted.")
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM workflows WHERE id = ?", (workflow_id,))
    return True


def log_workflow_run(
    workflow_id: str,
    status: str,
    summary: str,
    metrics: dict[str, Any] | None = None,
    trace_json: str | None = None,
    db_path: Path | str | None = None,
) -> WorkflowRunRecord:
    """Record a workflow execution or snapshot in SQLite."""
    init_workspace_db(db_path)
    run_id = f"run_{uuid4().hex[:10]}"
    now = _utc_now()
    with _connect(db_path) as conn:
        try:
            conn.execute(
                """
                INSERT INTO workflow_runs (
                    id, workflow_id, status, summary, metrics_json, trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    workflow_id,
                    status,
                    summary,
                    json.dumps(metrics or {}),
                    trace_json,
                    now,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise WorkflowNotFoundError(
                f"Workflow '{workflow_id}' does not exist or was deleted."
            ) from exc
        conn.execute(
            "UPDATE workflows SET updated_at = ? WHERE id = ?",
            (now, workflow_id),
        )
        row = conn.execute(
            """
            SELECT r.*, w.name AS workflow_name, w.workflow_type AS workflow_type
            FROM workflow_runs r
            JOIN workflows w ON w.id = r.workflow_id
            WHERE r.id = ?
            """,
            (run_id,),
        ).fetchone()
    assert row is not None
    return WorkflowRunRecord(
        id=row["id"],
        workflow_id=row["workflow_id"],
        workflow_name=row["workflow_name"],
        workflow_type=row["workflow_type"],
        status=row["status"],
        summary=row["summary"],
        metrics=json.loads(row["metrics_json"] or "{}"),
        trace_json=row["trace_json"],
        created_at=row["created_at"],
    )


def list_workflow_runs(
    workflow_id: str | None = None,
    limit: int = 20,
    db_path: Path | str | None = None,
) -> list[WorkflowRunRecord]:
    """Return recent runs for one workflow or across the whole workspace."""
    init_workspace_db(db_path)
    query = """
        SELECT r.*, w.name AS workflow_name, w.workflow_type AS workflow_type
        FROM workflow_runs r
        JOIN workflows w ON w.id = r.workflow_id
    """
    params: list[Any] = []
    if workflow_id is not None:
        query += " WHERE r.workflow_id = ?"
        params.append(workflow_id)
    query += " ORDER BY r.created_at DESC, r.rowid DESC LIMIT ?"
    params.append(limit)

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    return [
        WorkflowRunRecord(
            id=r["id"],
            workflow_id=r["workflow_id"],
            workflow_name=r["workflow_name"],
            workflow_type=r["workflow_type"],
            status=r["status"],
            summary=r["summary"],
            metrics=json.loads(r["metrics_json"] or "{}"),
            trace_json=r["trace_json"],
            created_at=r["created_at"],
        )
        for r in rows
    ]
