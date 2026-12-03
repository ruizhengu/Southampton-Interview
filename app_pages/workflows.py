"""Workflows Hub & Detail page for MLTC Studio."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mltc_risk.ui.ai_panel import (
    open_ai_assistant_drawer,
    render_agent_info_popover,
    render_agent_status_badge,
    render_ai_analyst_workflow,
)
from mltc_risk.ui.shared import (
    DATA_SOURCE_DISPLAY_NAME,
    DATA_SOURCE_FILE_NAME,
    WORKFLOW_TYPE_META,
    format_timestamp_short,
    get_cohort_summary,
    get_fitted_bundle,
    get_prepared_cohort,
)
from mltc_risk.ui.workflow_views import (
    render_cohort_profiling_workflow,
    render_risk_modeling_workflow,
    render_risk_simulation_workflow,
)
from mltc_risk.workspace_db import (
    DEFAULT_DATA_SOURCE_ID,
    VALID_WORKFLOW_TYPES,
    WorkflowRecord,
    WorkflowType,
    create_workflow,
    delete_workflow,
    get_workflow,
    list_workflow_runs,
    list_workflows,
)


@st.dialog("Create workflow", width="medium")
def _open_create_workflow_dialog() -> None:
    data_sources = {
        DEFAULT_DATA_SOURCE_ID: f"{DATA_SOURCE_DISPLAY_NAME} ({DATA_SOURCE_FILE_NAME} · read-only)",
    }
    selected_source: str = st.selectbox(
        "Data source",
        options=list(data_sources),
        format_func=lambda ds_id: data_sources[ds_id],
    )
    type_options = list(VALID_WORKFLOW_TYPES)
    selected_type: WorkflowType = st.selectbox(
        "Workflow type",
        options=type_options,
        format_func=lambda k: WORKFLOW_TYPE_META[k].label,
    )
    st.caption(WORKFLOW_TYPE_META[selected_type].summary)
    name = st.text_input(
        "Workflow name",
        placeholder="e.g. Q4 Frailty Subgroup Review",
    )
    description = st.text_area(
        "Description",
        placeholder="What question or population-health task does this workflow support?",
        height=90,
    )
    if st.button("Create & open", type="primary", icon=":material/add:", width="stretch"):
        if not name.strip():
            st.error("Please enter a workflow name.")
            return
        created = create_workflow(
            name=name.strip(),
            workflow_type=selected_type,
            description=description.strip() or WORKFLOW_TYPE_META[selected_type].summary,
            data_source_id=selected_source,
        )
        st.session_state["active_workflow_id"] = created.id
        st.rerun()


@st.dialog("Delete custom workflow")
def _confirm_delete_workflow_dialog(wf: WorkflowRecord) -> None:
    """Confirm before permanently deleting a custom workflow and its cascaded runs."""
    st.markdown(f"Delete **{wf.name}**?")
    st.warning(
        f"This permanently removes the workflow and all **{wf.run_count}** saved run(s) "
        "associated with it. This action cannot be undone.",
        icon=":material/warning:",
    )
    c1, c2 = st.columns(2)
    if c1.button("Cancel", key=f"cancel_delete_{wf.id}", width="stretch"):
        st.rerun()
    if c2.button(
        "Delete permanently",
        key=f"confirm_delete_{wf.id}",
        type="primary",
        icon=":material/delete_forever:",
        width="stretch",
    ):
        delete_workflow(wf.id)
        if st.session_state.get("active_workflow_id") == wf.id:
            st.session_state["active_workflow_id"] = None
        st.rerun()


def _render_workflow_hub() -> None:
    header_left, header_right = st.columns([3, 1], vertical_alignment="bottom")
    with header_left:
        st.title("Workflows")
        st.caption("Launch task-oriented analytics workflows bound to your connected data source.")
    with header_right:
        if st.button(
            "New workflow",
            key="btn_new_workflow",
            type="primary",
            icon=":material/add:",
            width="stretch",
        ):
            _open_create_workflow_dialog()

    t1, t2 = st.columns([1.4, 2.0], vertical_alignment="center")
    search_query = t1.text_input(
        "Search workflows",
        label_visibility="collapsed",
        placeholder="Search workflows by name or description...",
        key="workflow_hub_search",
    )
    filter_options = ["All", *[WORKFLOW_TYPE_META[t].short_label for t in VALID_WORKFLOW_TYPES]]
    selected_filter = t2.segmented_control(
        "Filter by workflow type",
        options=filter_options,
        default="All",
        selection_mode="single",
        label_visibility="collapsed",
        key="workflow_hub_filter",
    )

    label_to_type = {WORKFLOW_TYPE_META[t].short_label: t for t in VALID_WORKFLOW_TYPES}
    wf_type_filter = label_to_type.get(selected_filter or "All")
    workflows = list_workflows(workflow_type=wf_type_filter)

    if search_query.strip():
        needle = search_query.strip().lower()
        workflows = [
            w for w in workflows if needle in w.name.lower() or needle in w.description.lower()
        ]

    if not workflows:
        st.info(
            "No workflows match your current filter. Try clearing the search or create a new one."
        )
    else:
        for wf in workflows:
            meta = WORKFLOW_TYPE_META[wf.workflow_type]
            with st.container(border=True):
                left_col, meta_col, action_col = st.columns(
                    [3.4, 1.8, 1.0],
                    vertical_alignment="center",
                )
                with left_col:
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(f"**{wf.name}**")
                        st.badge(meta.label, icon=meta.icon, color=meta.badge_color)
                    st.caption(wf.description)
                with meta_col:
                    run_meta = (
                        f"**{wf.run_count}** run(s) · {format_timestamp_short(wf.last_run_at)}"
                        if wf.run_count > 0
                        else "No runs yet"
                    )
                    st.caption(f":material/database: {DATA_SOURCE_DISPLAY_NAME}  \n{run_meta}")
                with (
                    action_col,
                    st.container(
                        horizontal=True,
                        horizontal_alignment="right",
                        vertical_alignment="center",
                    ),
                ):
                    if st.button(
                        "Open",
                        key=f"open_wf_{wf.id}",
                        icon=":material/arrow_forward:",
                    ):
                        st.session_state["active_workflow_id"] = wf.id
                        st.rerun()
                    if not wf.is_default and st.button(
                        "",
                        key=f"delete_wf_{wf.id}",
                        icon=":material/delete:",
                        help="Delete custom workflow",
                    ):
                        _confirm_delete_workflow_dialog(wf)


_RUN_HISTORY_EMPTY_HINTS: dict[WorkflowType, str] = {
    "cohort_profiling": (
        "No snapshots saved yet. Click **Save snapshot** in the Workspace tab to record one."
    ),
    "risk_modeling": (
        "No validation runs logged yet. Click **Log model validation run** in the Workspace tab "
        "to record one."
    ),
    "risk_simulation": (
        "No scenarios logged yet. Click **Log simulation scenario** in the Workspace tab "
        "to record one."
    ),
    "ai_analyst": (
        "No queries executed yet. Run a question in the Workspace tab to populate history."
    ),
}


def _format_run_metrics(metrics: dict[str, object]) -> str:
    if not metrics:
        return "—"
    return " · ".join(f"{k.replace('_', ' ')}: {v}" for k, v in metrics.items())


def _render_workflow_run_history(workflow: WorkflowRecord) -> None:
    runs = list_workflow_runs(workflow_id=workflow.id, limit=25)
    if not runs:
        st.info(_RUN_HISTORY_EMPTY_HINTS[workflow.workflow_type], icon=":material/history:")
        return

    st.caption(f"Showing the {len(runs)} most recent run(s) for this workflow.")
    if workflow.workflow_type == "ai_analyst":
        rows = [
            {
                "Run time": format_timestamp_short(r.created_at),
                "Status": r.status,
                "Question": r.summary,
                "Verified": r.metrics.get("verified_numbers", "—"),
                "Latency (ms)": r.metrics.get("latency_ms", "—"),
            }
            for r in runs
        ]
    else:
        rows = [
            {
                "Run time": format_timestamp_short(r.created_at),
                "Status": r.status,
                "Summary": r.summary,
                "Key metrics": _format_run_metrics(r.metrics),
            }
            for r in runs
        ]

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        alt=f"Run history for {workflow.name}",
    )


def _render_workflow_detail(workflow: WorkflowRecord) -> None:
    meta = WORKFLOW_TYPE_META[workflow.workflow_type]

    nav_col, action_col = st.columns([3, 1.2], vertical_alignment="center")
    with nav_col:
        if st.button(
            "Back to workflows",
            key="btn_back_to_workflows",
            icon=":material/arrow_back:",
        ):
            st.session_state["active_workflow_id"] = None
            st.rerun()
    with action_col:
        if workflow.workflow_type == "ai_analyst":
            with st.container(horizontal=True, horizontal_alignment="right"):
                render_agent_info_popover()
        elif st.button(
            "Ask AI Analyst",
            key=f"open_ai_drawer_{workflow.id}",
            type="primary",
            icon=":material/smart_toy:",
            width="stretch",
        ):
            open_ai_assistant_drawer(workflow.workflow_type, workflow.id)

    st.title(workflow.name)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(meta.label, icon=meta.icon, color=meta.badge_color)
        st.badge(DATA_SOURCE_DISPLAY_NAME, icon=":material/database:", color="gray")
        if workflow.workflow_type == "ai_analyst":
            render_agent_status_badge()
    st.caption(workflow.description)

    tab_workspace, tab_history = st.tabs(
        [
            ":material/tune: Workspace",
            ":material/history: Run history",
        ]
    )

    with tab_workspace:
        if workflow.workflow_type == "cohort_profiling":
            render_cohort_profiling_workflow(workflow, get_prepared_cohort())
        elif workflow.workflow_type == "risk_modeling":
            render_risk_modeling_workflow(workflow, get_fitted_bundle())
        elif workflow.workflow_type == "risk_simulation":
            render_risk_simulation_workflow(workflow, get_fitted_bundle())
        else:
            render_ai_analyst_workflow(
                workflow.id,
                get_prepared_cohort(),
                get_fitted_bundle(),
                get_cohort_summary(),
            )

    with tab_history:
        _render_workflow_run_history(workflow)


active_wf_id = st.session_state.get("active_workflow_id")
active_workflow = get_workflow(active_wf_id) if active_wf_id else None
if active_workflow is not None:
    _render_workflow_detail(active_workflow)
else:
    st.session_state["active_workflow_id"] = None
    _render_workflow_hub()
