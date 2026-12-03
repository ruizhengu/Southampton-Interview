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
        grid = st.grid(2, gap="medium")
        for wf in workflows:
            meta = WORKFLOW_TYPE_META[wf.workflow_type]
            with grid.cell(), st.container(border=True, height="stretch"):
                top_l, top_r = st.columns([3, 1], vertical_alignment="center")
                top_l.badge(meta.label, icon=meta.icon, color=meta.badge_color)
                if not wf.is_default and top_r.button(
                    "",
                    key=f"delete_wf_{wf.id}",
                    icon=":material/delete:",
                    help="Delete custom workflow",
                ):
                    _confirm_delete_workflow_dialog(wf)

                st.markdown(f"#### {wf.name}")
                st.caption(wf.description)
                last_run_str = format_timestamp_short(wf.last_run_at)
                st.caption(
                    f":material/database: {DATA_SOURCE_DISPLAY_NAME} · "
                    f"**{wf.run_count}** run(s) · Last run: {last_run_str}"
                )
                st.space("stretch")
                if st.button(
                    "Open workflow",
                    key=f"open_wf_{wf.id}",
                    icon=":material/arrow_forward:",
                    width="stretch",
                ):
                    st.session_state["active_workflow_id"] = wf.id
                    st.rerun()

    st.divider()
    st.subheader("Recent workflow runs")
    recent_runs = list_workflow_runs(limit=10)
    if not recent_runs:
        st.caption(
            "No runs logged yet. Open any workflow and save a snapshot, log a scenario, or "
            "run the AI Analyst to populate workspace history."
        )
    else:
        rows = [
            {
                "Time": format_timestamp_short(r.created_at),
                "Workflow": r.workflow_name,
                "Type": WORKFLOW_TYPE_META[r.workflow_type].short_label
                if r.workflow_type in WORKFLOW_TYPE_META
                else r.workflow_type,
                "Status": r.status,
                "Summary": r.summary,
            }
            for r in recent_runs
        ]
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            alt="Recent executions and saved snapshots across all workspace workflows",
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

    if workflow.workflow_type == "cohort_profiling":
        st.divider()
        render_cohort_profiling_workflow(workflow, get_prepared_cohort())
    elif workflow.workflow_type == "risk_modeling":
        st.divider()
        render_risk_modeling_workflow(workflow, get_fitted_bundle())
    elif workflow.workflow_type == "risk_simulation":
        st.divider()
        render_risk_simulation_workflow(workflow, get_fitted_bundle())
    else:
        render_ai_analyst_workflow(
            workflow.id,
            get_prepared_cohort(),
            get_fitted_bundle(),
            get_cohort_summary(),
        )


active_wf_id = st.session_state.get("active_workflow_id")
active_workflow = get_workflow(active_wf_id) if active_wf_id else None
if active_workflow is not None:
    _render_workflow_detail(active_workflow)
else:
    st.session_state["active_workflow_id"] = None
    _render_workflow_hub()
