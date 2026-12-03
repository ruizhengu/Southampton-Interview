"""MLTC Studio — Streamlit entrypoint with grouped navigation and persistent sidebar shell."""

from __future__ import annotations

import streamlit as st

from mltc_risk.ui.shared import init_workspace_session_state, render_sidebar_shell
from mltc_risk.workspace_db import init_workspace_db

st.set_page_config(layout="wide")

init_workspace_db()
init_workspace_session_state()

page = st.navigation(
    {
        "Platform": [
            st.Page(
                "app_pages/workflows.py",
                title="Workflows",
                icon=":material/hub:",
                default=True,
                help=(
                    "Workflow hub and detail views for cohort profiling, MLTC risk modeling, "
                    "counterfactual risk simulation, and the bounded AI Analyst."
                ),
            ),
            st.Page(
                "app_pages/data_sources.py",
                title="Data sources",
                icon=":material/database:",
                help=(
                    "Inspect the connected read-only synthetic Stata cohort, automated data "
                    "quality checks, Table 1 summary, and enterprise connector previews."
                ),
            ),
        ]
    },
    position="sidebar",
)

render_sidebar_shell()
page.run()
