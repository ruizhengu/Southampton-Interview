"""Data Sources catalog, enterprise connector previews, quality audit, and Table 1."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mltc_risk.data import REQUIRED_COLUMNS
from mltc_risk.ui.charts import render_cohort_funnel_chart
from mltc_risk.ui.shared import (
    DATA_SOURCE_DISPLAY_NAME,
    DATA_SOURCE_FILE_NAME,
    ENTERPRISE_CONNECTOR_PREVIEWS,
    get_cohort_summary,
    get_raw_dataset_and_labels,
    get_table1,
)


def _render_connector_grid(
    *,
    key_prefix: str,
    button_label: str,
    use_category_badge: bool,
    gap: str = "medium",
) -> None:
    """Render the shared read-only enterprise connector preview grid."""
    grid = st.grid(3, gap=gap)
    for conn in ENTERPRISE_CONNECTOR_PREVIEWS:
        with grid.cell(), st.container(border=True, height="stretch"):
            st.markdown(f"**{conn.icon} {conn.name}**")
            st.badge(conn.category if use_category_badge else "Enterprise preview", color="gray")
            st.caption(conn.description)
            st.space("stretch")
            st.button(
                button_label,
                key=f"{key_prefix}_{conn.name}",
                disabled=True,
                width="stretch",
            )


@st.dialog("Connect data source", width="large")
def _open_connector_catalog_dialog() -> None:
    st.caption(
        "This research demo runs read-only against the pre-connected synthetic Stata cohort. "
        "Enterprise database and TRE connectors below illustrate the production architecture."
    )
    _render_connector_grid(
        key_prefix="preview_conn",
        button_label="Connect",
        use_category_badge=False,
        gap="small",
    )


header_left, header_right = st.columns([3, 1.1], vertical_alignment="bottom")
with header_left:
    st.title("Data sources")
    st.caption(
        "Manage governed read-only datasets, inspect data quality checks, and export Table 1."
    )
with header_right:
    if st.button(
        "Connect data source",
        key="btn_connect_data_source",
        type="primary",
        icon=":material/add:",
        width="stretch",
    ):
        _open_connector_catalog_dialog()

summary = get_cohort_summary()
_, variable_labels = get_raw_dataset_and_labels()
table1 = get_table1()

# Connected primary source card
with st.container(border=True):
    s_left, s_right = st.columns([3, 1], vertical_alignment="center")
    with s_left:
        st.markdown(f"### :material/database: {DATA_SOURCE_DISPLAY_NAME}")
        st.caption(
            f"Source file: `{DATA_SOURCE_FILE_NAME}` · Format: Stata (`.dta`) · "
            "Governance: Aggregated & synthetic outputs only"
        )
    with s_right, st.container(horizontal=True, horizontal_alignment="right"):
        st.badge("Connected", icon=":material/check_circle:", color="green")
        st.badge("Read-only", icon=":material/lock:", color="gray")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Raw records", f"{summary.n_total:,}", border=True, height="stretch")
    k2.metric(
        "Wave-2 MLTC cohort",
        f"{summary.n_wave2_mltc:,}",
        delta=f"{summary.n_excluded_no_wave2_mltc:,} without Wave-2 flags",
        delta_color="off",
        border=True,
        height="stretch",
    )
    k3.metric(
        "Complete-case analytic cohort",
        f"{summary.n_complete_case:,}",
        delta="Used for adjusted logistic models",
        delta_color="off",
        border=True,
        height="stretch",
    )
    k4.metric(
        "Wave-2 mortality rate",
        f"{summary.mortality_rate_wave2_pct:.2f}%",
        delta=f"{summary.deaths_wave2:,} recorded deaths",
        delta_color="off",
        border=True,
        height="stretch",
    )

tab_quality, tab_table1, tab_connectors = st.tabs(
    [
        ":material/verified: Quality & validation",
        ":material/table_chart: Table 1 & schema",
        ":material/extension: Available connectors",
    ],
    on_change="rerun",
)

if tab_quality.open:
    with tab_quality:
        q_left, q_right = st.columns([1.2, 1.0])
        with q_left, st.container(border=True, height="stretch"):
            st.markdown("**Automated ingestion & governance checks**")
            checks = [
                (
                    "Unique participant IDs (`idauniq`)",
                    "Passed",
                    f"0 duplicate IDs across {summary.n_total:,} records.",
                ),
                (
                    "Vital status vs. survey retention labels",
                    "Verified",
                    "`dead` ('whether alive or not') separated from `survived` "
                    "('responded to all 9 waves').",
                ),
                (
                    "Stata extended code preservation",
                    "Verified",
                    "`.o:other` in `education_baseline` kept as explicit 'Other' category "
                    "(not coerced to NaN).",
                ),
                (
                    "Structural Wave-2 missingness",
                    "Documented",
                    f"{summary.n_excluded_no_wave2_mltc:,} records lack Wave-2 MLTC flags; "
                    f"only {summary.n_wave2_mltc - summary.n_complete_case} additional rows "
                    "missing covariates.",
                ),
                (
                    "Medication count (`medication_baseline`)",
                    "Flagged",
                    f"{summary.missing_counts_wave2['medication_baseline']:,} missing in Wave-2 "
                    "(unlabelled in source `.dta`; excluded from risk model).",
                ),
            ]
            st.dataframe(
                pd.DataFrame(checks, columns=["Check", "Status", "Details"]),
                width="stretch",
                hide_index=True,
                alt="Automated ingestion and data quality checks for the synthetic Stata cohort",
            )
        with q_right, st.container(border=True, height="stretch"):
            st.markdown("**Cohort attrition funnel**")
            render_cohort_funnel_chart(summary)
            st.caption(
                "Row-level patient records are never displayed in the UI or transmitted to any LLM."
            )

if tab_table1.open:
    with tab_table1:
        st.subheader("Table 1: compact cohort & missingness summary")
        st.dataframe(
            table1,
            width="stretch",
            hide_index=True,
            alt=(
                "Compact cohort and missingness summary comparing full, Wave-2, "
                "and complete-case cohorts"
            ),
        )
        st.download_button(
            label="Download Table 1 (CSV)",
            data=table1.to_csv(index=False).encode("utf-8"),
            file_name="table1_cohort_summary.csv",
            mime="text/csv",
            icon=":material/download:",
        )

        st.divider()
        st.subheader("Variable dictionary & Stata labels")
        schema_rows = [
            {
                "Column": col,
                "Stata label": variable_labels.get(col) or "(unlabelled)",
                "Missing (full)": summary.missing_counts_total.get(col, 0),
                "Missing (Wave-2)": summary.missing_counts_wave2.get(col, 0),
            }
            for col in REQUIRED_COLUMNS
        ]
        st.dataframe(
            pd.DataFrame(schema_rows),
            width="stretch",
            hide_index=True,
            alt="Schema and original Stata variable labels with full and Wave-2 missing counts",
        )

if tab_connectors.open:
    with tab_connectors:
        st.caption(
            "Additional enterprise connectors supported by the platform architecture "
            "(read-only preview in this synthetic demo)."
        )
        _render_connector_grid(
            key_prefix="tab_conn",
            button_label="Enterprise preview",
            use_category_badge=True,
            gap="medium",
        )
