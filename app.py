"""Streamlit research demonstration for synthetic MLTC cohort exploration."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mltc_risk import (
    CohortFilter,
    build_table1,
    load_raw_dataset,
    prepare_cohort,
    summarize_filtered_cohort,
)
from mltc_risk.data import EDUCATION_LABELS, MLTC_GROUP_ORDER, SEX_LABELS

AGE_BOUNDS = (50, 90)


@st.cache_data(show_spinner=False)
def get_prepared_cohort() -> pd.DataFrame:
    """Load and clean the synthetic Stata cohort once per session."""
    raw_df, _ = load_raw_dataset()
    return prepare_cohort(raw_df)


@st.cache_data(show_spinner=False)
def get_table1() -> pd.DataFrame:
    """Compute the cached compact Table 1 summary."""
    return build_table1(get_prepared_cohort())


def build_sidebar_filter() -> CohortFilter:
    """Render sidebar filter controls and return a validated CohortFilter."""
    st.sidebar.header("Cohort Filters")
    st.sidebar.caption(
        "All outputs are aggregated summaries; row-level records are never displayed."
    )

    wave2_only = st.sidebar.checkbox(
        "Wave-2 MLTC cohort only (n = 9,170)",
        value=True,
        help="Uncheck to include the 7,561 participants without Wave-2 baseline MLTC records.",
    )

    age_min, age_max = st.sidebar.slider(
        "Baseline age range (years)",
        min_value=AGE_BOUNDS[0],
        max_value=AGE_BOUNDS[1],
        value=AGE_BOUNDS,
        step=1,
    )

    sex = st.sidebar.multiselect(
        "Sex",
        options=list(SEX_LABELS.values()),
        default=[],
        placeholder="All sexes",
    )

    education = st.sidebar.multiselect(
        "Education",
        options=list(EDUCATION_LABELS.values()),
        default=[],
        placeholder="All education levels",
    )

    mltc_groups = st.sidebar.multiselect(
        "Number of long-term conditions",
        options=list(MLTC_GROUP_ORDER),
        default=[],
        placeholder="All condition counts",
    )

    # Apply age filter only when narrowed so unchecking Wave-2 includes rows with missing age.
    age_filter_active = (age_min, age_max) != AGE_BOUNDS
    return CohortFilter(
        wave2_only=wave2_only,
        sex=sex or None,
        education=education or None,
        mltc_groups=mltc_groups or None,
        age_min=float(age_min) if age_filter_active else None,
        age_max=float(age_max) if age_filter_active else None,
    )


def main() -> None:
    st.set_page_config(
        page_title="MLTC Cohort Explorer — Research Demo",
        layout="wide",
    )

    st.title("MLTC Cohort & Risk Explorer")
    st.warning(
        "**Research Demonstration — Synthetic Data Only.** "
        "Built on synthetic cohort data (`interview_dataset_sample.dta`) for population-health "
        "prototyping. Not for clinical decision-making.",
    )

    df = get_prepared_cohort()
    table1 = get_table1()
    cohort_filter = build_sidebar_filter()
    stats = summarize_filtered_cohort(df, cohort_filter)

    st.subheader("Filtered Cohort Snapshot (Aggregated Only)")
    if stats.n_matched == 0:
        st.info("No synthetic participants match the current filter combination.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Matched participants", f"{stats.n_matched:,}")
        age_display = (
            f"{stats.age_mean:.1f} ({stats.age_sd:.1f})"
            if stats.age_mean is not None and stats.age_sd is not None
            else "—"
        )
        col2.metric("Mean age (SD)", age_display)
        col3.metric("Recorded deaths (dead = yes)", f"{stats.deaths:,}")
        mort_display = (
            f"{stats.mortality_rate_pct:.2f}%" if stats.mortality_rate_pct is not None else "—"
        )
        col4.metric("Crude mortality rate", mort_display)

        if stats.responded_all_waves_pct is not None:
            st.caption(
                f"9-wave survey participation (`survived` = yes): "
                f"**{stats.responded_all_waves_pct:.1f}%** · "
                f"Sex split: **{stats.sex_counts['Woman']:,}** women, "
                f"**{stats.sex_counts['Man']:,}** men"
            )

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.markdown("**Long-term condition prevalence (%)**")
            cond_df = pd.DataFrame(
                {
                    "Condition": list(stats.condition_prevalence_pct.keys()),
                    "Prevalence (%)": list(stats.condition_prevalence_pct.values()),
                }
            ).set_index("Condition")
            st.bar_chart(cond_df)

        with chart_col2:
            st.markdown("**MLTC count distribution (n)**")
            mltc_df = pd.DataFrame(
                {
                    "Conditions": list(stats.mltc_group_counts.keys()),
                    "Participants": list(stats.mltc_group_counts.values()),
                }
            ).set_index("Conditions")
            st.bar_chart(mltc_df)

    st.divider()
    st.subheader("Table 1: Compact Cohort & Missingness Summary")
    st.dataframe(table1, width="stretch", hide_index=True)

    st.download_button(
        label="Download Table 1 (CSV)",
        data=table1.to_csv(index=False).encode("utf-8"),
        file_name="table1_cohort_summary.csv",
        mime="text/csv",
    )

    with st.expander("Data Quality & Variable-Label Notes"):
        st.markdown(
            """
            - **Structural Wave-2 missingness:** 7,561 of 16,731 records (45.2%) lack baseline MLTC
              flags (7,560 simultaneously lack Wave-2 age and marital status). Within the 9,170
              Wave-2 cohort, covariate missingness is minimal (13 education, 1 marital status;
              complete-case `n = 9,156`).
            - **Vital status vs survey retention:** `dead` is labelled *"whether alive or not"*
              (outcome used for mortality), whereas `survived` is labelled *"responded to all 9
              waves"* (follow-up participation, not vital status).
            - **Stata extended codes preserved:** `.o:other` in `education_baseline` (`n = 784` in
              Wave-2) is kept as an explicit `"Other"` category rather than coerced to `NaN`.
            - **Medication count (`medication_baseline`):** unlabelled in the source `.dta` and
              60.1% missing in Wave-2; reported in Table 1 for transparency.
            """
        )


if __name__ == "__main__":
    main()
