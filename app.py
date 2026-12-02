"""Streamlit research demonstration for synthetic MLTC risk and cohort exploration."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mltc_risk import (
    DEFAULT_SYNTHETIC_EXAMPLES,
    CohortFilter,
    FittedModelBundle,
    PatientProfile,
    build_table1,
    fit_mltc_models,
    load_raw_dataset,
    predict_patient_risk,
    prepare_cohort,
    summarize_filtered_cohort,
)
from mltc_risk.data import EDUCATION_LABELS, MLTC_GROUP_ORDER, SEX_LABELS

AGE_BOUNDS = (50, 90)
OBSERVED_MARITAL_OPTIONS: tuple[str, ...] = (
    "Married",
    "Widowed",
    "Divorced",
    "Never married",
    "Partnered",
    "Separated",
)

VIEW_RISK = ":material/monitoring: Risk explorer"
VIEW_MODEL = ":material/analytics: Model & clusters"
VIEW_COHORT = ":material/table_chart: Cohort & Table 1"


@st.cache_data(show_spinner=False)
def get_prepared_cohort() -> pd.DataFrame:
    """Load and clean the synthetic Stata cohort once per session."""
    raw_df, _ = load_raw_dataset()
    return prepare_cohort(raw_df)


@st.cache_data(show_spinner=False)
def get_table1() -> pd.DataFrame:
    """Compute the cached compact Table 1 summary."""
    return build_table1(get_prepared_cohort())


@st.cache_resource(show_spinner=False)
def get_fitted_bundle() -> FittedModelBundle:
    """Fit and cache the logistic regression models and MLTC clusters."""
    return fit_mltc_models(get_prepared_cohort())


def _init_profile_state() -> None:
    """Initialize interactive profile widget state from Example B if unset."""
    default_profile = DEFAULT_SYNTHETIC_EXAMPLES[1]
    defaults: dict[str, object] = {
        "profile_age": int(default_profile.age),
        "profile_sex": default_profile.sex,
        "profile_education": default_profile.education,
        "profile_marital": default_profile.marital_status,
        "profile_bp": default_profile.high_blood_pressure,
        "profile_diab": default_profile.diabetes,
        "profile_cancer": default_profile.cancer,
        "profile_lung": default_profile.lung_disease,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_example_profile(profile: PatientProfile) -> None:
    """Callback to populate the interactive risk calculator with a synthetic example."""
    st.session_state["profile_age"] = int(profile.age)
    st.session_state["profile_sex"] = profile.sex
    st.session_state["profile_education"] = profile.education
    st.session_state["profile_marital"] = profile.marital_status
    st.session_state["profile_bp"] = profile.high_blood_pressure
    st.session_state["profile_diab"] = profile.diabetes
    st.session_state["profile_cancer"] = profile.cancer
    st.session_state["profile_lung"] = profile.lung_disease


def _render_risk_explorer(bundle: FittedModelBundle) -> None:
    """Render side-by-side synthetic examples and the interactive risk calculator."""
    st.subheader("Two synthetic examples (same age & sociodemographics)")
    st.caption(
        "Comparing two hypothetical 70-year-old profiles isolates how accumulating long-term "
        "conditions shifts estimated mortality risk after adjusting for demographics."
    )

    ex_cols = st.columns(2)
    for idx, (col, pred) in enumerate(
        zip(ex_cols, bundle.artifact.synthetic_examples, strict=True)
    ):
        with col, st.container(border=True, height="stretch"):
            st.markdown(f"**{pred.profile.label}**")
            active_conds = [
                name
                for name, flag in (
                    ("High blood pressure", pred.profile.high_blood_pressure),
                    ("Diabetes", pred.profile.diabetes),
                    ("Cancer", pred.profile.cancer),
                    ("Lung disease", pred.profile.lung_disease),
                )
                if flag
            ]
            cond_text = ", ".join(active_conds) if active_conds else "None"
            st.caption(
                f"Age {int(pred.profile.age)} · {pred.profile.sex} · "
                f"{pred.profile.marital_status} · {pred.profile.education}  \n"
                f"Conditions ({pred.n_conditions}): {cond_text}"
            )
            m1, m2 = st.columns(2)
            m1.metric(
                "Predicted mortality risk",
                f"{pred.predicted_probability * 100:.2f}%",
                delta=f"+{pred.absolute_risk_difference_pct:.2f} pp vs 0 conditions"
                if pred.absolute_risk_difference_pct > 0
                else "Reference baseline (0 conditions)",
                delta_color="inverse" if pred.absolute_risk_difference_pct > 0 else "off",
            )
            m2.metric(
                "Adjusted odds ratio",
                f"{pred.adjusted_odds_ratio_vs_zero:.2f}×",
                delta=f"95% CI {pred.ci_low * 100:.2f}%–{pred.ci_high * 100:.2f}%",
                delta_color="off",
            )
            st.button(
                f"Load Example {'A' if idx == 0 else 'B'} into calculator",
                key=f"load_example_{idx}",
                icon=":material/play_arrow:",
                width="stretch",
                on_click=_load_example_profile,
                args=(pred.profile,),
            )

    st.divider()
    st.subheader("Interactive synthetic profile calculator")

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        age = c1.slider(
            "Baseline age (years)",
            min_value=AGE_BOUNDS[0],
            max_value=AGE_BOUNDS[1],
            step=1,
            key="profile_age",
        )
        sex = c2.segmented_control(
            "Sex",
            options=list(SEX_LABELS.values()),
            selection_mode="single",
            key="profile_sex",
        )
        education = c3.selectbox(
            "Education",
            options=list(EDUCATION_LABELS.values()),
            key="profile_education",
        )
        marital_status = c4.selectbox(
            "Marital status",
            options=list(OBSERVED_MARITAL_OPTIONS),
            key="profile_marital",
        )

        st.markdown("**Long-term conditions**")
        cc1, cc2, cc3, cc4 = st.columns(4)
        bp = cc1.checkbox("High blood pressure", key="profile_bp")
        diab = cc2.checkbox("Diabetes", key="profile_diab")
        cancer = cc3.checkbox("Cancer", key="profile_cancer")
        lung = cc4.checkbox("Lung disease", key="profile_lung")

    selected_sex = sex or "Woman"
    profile = PatientProfile(
        age=float(age),
        sex=selected_sex,
        education=education,
        marital_status=marital_status,
        high_blood_pressure=bp,
        diabetes=diab,
        cancer=cancer,
        lung_disease=lung,
    )
    pred = predict_patient_risk(bundle, profile)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Predicted mortality risk", f"{pred.predicted_probability * 100:.2f}%")
    r2.metric("95% confidence interval", f"{pred.ci_low * 100:.2f}%–{pred.ci_high * 100:.2f}%")
    r3.metric(
        "0-condition peer baseline",
        f"{pred.baseline_zero_condition_probability * 100:.2f}%",
    )
    r4.metric(
        "Adjusted odds vs 0 conditions",
        f"{pred.adjusted_odds_ratio_vs_zero:.2f}×",
    )
    st.caption(
        f"Profile summary: {pred.n_conditions} condition(s) (group `{pred.mltc_group}`), "
        f"absolute risk difference vs an identical 0-condition peer: "
        f"**+{pred.absolute_risk_difference_pct:.2f} percentage points**."
    )


def _render_model_and_clusters(bundle: FittedModelBundle) -> None:
    """Render unadjusted vs adjusted odds ratios and the three MLTC co-occurrence clusters."""
    art = bundle.artifact

    st.info(
        art.plain_english_summary,
        title=(
            f"Main finding — Wave-2 complete-case cohort (n = {art.adjusted_categorical.n_obs:,}; "
            f"{art.adjusted_categorical.n_events:,} deaths)"
        ),
        icon=":material/insights:",
    )

    st.subheader("Unadjusted vs sociodemographic-adjusted odds ratios")
    unadj_by_label = {e.label: e for e in art.unadjusted_categorical.estimates}
    adj_by_label = {e.label: e for e in art.adjusted_categorical.estimates}

    mltc_labels = ["1 condition (vs 0)", "2 conditions (vs 0)", "3+ conditions (vs 0)"]
    comparison_rows = []
    chart_rows = []
    for lbl in mltc_labels:
        u = unadj_by_label[lbl]
        a = adj_by_label[lbl]
        comparison_rows.append(
            {
                "MLTC group": lbl,
                "Unadjusted OR (95% CI)": f"{u.odds_ratio:.2f} ({u.ci_low:.2f}–{u.ci_high:.2f})",
                "Adjusted OR (95% CI)": f"{a.odds_ratio:.2f} ({a.ci_low:.2f}–{a.ci_high:.2f})",
                "Adjusted p-value": "< 0.001" if a.p_value < 0.001 else f"{a.p_value:.3f}",
            }
        )
        chart_rows.append(
            {
                "MLTC group": lbl.replace(" (vs 0)", ""),
                "Unadjusted OR": u.odds_ratio,
                "Adjusted OR": a.odds_ratio,
            }
        )

    u_lin = art.unadjusted_linear.estimates[0]
    a_lin = next(e for e in art.adjusted_linear.estimates if e.term == "n_mltc_int")
    comparison_rows.append(
        {
            "MLTC group": "Per +1 condition (linear trend)",
            "Unadjusted OR (95% CI)": (
                f"{u_lin.odds_ratio:.2f} ({u_lin.ci_low:.2f}–{u_lin.ci_high:.2f})"
            ),
            "Adjusted OR (95% CI)": (
                f"{a_lin.odds_ratio:.2f} ({a_lin.ci_low:.2f}–{a_lin.ci_high:.2f})"
            ),
            "Adjusted p-value": "< 0.001" if a_lin.p_value < 0.001 else f"{a_lin.p_value:.3f}",
        }
    )

    t_col, c_col = st.columns([1.2, 1.0])
    with t_col:
        st.dataframe(
            pd.DataFrame(comparison_rows),
            width="stretch",
            hide_index=True,
            alt="Unadjusted and sociodemographic-adjusted mortality odds ratios by condition count",
        )
        st.caption(
            "Model discrimination (ROC-AUC): unadjusted "
            f"**{art.unadjusted_categorical.roc_auc:.3f}** → adjusted "
            f"**{art.adjusted_categorical.roc_auc:.3f}** "
            "(adjusted for age, sex, education, and marital status)."
        )
    with c_col:
        chart_df = pd.DataFrame(chart_rows).set_index("MLTC group")
        st.bar_chart(
            chart_df,
            alt=(
                "Adjusted odds ratios attenuate slightly after controlling for age and demographics"
            ),
        )

    st.divider()
    st.subheader("Three co-occurring condition clusters (multimorbid subgroup, ≥2 conditions)")
    cluster_cols = st.columns(len(art.clusters))
    for col, cluster in zip(cluster_cols, art.clusters, strict=True):
        with col, st.container(border=True, height="stretch"):
            st.markdown(f"**{cluster.cluster_name}**")
            st.caption(cluster.definition)
            st.metric(
                "Crude mortality rate",
                f"{cluster.mortality_rate_pct:.2f}%",
                delta=(
                    f"{cluster.deaths:,} deaths / {cluster.n:,} ({cluster.pct_of_multimorbid:.1f}%)"
                ),
                delta_color="off",
            )
            st.caption(
                f"Mean age: **{cluster.mean_age:.1f} years**  \n"
                f"Top patterns: {', '.join(cluster.top_patterns)}"
            )

    with st.expander("Methodology notes (model choice, missing data, clustering)"):
        st.markdown(
            f"- **Model choice:** {art.methodology_notes['model_choice']}\n"
            f"- **Missing data:** {art.methodology_notes['missing_data']}\n"
            f"- **Clustering:** {art.methodology_notes['clustering']}"
        )


def _render_cohort_overview(df: pd.DataFrame, table1: pd.DataFrame) -> None:
    """Render sidebar cohort filters, aggregated KPIs, charts, and Table 1."""
    st.sidebar.header("Cohort filters")
    st.sidebar.caption("Aggregated summaries only; row-level records are never displayed.")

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
    sex = st.sidebar.pills(
        "Sex",
        options=list(SEX_LABELS.values()),
        selection_mode="multi",
    )
    mltc_groups = st.sidebar.pills(
        "Number of long-term conditions",
        options=list(MLTC_GROUP_ORDER),
        selection_mode="multi",
    )
    education = st.sidebar.multiselect(
        "Education",
        options=list(EDUCATION_LABELS.values()),
        default=[],
        placeholder="All education levels",
    )

    age_filter_active = (age_min, age_max) != AGE_BOUNDS
    cohort_filter = CohortFilter(
        wave2_only=wave2_only,
        sex=sex or None,
        education=education or None,
        mltc_groups=mltc_groups or None,
        age_min=float(age_min) if age_filter_active else None,
        age_max=float(age_max) if age_filter_active else None,
    )
    stats = summarize_filtered_cohort(df, cohort_filter)

    st.subheader("Filtered cohort snapshot (aggregated only)")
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
            st.bar_chart(
                cond_df,
                alt="Prevalence of the four baseline long-term conditions in the filtered cohort",
            )

        with chart_col2:
            st.markdown("**MLTC count distribution (n)**")
            mltc_df = pd.DataFrame(
                {
                    "Conditions": list(stats.mltc_group_counts.keys()),
                    "Participants": list(stats.mltc_group_counts.values()),
                }
            ).set_index("Conditions")
            st.bar_chart(
                mltc_df,
                alt="Participant counts across 0, 1, 2, and 3+ baseline long-term conditions",
            )

    st.divider()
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

    with st.expander("Data quality & variable-label notes"):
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


# --- Page script ---
st.set_page_config(
    page_title="MLTC risk & cohort explorer",
    layout="wide",
)

st.title("MLTC risk & cohort explorer")
st.caption(
    "Intended user: Primary Care Network (PCN) / ICB population health analyst exploring "
    "multimorbidity mortality risk."
)
st.warning(
    "Built on synthetic cohort data (`interview_dataset_sample.dta`) for population-health "
    "prototyping. Outputs are aggregated or synthetic estimates — not clinical advice.",
    title="Research demonstration — synthetic data only",
    icon=":material/science:",
)

_init_profile_state()
active_view = st.segmented_control(
    "Workspace view",
    options=[VIEW_RISK, VIEW_MODEL, VIEW_COHORT],
    default=VIEW_RISK,
    selection_mode="single",
    label_visibility="collapsed",
    key="active_view",
)

bundle = get_fitted_bundle()
if active_view == VIEW_MODEL:
    _render_model_and_clusters(bundle)
elif active_view == VIEW_COHORT:
    _render_cohort_overview(get_prepared_cohort(), get_table1())
else:
    _render_risk_explorer(bundle)
