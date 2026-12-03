"""Workflow detail renderers for Cohort Profiling, Risk Modeling, and Risk Simulation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mltc_risk import (
    CohortFilter,
    FittedModelBundle,
    PatientProfile,
    predict_patient_risk,
    summarize_filtered_cohort,
)
from mltc_risk.data import EDUCATION_LABELS, MLTC_GROUP_ORDER, SEX_LABELS
from mltc_risk.ui.charts import (
    render_cluster_mortality_chart,
    render_condition_prevalence_chart,
    render_mltc_distribution_chart,
    render_odds_ratio_chart,
    render_risk_comparison_chart,
)
from mltc_risk.ui.shared import (
    AGE_BOUNDS,
    OBSERVED_MARITAL_OPTIONS,
    load_example_profile,
    sync_widgets_from_profile,
)
from mltc_risk.workspace_db import WorkflowRecord, log_workflow_run, update_workflow_config


def render_cohort_profiling_workflow(workflow: WorkflowRecord, df: pd.DataFrame) -> None:
    """Render top filter toolbar, aggregated KPIs, ECharts distributions, and snapshot save."""
    saved_cfg = workflow.config or {}
    default_wave2 = bool(saved_cfg.get("wave2_only", True))
    default_age = (
        int(saved_cfg.get("age_min", AGE_BOUNDS[0])),
        int(saved_cfg.get("age_max", AGE_BOUNDS[1])),
    )

    with st.container(border=True):
        st.caption("Cohort filters — aggregated summaries only; row-level records are never shown.")
        f1, f2, f3 = st.columns([1.1, 1.3, 1.2], vertical_alignment="bottom")
        wave2_only = f1.toggle(
            "Wave-2 MLTC cohort only (n = 9,170)",
            value=default_wave2,
            key=f"wf_wave2_{workflow.id}",
            help="Turn off to include the 7,561 participants without Wave-2 baseline MLTC records.",
        )
        age_min, age_max = f2.slider(
            "Baseline age range (years)",
            min_value=AGE_BOUNDS[0],
            max_value=AGE_BOUNDS[1],
            value=default_age,
            step=1,
            key=f"wf_age_{workflow.id}",
        )
        education = f3.multiselect(
            "Education",
            options=list(EDUCATION_LABELS.values()),
            default=saved_cfg.get("education", []),
            placeholder="All education levels",
            key=f"wf_edu_{workflow.id}",
        )

        p1, p2, p3 = st.columns([1.0, 1.4, 0.9], vertical_alignment="bottom")
        sex = p1.pills(
            "Sex",
            options=list(SEX_LABELS.values()),
            default=saved_cfg.get("sex", []),
            selection_mode="multi",
            key=f"wf_sex_{workflow.id}",
        )
        mltc_groups = p2.pills(
            "Number of long-term conditions",
            options=list(MLTC_GROUP_ORDER),
            default=saved_cfg.get("mltc_groups", []),
            selection_mode="multi",
            key=f"wf_mltc_{workflow.id}",
        )
        save_snapshot = p3.button(
            "Save snapshot",
            key=f"save_cohort_snapshot_{workflow.id}",
            icon=":material/bookmark_add:",
            width="stretch",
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

    if save_snapshot:
        new_cfg = {
            "wave2_only": wave2_only,
            "age_min": age_min,
            "age_max": age_max,
            "education": education,
            "sex": list(sex or []),
            "mltc_groups": list(mltc_groups or []),
        }
        update_workflow_config(workflow.id, new_cfg)
        mort_str = (
            f"{stats.mortality_rate_pct:.2f}%" if stats.mortality_rate_pct is not None else "n/a"
        )
        log_workflow_run(
            workflow_id=workflow.id,
            status="completed",
            summary=(
                f"Filtered n = {stats.n_matched:,} (Wave-2 only={wave2_only}, "
                f"age {age_min}–{age_max}, mortality {mort_str})"
            ),
            metrics={
                "n_matched": stats.n_matched,
                "deaths": stats.deaths,
                "mortality_rate_pct": stats.mortality_rate_pct,
            },
        )
        st.success(
            "Cohort filter preset and run snapshot saved to workspace.",
            icon=":material/check:",
        )

    if stats.n_matched == 0:
        st.info("No synthetic participants match the current filter combination.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matched participants", f"{stats.n_matched:,}", border=True, height="stretch")
    age_display = (
        f"{stats.age_mean:.1f} ({stats.age_sd:.1f})"
        if stats.age_mean is not None and stats.age_sd is not None
        else "—"
    )
    k2.metric("Mean age (SD)", age_display, border=True, height="stretch")
    k3.metric("Recorded deaths (dead = yes)", f"{stats.deaths:,}", border=True, height="stretch")
    mort_display = (
        f"{stats.mortality_rate_pct:.2f}%" if stats.mortality_rate_pct is not None else "—"
    )
    k4.metric("Crude mortality rate", mort_display, border=True, height="stretch")

    if stats.responded_all_waves_pct is not None:
        st.caption(
            f"9-wave survey participation (`survived` = yes): "
            f"**{stats.responded_all_waves_pct:.1f}%** · "
            f"Sex split: **{stats.sex_counts['Woman']:,}** women, "
            f"**{stats.sex_counts['Man']:,}** men"
        )

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Long-term condition prevalence (%)**")
        render_condition_prevalence_chart(stats.condition_prevalence_pct)
    with c2, st.container(border=True):
        st.markdown("**MLTC count distribution (participants)**")
        render_mltc_distribution_chart(stats.mltc_group_counts)


def render_risk_modeling_workflow(workflow: WorkflowRecord, bundle: FittedModelBundle) -> None:
    """Render logistic regression OR comparisons, ECharts visuals, and MLTC phenotyping clusters."""
    art = bundle.artifact

    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            f"Wave-2 complete-case logistic regression (n = {art.adjusted_categorical.n_obs:,}; "
            f"{art.adjusted_categorical.n_events:,} deaths)"
        )
        with st.popover("Plain-English finding & methods", icon=":material/info:"):
            st.markdown(art.plain_english_summary)
            st.divider()
            st.markdown(
                f"- **Model choice:** {art.methodology_notes['model_choice']}\n"
                f"- **Missing data:** {art.methodology_notes['missing_data']}\n"
                f"- **Clustering:** {art.methodology_notes['clustering']}"
            )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Complete-case cohort",
        f"{art.adjusted_categorical.n_obs:,}",
        delta=f"{art.adjusted_categorical.n_events:,} recorded deaths",
        delta_color="off",
        border=True,
        height="stretch",
    )
    m2.metric(
        "Unadjusted ROC-AUC",
        f"{art.unadjusted_categorical.roc_auc:.3f}",
        delta="MLTC count only",
        delta_color="off",
        border=True,
        height="stretch",
    )
    auc_gain = art.adjusted_categorical.roc_auc - art.unadjusted_categorical.roc_auc
    m3.metric(
        "Adjusted ROC-AUC",
        f"{art.adjusted_categorical.roc_auc:.3f}",
        delta=f"+{auc_gain:.3f} with demographics",
        delta_color="normal",
        border=True,
        height="stretch",
    )
    a_lin = next(e for e in art.adjusted_linear.estimates if e.term == "n_mltc_int")
    m4.metric(
        "Adjusted OR per +1 condition",
        f"{a_lin.odds_ratio:.2f}×",
        delta=f"95% CI {a_lin.ci_low:.2f}–{a_lin.ci_high:.2f}",
        delta_color="off",
        border=True,
        height="stretch",
    )

    st.subheader("Unadjusted vs. sociodemographic-adjusted odds ratios")
    unadj_by_label = {e.label: e for e in art.unadjusted_categorical.estimates}
    adj_by_label = {e.label: e for e in art.adjusted_categorical.estimates}
    mltc_labels = ["1 condition (vs 0)", "2 conditions (vs 0)", "3+ conditions (vs 0)"]

    comparison_rows = []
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

    u_lin = art.unadjusted_linear.estimates[0]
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

    t_col, c_col = st.columns([1.15, 1.0])
    with t_col, st.container(border=True, height="stretch"):
        st.markdown("**Logistic regression summary**")
        st.dataframe(
            pd.DataFrame(comparison_rows),
            width="stretch",
            hide_index=True,
            alt="Unadjusted and sociodemographic-adjusted mortality odds ratios by condition count",
        )
        st.caption(
            "Adjusted for baseline age, sex, education (preserving `.o:other`), and marital status."
        )
    with c_col, st.container(border=True, height="stretch"):
        st.markdown("**Odds ratio attenuation chart**")
        render_odds_ratio_chart(bundle)

    st.divider()
    st.subheader("Co-occurring condition phenotypes (multimorbid subgroup, ≥2 conditions)")
    with st.container(border=True):
        st.markdown("**Cluster mortality rate vs. share of multimorbid cohort**")
        render_cluster_mortality_chart(bundle)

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

    if st.button(
        "Log model validation run",
        key=f"log_model_run_{workflow.id}",
        icon=":material/fact_check:",
    ):
        log_workflow_run(
            workflow_id=workflow.id,
            status="completed",
            summary=(
                f"Validated Wave-2 logistic model (n={art.adjusted_categorical.n_obs:,}, "
                f"AUC={art.adjusted_categorical.roc_auc:.3f})"
            ),
            metrics={
                "n_obs": art.adjusted_categorical.n_obs,
                "roc_auc": round(art.adjusted_categorical.roc_auc, 3),
                "linear_or": round(a_lin.odds_ratio, 2),
            },
        )
        st.success("Model validation run recorded in workspace history.", icon=":material/check:")


def render_risk_simulation_workflow(workflow: WorkflowRecord, bundle: FittedModelBundle) -> None:
    """Render benchmark synthetic profiles, interactive simulator, and ECharts risk comparison."""
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Synthetic benchmark profiles")
        with st.popover("How benchmarks work", icon=":material/info:"):
            st.markdown(
                "Both hypothetical profiles represent a 70-year-old married woman with upper "
                "secondary education, isolating how accumulating long-term conditions shifts "
                "estimated mortality risk after controlling for demographics."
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
            st.space("stretch")
            st.button(
                f"Use Example {'A' if idx == 0 else 'B'}",
                key=f"load_example_{idx}",
                icon=":material/play_arrow:",
                width="stretch",
                on_click=load_example_profile,
                args=(pred.profile,),
            )

    st.divider()
    st.subheader("Interactive counterfactual profile simulator")

    if "profile_age" not in st.session_state:
        sync_widgets_from_profile(st.session_state["saved_profile"])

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
    st.session_state["saved_profile"] = profile
    pred = predict_patient_risk(bundle, profile)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric(
        "Predicted mortality risk",
        f"{pred.predicted_probability * 100:.2f}%",
        border=True,
        height="stretch",
    )
    r2.metric(
        "95% confidence interval",
        f"{pred.ci_low * 100:.2f}%–{pred.ci_high * 100:.2f}%",
        border=True,
        height="stretch",
    )
    r3.metric(
        "0-condition peer baseline",
        f"{pred.baseline_zero_condition_probability * 100:.2f}%",
        border=True,
        height="stretch",
    )
    r4.metric(
        "Adjusted odds vs 0 conditions",
        f"{pred.adjusted_odds_ratio_vs_zero:.2f}×",
        border=True,
        height="stretch",
    )

    with st.container(border=True):
        st.markdown("**Predicted risk vs. identical 0-condition peer**")
        render_risk_comparison_chart(pred)
        st.caption(
            f"Profile summary: {pred.n_conditions} condition(s) (group `{pred.mltc_group}`), "
            f"absolute risk difference vs an identical 0-condition peer: "
            f"**{pred.absolute_risk_difference_pct:+.2f} percentage points**."
        )

    if st.button(
        "Log simulation scenario",
        key=f"log_sim_run_{workflow.id}",
        icon=":material/bookmark_add:",
    ):
        log_workflow_run(
            workflow_id=workflow.id,
            status="completed",
            summary=(
                f"Age {int(profile.age)} {profile.sex}, {pred.n_conditions} cond(s) → "
                f"{pred.predicted_probability * 100:.2f}% risk "
                f"({pred.adjusted_odds_ratio_vs_zero:.2f}× OR)"
            ),
            metrics={
                "predicted_risk_pct": round(pred.predicted_probability * 100, 2),
                "n_conditions": pred.n_conditions,
                "adjusted_or": round(pred.adjusted_odds_ratio_vs_zero, 2),
            },
        )
        st.success("Simulation scenario saved to workspace run history.", icon=":material/check:")
