"""Streamlit research demonstration for synthetic MLTC risk and cohort exploration."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mltc_risk import (
    DEFAULT_EXAMPLE_QUESTIONS,
    DEFAULT_SYNTHETIC_EXAMPLES,
    AssistantResult,
    CohortFilter,
    CohortSummary,
    FittedModelBundle,
    LLMConfig,
    PatientProfile,
    answer_analysis_question,
    build_table1,
    fit_mltc_models,
    load_llm_config,
    load_raw_dataset,
    load_saved_examples,
    predict_patient_risk,
    prepare_cohort,
    summarize_cohort,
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
VIEW_AI = ":material/smart_toy: AI assistant & trace"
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


@st.cache_data(show_spinner=False)
def get_cohort_summary() -> CohortSummary:
    """Compute the cached deterministic cohort summary."""
    return summarize_cohort(get_prepared_cohort())


@st.cache_resource(show_spinner=False)
def get_fitted_bundle() -> FittedModelBundle:
    """Fit and cache the logistic regression models and MLTC clusters."""
    return fit_mltc_models(get_prepared_cohort())


@st.cache_data(show_spinner=False)
def get_saved_ai_examples() -> list[AssistantResult]:
    """Load saved offline AI assistant examples for no-credential review."""
    return load_saved_examples()


def _sync_widgets_from_profile(profile: PatientProfile) -> None:
    """Populate calculator widget keys from a PatientProfile."""
    st.session_state["profile_age"] = int(profile.age)
    st.session_state["profile_sex"] = profile.sex
    st.session_state["profile_education"] = profile.education
    st.session_state["profile_marital"] = profile.marital_status
    st.session_state["profile_bp"] = profile.high_blood_pressure
    st.session_state["profile_diab"] = profile.diabetes
    st.session_state["profile_cancer"] = profile.cancer
    st.session_state["profile_lung"] = profile.lung_disease


def _load_example_profile(profile: PatientProfile) -> None:
    """Persist the selected example profile and sync the interactive calculator widgets."""
    st.session_state["saved_profile"] = profile
    _sync_widgets_from_profile(profile)


def _init_profile_state() -> None:
    """Initialize the persistent profile snapshot (outside widget-owned state) on first run."""
    if "saved_profile" not in st.session_state:
        st.session_state["saved_profile"] = DEFAULT_SYNTHETIC_EXAMPLES[1]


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

    if "profile_age" not in st.session_state:
        _sync_widgets_from_profile(st.session_state["saved_profile"])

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
        f"**{pred.absolute_risk_difference_pct:+.2f} percentage points**."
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


def _render_ai_result(result: AssistantResult) -> None:
    """Render answer card, native connected step timeline, telemetry strip, and numeric audit."""
    trace = result.trace
    ver = result.verification

    with st.container(border=True):
        st.markdown(f"**Question:** {result.question}")

        # Native Streamlit 1.68 connected agent-step timeline (compact toggle + nested steps)
        trace_label = (
            f"Agent activity trace · {len(trace.spans)} steps · {trace.total_latency_ms:.0f} ms · "
            f"{trace.tool_calls_count} tool call(s) · {trace.raw_rows_sent} raw rows"
        )
        outer_state = "error" if any(s.status == "error" for s in trace.spans) else "complete"
        expand_trace = bool(st.session_state.get("expand_ai_trace", False))
        with st.status(trace_label, type="compact", state=outer_state, expanded=expand_trace):
            for span in trace.spans:
                step_state = "error" if span.status == "error" else "complete"
                step_title = f"{span.name} ({span.duration_ms:.1f} ms)"
                with st.status(step_title, type="step", state=step_state):
                    if span.name.startswith("tool:") and "arguments" in span.attributes:
                        st.caption("Tool input arguments:")
                        st.json(span.attributes["arguments"])
                        st.caption("Aggregated tool output (0 raw patient rows):")
                        st.json(span.attributes.get("output", {}))
                    else:
                        st.json(span.attributes)

        if result.status == "refused_out_of_scope":
            st.warning(
                result.answer,
                title="Out-of-scope guardrail triggered (unsupported question refused)",
                icon=":material/gpp_maybe:",
            )
        elif result.status == "deterministic_fallback":
            st.info(
                result.answer,
                title="LLM provider unavailable — showing verified deterministic summary",
                icon=":material/shield:",
            )
        elif result.status == "flagged_unverified":
            st.error(
                f"Flagged unverified claim(s): {', '.join(ver.unverified_numbers)}",
                title="Numeric grounding verification flagged a mismatch",
                icon=":material/warning:",
            )
            st.markdown(result.answer)
        else:
            st.markdown(result.answer)

        if result.evidence_sources:
            st.caption(f"Evidence sources: `{', '.join(result.evidence_sources)}`")
        if result.limitation_note:
            st.caption(result.limitation_note)

    mode_labels = {
        "live_api": "Live API",
        "offline_replay": "Offline saved replay",
        "guardrail_refusal": "Deterministic guardrail",
        "deterministic_fallback": "Deterministic fallback",
    }
    t1, t2, t3, t4 = st.columns(4)
    t1.metric(
        "Execution mode",
        mode_labels[trace.mode],
        delta=f"{trace.provider_host} · {trace.gen_ai_request_model}",
        delta_color="off",
    )
    ver_label = (
        f"Passed ({trace.repair_attempts} repair)"
        if ver.passed
        else f"Flagged ({len(ver.unverified_numbers)})"
    )
    t2.metric(
        "Numbers verified",
        f"{ver.verified_count}/{ver.total_numbers_checked} matched",
        delta=ver_label,
        delta_color="normal" if ver.passed else "inverse",
        help="Every number cited in the AI reply is checked against Python tool outputs.",
    )
    tok_text = (
        f"{trace.gen_ai_usage_input_tokens} in / {trace.gen_ai_usage_output_tokens} out"
        if trace.gen_ai_usage_input_tokens is not None
        and trace.gen_ai_usage_output_tokens is not None
        else "0 LLM tokens spent"
    )
    t3.metric(
        "Latency & tools",
        f"{trace.total_latency_ms:.0f} ms",
        delta=f"{trace.tool_calls_count} tool(s) · {tok_text}",
        delta_color="off",
    )
    t4.metric(
        "Privacy & request ID",
        f"{trace.raw_rows_sent} raw rows sent",
        delta=trace.gen_ai_response_id or f"trace {trace.trace_id[:8]}",
        delta_color="off",
    )

    with st.expander(
        "Numeric claim audit & OTel trace export",
        icon=":material/fact_check:",
    ):
        if ver.details:
            check_rows = [
                {
                    "Cited in reply": item.cited,
                    "Matched grounding value": (
                        f"{item.matched_grounding_value:g}"
                        if item.matched_grounding_value is not None
                        else "None"
                    ),
                    "Status": "Verified" if item.verified else "Unverified",
                }
                for item in ver.details
            ]
            st.dataframe(
                pd.DataFrame(check_rows),
                width="stretch",
                hide_index=True,
                alt="Audit of every number cited in the AI response against tool outputs",
            )
        else:
            st.caption("No numeric claims required verification in this response.")

        st.download_button(
            label="Download OTel trace (JSON)",
            data=result.trace.model_dump_json(indent=2).encode("utf-8"),
            file_name=f"otel_trace_{trace.trace_id[:8]}.json",
            mime="application/json",
            icon=":material/download:",
        )

    with st.expander(
        f"Inspect grounding evidence pool ({trace.grounding_bytes:,} bytes · 0 raw patient rows)",
        icon=":material/data_object:",
    ):
        st.json(result.grounding_payload)


def _run_live_or_guardrail_query(
    question: str,
    df: pd.DataFrame,
    bundle: FittedModelBundle,
    cohort_summary: CohortSummary,
    config: LLMConfig,
) -> None:
    """Execute a question through the bounded 4-tool agent with live step progress."""
    active_profile: PatientProfile = st.session_state["saved_profile"]
    active_pred = predict_patient_risk(bundle, active_profile)
    try:
        live_box = st.status(
            ":shimmer[Running bounded tool agent...]",
            type="compact",
            expanded=True,
        )

        def _handle_event(phase: str, message: str, detail: dict | None) -> None:
            if phase == "llm_start":
                live_box.update(label=f":shimmer[{message}]", state="running")
                return
            step_state = "error" if phase == "step_error" else "complete"
            step = live_box.status(message, type="step", state=step_state)
            if detail:
                step.json(detail)

        result = answer_analysis_question(
            question=question,
            cohort_summary=cohort_summary,
            artifact=bundle.artifact,
            config=config,
            active_prediction=active_pred,
            prepared_df=df,
            bundle=bundle,
            fallback_on_error=True,
            on_event=_handle_event,
        )
        final_state = "error" if result.status == "flagged_unverified" else "complete"
        live_box.update(
            label=(
                f"Finished {len(result.trace.spans)} steps in "
                f"{result.trace.total_latency_ms:.0f} ms"
            ),
            state=final_state,
            expanded=False,
        )
        st.session_state["active_ai_result"] = result
        st.session_state["expand_ai_trace"] = True
    except RuntimeError as exc:
        live_box.update(label="Live API key not configured", state="error", expanded=False)
        st.error(str(exc), title="Live API key not configured", icon=":material/key_off:")


def _render_ai_assistant(
    df: pd.DataFrame,
    bundle: FittedModelBundle,
    cohort_summary: CohortSummary,
) -> None:
    """Render the live-first bounded 4-tool agent UI with starter chips and offline fallback."""
    try:
        secrets_map = dict(st.secrets)
    except Exception:
        secrets_map = None
    config = load_llm_config(secrets=secrets_map)
    saved_examples = get_saved_ai_examples()

    if config.is_configured:
        st.success(
            f"Connected to `{config.provider_host}` (`{config.model}`). "
            "Starter chips and custom questions run live read-only Python tools over the "
            "synthetic cohort (0 raw rows leave Python).",
            title="Live bounded tool agent ready",
            icon=":material/bolt:",
        )
    else:
        st.info(
            "No `LLM_API_KEY` configured. Starter chips load saved offline traces captured "
            "from the agent, and unsupported questions still run the live guardrail.",
            title="Offline replay mode (no API credentials required)",
            icon=":material/history:",
        )

    st.caption(
        "**What this agent can do:** query aggregated cohort subgroups (`query_filtered_cohort`), "
        "run live synthetic risk comparisons (`predict_synthetic_profile_risk`), and explain ORs "
        "& clusters (`get_model_and_cluster_summary`). **Out of scope:** prescribing/treatment "
        "advice, N-year survival curves, and unmeasured biomarkers (e.g., cholesterol, creatinine)."
    )

    chip_specs = [
        (":material/filter_alt: Subgroup: women 70–80, 2+ MLTC", DEFAULT_EXAMPLE_QUESTIONS[0]),
        (":material/compare_arrows: What-if: 65yo man, 0 vs 2 MLTC", DEFAULT_EXAMPLE_QUESTIONS[1]),
        (":material/gpp_maybe: Guardrail: prescribing / 5-yr risk", DEFAULT_EXAMPLE_QUESTIONS[2]),
    ]
    chip_cols = st.columns(len(chip_specs))
    for idx, (col, (chip_label, chip_question)) in enumerate(
        zip(chip_cols, chip_specs, strict=True)
    ):
        if col.button(chip_label, key=f"starter_chip_{idx}", width="stretch"):
            if config.is_configured or idx == 2:
                _run_live_or_guardrail_query(chip_question, df, bundle, cohort_summary, config)
            elif idx < len(saved_examples):
                st.session_state["active_ai_result"] = saved_examples[idx]

    with st.form("ai_question_form"):
        user_question = st.text_input(
            "Ask a question about the synthetic MLTC cohort or a hypothetical patient profile",
            placeholder=(
                "e.g. Compare mortality risk for a 72-year-old widowed man with 0 vs 3 conditions"
            ),
        )
        submitted = st.form_submit_button(
            "Run bounded agent",
            icon=":material/send:",
            type="primary",
        )

    if submitted and user_question.strip():
        _run_live_or_guardrail_query(user_question.strip(), df, bundle, cohort_summary, config)

    if "active_ai_result" not in st.session_state and not config.is_configured and saved_examples:
        st.session_state["active_ai_result"] = saved_examples[0]

    active_result: AssistantResult | None = st.session_state.get("active_ai_result")
    if active_result is not None:
        _render_ai_result(active_result)

    if saved_examples and config.is_configured:
        with st.expander("Saved offline examples (for no-credential review)"):
            ex_cols = st.columns(len(saved_examples))
            for idx, (col, ex) in enumerate(zip(ex_cols, saved_examples, strict=True)):
                if col.button(
                    f"Load saved trace #{idx + 1}",
                    key=f"saved_ai_example_{idx}",
                    width="stretch",
                ):
                    st.session_state["active_ai_result"] = ex
                    st.rerun()
    elif not saved_examples and not config.is_configured:
        st.info("No saved offline examples found. You can still test out-of-scope refusals above.")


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
    options=[VIEW_RISK, VIEW_MODEL, VIEW_AI, VIEW_COHORT],
    default=VIEW_RISK,
    selection_mode="single",
    label_visibility="collapsed",
    key="active_view",
)

bundle = get_fitted_bundle()
if active_view == VIEW_MODEL:
    _render_model_and_clusters(bundle)
elif active_view == VIEW_AI:
    _render_ai_assistant(get_prepared_cohort(), bundle, get_cohort_summary())
elif active_view == VIEW_COHORT:
    _render_cohort_overview(get_prepared_cohort(), get_table1())
else:
    _render_risk_explorer(bundle)
