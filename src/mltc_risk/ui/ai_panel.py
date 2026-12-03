"""Shared AI Analyst renderer and contextual side-drawer dialog.

Calls only the public API of `mltc_risk.assistant` without modifying it.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mltc_risk import (
    DEFAULT_EXAMPLE_QUESTIONS,
    AssistantResult,
    CohortSummary,
    FittedModelBundle,
    LLMConfig,
    PatientProfile,
    answer_analysis_question,
    load_llm_config,
    predict_patient_risk,
)
from mltc_risk.ui.shared import (
    format_timestamp_short,
    get_active_workflow_context_summary,
    get_cohort_summary,
    get_fitted_bundle,
    get_prepared_cohort,
    get_saved_ai_examples,
)
from mltc_risk.workspace_db import (
    WorkflowNotFoundError,
    WorkflowType,
    list_workflow_runs,
    log_workflow_run,
)


def _get_llm_config() -> LLMConfig:
    try:
        secrets_map = dict(st.secrets)
    except Exception:
        secrets_map = None
    return load_llm_config(secrets=secrets_map)


def render_ai_result(result: AssistantResult, *, compact: bool = False) -> None:
    """Render answer card, connected step timeline, telemetry strip, and numeric audit."""
    trace = result.trace
    ver = result.verification

    with st.container(border=True):
        st.markdown(f"**Question:** {result.question}")

        trace_label = (
            f"Agent activity trace · {len(trace.spans)} steps · {trace.total_latency_ms:.0f} ms · "
            f"{trace.tool_calls_count} tool call(s) · {trace.raw_rows_sent} raw rows"
        )
        outer_state = "error" if any(s.status == "error" for s in trace.spans) else "complete"
        expand_trace = bool(st.session_state.get("expand_ai_trace", False)) and not compact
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
    ver_label = (
        f"Passed ({trace.repair_attempts} repair)"
        if ver.passed
        else f"Flagged ({len(ver.unverified_numbers)})"
    )
    tok_text = (
        f"{trace.gen_ai_usage_input_tokens} in / {trace.gen_ai_usage_output_tokens} out"
        if trace.gen_ai_usage_input_tokens is not None
        and trace.gen_ai_usage_output_tokens is not None
        else "0 LLM tokens spent"
    )

    if compact:
        c1, c2 = st.columns(2)
        c1.metric(
            "Numbers verified",
            f"{ver.verified_count}/{ver.total_numbers_checked} matched",
            delta=ver_label,
            delta_color="normal" if ver.passed else "inverse",
            border=True,
        )
        c2.metric(
            "Privacy & latency",
            f"{trace.raw_rows_sent} raw rows",
            delta=f"{trace.total_latency_ms:.0f} ms · {trace.tool_calls_count} tool(s)",
            delta_color="off",
            border=True,
        )
        return

    t1, t2, t3, t4 = st.columns(4)
    t1.metric(
        "Execution mode",
        mode_labels[trace.mode],
        delta=f"{trace.provider_host} · {trace.gen_ai_request_model}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    t2.metric(
        "Numbers verified",
        f"{ver.verified_count}/{ver.total_numbers_checked} matched",
        delta=ver_label,
        delta_color="normal" if ver.passed else "inverse",
        help="Every number cited in the AI reply is checked against Python tool outputs.",
        border=True,
        height="stretch",
    )
    t3.metric(
        "Latency & tools",
        f"{trace.total_latency_ms:.0f} ms",
        delta=f"{trace.tool_calls_count} tool(s) · {tok_text}",
        delta_color="off",
        border=True,
        height="stretch",
    )
    t4.metric(
        "Privacy & request ID",
        f"{trace.raw_rows_sent} raw rows sent",
        delta=trace.gen_ai_response_id or f"trace {trace.trace_id[:8]}",
        delta_color="off",
        border=True,
        height="stretch",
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
                alt="Audit of every number cited in the AI response against Python tool outputs",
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


def run_ai_query(
    question: str,
    df: pd.DataFrame,
    bundle: FittedModelBundle,
    cohort_summary: CohortSummary,
    config: LLMConfig,
    *,
    workflow_id: str | None = None,
) -> AssistantResult | None:
    """Execute a question through the bounded 4-tool agent and log the run to SQLite."""
    active_profile: PatientProfile = st.session_state["saved_profile"]
    active_pred = predict_patient_risk(bundle, active_profile)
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

    try:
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
    except RuntimeError as exc:
        live_box.update(label="Live API key not configured", state="error", expanded=False)
        st.error(str(exc), title="Live API key not configured", icon=":material/key_off:")
        return None

    final_state = "error" if result.status == "flagged_unverified" else "complete"
    live_box.update(
        label=f"Finished {len(result.trace.spans)} steps in {result.trace.total_latency_ms:.0f} ms",
        state=final_state,
        expanded=False,
    )
    st.session_state["active_ai_result"] = result
    st.session_state["expand_ai_trace"] = True

    if workflow_id:
        run_status = (
            "refused"
            if result.status == "refused_out_of_scope"
            else ("flagged" if result.status == "flagged_unverified" else "completed")
        )
        try:
            log_workflow_run(
                workflow_id=workflow_id,
                status=run_status,
                summary=result.question[:120],
                metrics={
                    "mode": result.trace.mode,
                    "latency_ms": round(result.trace.total_latency_ms, 1),
                    "tool_calls": result.trace.tool_calls_count,
                    "verified_numbers": (
                        f"{result.verification.verified_count}/"
                        f"{result.verification.total_numbers_checked}"
                    ),
                },
                trace_json=result.model_dump_json(),
            )
        except WorkflowNotFoundError:
            st.warning(
                "The AI response is shown below, but this run could not be saved because the "
                "parent workflow was deleted.",
                icon=":material/info:",
            )
    return result


def _prefill_ai_question(prompt_text: str) -> None:
    """Populate the AI Analyst question input without auto-executing."""
    st.session_state["ai_question_input"] = prompt_text


def render_agent_status_badge(config: LLMConfig | None = None) -> None:
    """Render the live/offline agent status badge."""
    cfg = config or _get_llm_config()
    if cfg.is_configured:
        st.badge(
            f"Live · {cfg.model}",
            icon=":material/bolt:",
            color="green",
        )
    else:
        st.badge(
            "Offline replay",
            icon=":material/history:",
            color="blue",
        )


def render_agent_info_popover(config: LLMConfig | None = None) -> None:
    """Render an icon-only popover summarizing agent endpoint, tools, and guardrails."""
    cfg = config or _get_llm_config()
    with st.popover("", icon=":material/info:", help="Capabilities & scope"):
        if cfg.is_configured:
            st.markdown(f"**Endpoint:** `{cfg.provider_host}` (`{cfg.model}`)")
        else:
            st.markdown(
                "**Mode:** Offline replay (no `LLM_API_KEY` set). "
                "Starter prompts match saved GLM traces; unsupported questions still run live."
            )
        st.markdown(
            """
            **In scope (read-only Python tools · 0 raw patient rows):**
            - `query_filtered_cohort` — aggregated subgroup stats & prevalence
            - `predict_synthetic_profile_risk` — live adjusted risk comparisons
            - `get_model_and_cluster_summary` — ORs, 95% CIs, and MLTC clusters

            **Out of scope (refused before LLM call):**
            - Clinical prescribing, treatment, or diagnostic advice
            - Fixed time-horizon survival (e.g. 5-year survival curves)
            - Unmeasured biomarkers (cholesterol, creatinine, BMI, smoking)
            """
        )


def _render_agent_status_bar(config: LLMConfig) -> None:
    """Render status badge and info popover side by side for compact drawer layouts."""
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        render_agent_status_badge(config)
        render_agent_info_popover(config)


def render_ai_analyst_workflow(
    workflow_id: str,
    df: pd.DataFrame,
    bundle: FittedModelBundle,
    cohort_summary: CohortSummary,
) -> None:
    """Render the full-page AI Analyst workflow with starter chips, trace, and run history."""
    config = _get_llm_config()
    saved_examples = get_saved_ai_examples()

    chip_specs = [
        (":material/filter_alt: Subgroup: women 70–80, 2+ MLTC", DEFAULT_EXAMPLE_QUESTIONS[0]),
        (":material/compare_arrows: What-if: 65yo man, 0 vs 2 MLTC", DEFAULT_EXAMPLE_QUESTIONS[1]),
        (":material/gpp_maybe: Guardrail: prescribing / 5-yr risk", DEFAULT_EXAMPLE_QUESTIONS[2]),
    ]
    chip_cols = st.columns(len(chip_specs))
    for idx, (col, (chip_label, chip_question)) in enumerate(
        zip(chip_cols, chip_specs, strict=True)
    ):
        col.button(
            chip_label,
            key=f"starter_chip_{idx}",
            width="stretch",
            on_click=_prefill_ai_question,
            args=(chip_question,),
        )

    with st.form("ai_question_form"):
        user_question = st.text_input(
            "Ask a question about the synthetic MLTC cohort or a hypothetical patient profile",
            placeholder="Ask about subgroups, risk comparisons, or odds ratios...",
            key="ai_question_input",
        )
        submitted = st.form_submit_button(
            "Execute",
            icon=":material/send:",
            type="primary",
        )

    if submitted and user_question.strip():
        query_text = user_question.strip()
        matched_saved = next(
            (
                ex
                for ex in saved_examples
                if ex.question.strip().lower() == query_text.lower()
                and ex.status != "refused_out_of_scope"
            ),
            None,
        )
        if not config.is_configured and matched_saved is not None:
            st.session_state["active_ai_result"] = matched_saved
        else:
            run_ai_query(
                query_text,
                df,
                bundle,
                cohort_summary,
                config,
                workflow_id=workflow_id,
            )

    if "active_ai_result" not in st.session_state and not config.is_configured and saved_examples:
        st.session_state["active_ai_result"] = saved_examples[0]

    active_result: AssistantResult | None = st.session_state.get("active_ai_result")
    if active_result is not None:
        render_ai_result(active_result, compact=False)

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

    runs = list_workflow_runs(workflow_id=workflow_id, limit=10)
    if runs:
        st.divider()
        st.subheader("Workflow run history")
        run_rows = [
            {
                "Run time": format_timestamp_short(r.created_at),
                "Status": r.status,
                "Question": r.summary,
                "Verified": r.metrics.get("verified_numbers", "—"),
                "Latency (ms)": r.metrics.get("latency_ms", "—"),
            }
            for r in runs
        ]
        st.dataframe(
            pd.DataFrame(run_rows),
            width="stretch",
            hide_index=True,
            alt="History of recent AI Analyst runs stored in the workspace database",
        )


@st.dialog("AI Analyst", width="large", position="right")
def open_ai_assistant_drawer(source_workflow_type: WorkflowType, source_workflow_id: str) -> None:
    """Contextual right-side drawer so users can ask the AI Analyst from any workflow."""
    ctx = get_active_workflow_context_summary(source_workflow_type)
    config = _get_llm_config()
    saved_examples = get_saved_ai_examples()

    _render_agent_status_bar(config)
    st.caption(f"From **{ctx['source_workflow']}** · {ctx['context_note']}")

    if config.is_configured:
        st.caption("Suggested contextual prompts")
        for idx, prompt_text in enumerate(ctx["suggested_prompts"]):
            if st.button(
                prompt_text,
                key=f"drawer_prompt_{source_workflow_type}_{idx}",
                icon=":material/auto_awesome:",
                width="stretch",
            ):
                run_ai_query(
                    prompt_text,
                    get_prepared_cohort(),
                    get_fitted_bundle(),
                    get_cohort_summary(),
                    config,
                    workflow_id=source_workflow_id,
                )
    elif saved_examples:
        st.caption("Saved offline replay questions (no API key configured)")
        for idx, saved_ex in enumerate(saved_examples):
            if st.button(
                saved_ex.question,
                key=f"drawer_saved_{source_workflow_type}_{idx}",
                icon=":material/history:",
                width="stretch",
            ):
                st.session_state["active_ai_result"] = saved_ex
    else:
        st.caption("No saved offline replays available. You can test guardrail refusals below.")

    with st.form("drawer_ai_form"):
        drawer_q = st.text_input(
            "Ask a question",
            placeholder="Ask about subgroups, risk comparisons, or odds ratios...",
        )
        drawer_submit = st.form_submit_button(
            "Execute",
            icon=":material/send:",
            type="primary",
            width="stretch",
        )

    if drawer_submit and drawer_q.strip():
        run_ai_query(
            drawer_q.strip(),
            get_prepared_cohort(),
            get_fitted_bundle(),
            get_cohort_summary(),
            config,
            workflow_id=source_workflow_id,
        )

    active_result: AssistantResult | None = st.session_state.get("active_ai_result")
    if active_result is not None:
        render_ai_result(active_result, compact=True)

    st.divider()
    if st.button(
        "Open full AI Analyst workflow",
        key="drawer_jump_full_ai",
        icon=":material/open_in_new:",
        width="stretch",
    ):
        st.session_state["active_workflow_id"] = "wf_ai_analyst"
        st.rerun()
