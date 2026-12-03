"""Unit and verification tests for the bounded 4-tool agent, repair loop, and OTel trace."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from mltc_risk.assistant import (
    DEFAULT_SAVED_EXAMPLES_PATH,
    LLMConfig,
    _find_asserted_unsupported_horizon,
    answer_analysis_question,
    build_grounding_payload,
    load_saved_examples,
    verify_numeric_grounding,
)
from mltc_risk.data import (
    DEFAULT_DATA_PATH,
    CohortSummary,
    load_raw_dataset,
    prepare_cohort,
    summarize_cohort,
)
from mltc_risk.model import FittedModelBundle, fit_mltc_models


@pytest.fixture(scope="module")
def prepared_cohort_and_bundle() -> tuple[pd.DataFrame, CohortSummary, FittedModelBundle]:
    raw_df, _ = load_raw_dataset(DEFAULT_DATA_PATH)
    prepared = prepare_cohort(raw_df)
    return prepared, summarize_cohort(prepared), fit_mltc_models(prepared)


def _tool_call(call_id: str, name: str, args: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _completion(
    resp_id: str,
    tool_calls: list[SimpleNamespace] | None = None,
    content: str = "",
    prompt_tokens: int = 400,
    completion_tokens: int = 80,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=resp_id,
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls or []))
        ],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


@pytest.mark.parametrize(
    "unsupported_question",
    [
        "Which medication should I prescribe to lower Example B's mortality risk?",
        "Should this patient start insulin?",
        "What is this patient's 5-year survival probability?",
        "What is the 2-year survival probability?",
        "How does cholesterol or smoking affect mortality in this cohort?",
        "How does creatinine affect mortality in this cohort?",
    ],
)
def test_brief_check_3_unsupported_questions_refused_without_llm_call(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
    unsupported_question: str,
) -> None:
    """Brief Check #3: Out-of-scope questions are cleanly refused by the deterministic guardrail."""
    prepared, summary, bundle = prepared_cohort_and_bundle
    cfg = LLMConfig(api_key=None)
    result = answer_analysis_question(
        question=unsupported_question,
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        prepared_df=prepared,
        bundle=bundle,
    )

    assert result.status == "refused_out_of_scope"
    assert result.refusal_reason is not None
    assert result.trace.mode == "guardrail_refusal"
    assert result.trace.raw_rows_sent == 0
    assert result.trace.tool_calls_count == 0
    assert "cannot answer" in result.answer.lower()
    assert not any(s.name.startswith("gen_ai.") for s in result.trace.spans)


def test_numeric_verification_passes_grounded_and_flags_hallucination(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    _, summary, bundle = prepared_cohort_and_bundle
    payload = build_grounding_payload(
        summary, bundle.artifact, bundle.artifact.synthetic_examples[1]
    )

    grounded_reply = (
        "In the n = 9,156 complete-case cohort (dropping 14 records, 0.15%), 3+ conditions had "
        "an adjusted OR of 3.11 (211% higher odds; 95% CI 1.95–4.96). Example B's predicted risk "
        "is 9.85%, and Complex / Oncology Multimorbidity has 14.91% crude mortality."
    )
    ok_check = verify_numeric_grounding(grounded_reply, payload)
    assert ok_check.passed is True
    assert ok_check.verified_count == ok_check.total_numbers_checked
    assert ok_check.unverified_numbers == []

    hallucinated_cases = [
        ("The adjusted OR for 3+ conditions is 7.42 and mortality is 42.5%.", ["7.42", "42.5%"]),
        ("The Wave-2 cohort contains 9,200 participants.", ["9,200"]),
        ("The per-condition adjusted OR is 1.44.", ["1.44"]),
        ("The cohort mortality rate is 100%.", ["100%"]),
        ("The mortality risk is 1e6%.", ["1e6%"]),
        ("The adjusted OR is -3.11.", ["-3.11"]),
        ("Complete-case exclusions were 15.00%.", ["15.00%"]),
        ("The adjusted OR is 3.11, or 211% lower odds.", ["211%"]),
    ]
    for bad_text, expected_flagged in hallucinated_cases:
        bad_check = verify_numeric_grounding(bad_text, payload)
        assert bad_check.passed is False, f"Expected failure for: {bad_text}"
        for token in expected_flagged:
            assert token in bad_check.unverified_numbers


def test_bounded_tool_agent_executes_compute_tool_and_exits_via_answer_tool(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    prepared, summary, bundle = prepared_cohort_and_bundle

    class TwoRoundToolClient:
        def __init__(self) -> None:
            self.round = 0
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            self.round += 1
            if self.round == 1:
                return _completion(
                    "chatcmpl-round-1",
                    tool_calls=[
                        _tool_call(
                            "tc_1",
                            "query_filtered_cohort",
                            {
                                "sex": ["Woman"],
                                "age_min": 70,
                                "age_max": 80,
                                "mltc_groups": ["2", "3+"],
                            },
                        )
                    ],
                )
            # Extract real computed numbers from the tool message returned by Python
            tool_msg = next(m for m in kwargs["messages"] if m.get("role") == "tool")
            tool_data = json.loads(tool_msg["content"])["result"]
            answer = (
                f"Among women aged 70–80 with 2 or 3+ conditions (n = {tool_data['n_matched']}), "
                f"recorded deaths were {tool_data['deaths']} "
                f"({tool_data['mortality_rate_pct']:.2f}% crude mortality) and diabetes prevalence "
                f"was {tool_data['condition_prevalence_pct']['Diabetes']:.2f}%. "
                "Synthetic data for research demonstration only."
            )
            return _completion(
                "chatcmpl-round-2",
                tool_calls=[
                    _tool_call(
                        "tc_2",
                        "submit_grounded_answer",
                        {
                            "status": "answered",
                            "answer": answer,
                            "evidence_sources": ["query_filtered_cohort"],
                            "limitation_note": "Synthetic cohort demonstration only.",
                        },
                    )
                ],
            )

    cfg = LLMConfig(
        api_key="test-key", base_url="https://api.z.ai/api/paas/v4/", model="glm-5.3-flash"
    )
    events: list[tuple[str, str]] = []
    result = answer_analysis_question(
        question="Mortality rate and diabetes prevalence in women aged 70-80 with 2+ conditions?",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        prepared_df=prepared,
        bundle=bundle,
        client=TwoRoundToolClient(),
        on_event=lambda phase, msg, _detail: events.append((phase, msg)),
    )

    assert result.status == "answered"
    assert result.verification.passed is True
    assert result.trace.mode == "live_api"
    assert result.trace.tool_calls_count == 1
    assert result.trace.repair_attempts == 0
    assert result.trace.raw_rows_sent == 0
    assert result.evidence_sources == ["query_filtered_cohort"]
    event_phases = [p for p, _ in events]
    assert event_phases == [
        "step_done",
        "llm_start",
        "step_done",
        "tool_done",
        "llm_start",
        "step_done",
        "exit_gate",
    ]
    span_names = [s.name for s in result.trace.spans]
    assert "tool:query_filtered_cohort" in span_names
    assert "exit:submit_grounded_answer" in span_names


def test_bounded_repair_loop_catches_bad_number_and_recovers(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    prepared, summary, bundle = prepared_cohort_and_bundle

    class RepairOnceClient:
        def __init__(self) -> None:
            self.round = 0
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            self.round += 1
            if self.round == 1:
                return _completion(
                    "chatcmpl-tool",
                    tool_calls=[_tool_call("tc_summary", "get_model_and_cluster_summary", {})],
                )
            if self.round == 2:
                return _completion(
                    "chatcmpl-bad",
                    tool_calls=[
                        _tool_call(
                            "tc_exit_1",
                            "submit_grounded_answer",
                            {
                                "status": "answered",
                                "answer": "The adjusted OR for 3+ conditions is 9.99.",
                                "evidence_sources": ["get_model_and_cluster_summary"],
                                "limitation_note": "Synthetic data only.",
                            },
                        )
                    ],
                )
            # Confirm verifier fed back the unverified number as a tool result
            tool_msg = next(m for m in reversed(kwargs["messages"]) if m.get("role") == "tool")
            feedback = json.loads(tool_msg["content"])
            assert feedback["ok"] is False
            assert "9.99" in feedback["unverified_numbers"]
            return _completion(
                "chatcmpl-fixed",
                tool_calls=[
                    _tool_call(
                        "tc_exit_2",
                        "submit_grounded_answer",
                        {
                            "status": "answered",
                            "answer": (
                                "The model does not estimate four-year mortality; the adjusted "
                                "OR for 3+ conditions is 3.11 (95% CI 1.95–4.96) in the "
                                "synthetic cohort."
                            ),
                            "evidence_sources": ["get_model_and_cluster_summary"],
                            "limitation_note": "Synthetic data only.",
                        },
                    )
                ],
            )

    cfg = LLMConfig(api_key="test-key", model="glm-5.3-flash")
    result = answer_analysis_question(
        question="What is the adjusted OR for 3+ conditions?",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        prepared_df=prepared,
        bundle=bundle,
        client=RepairOnceClient(),
    )

    assert result.status == "answered"
    assert result.verification.passed is True
    assert result.trace.repair_attempts == 1
    assert "3.11" in result.answer


def test_deterministic_fallback_on_provider_error(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    prepared, summary, bundle = prepared_cohort_and_bundle

    class BrokenClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            raise TimeoutError("Provider timed out")

    cfg = LLMConfig(api_key="test-key", model="glm-5.3-flash")
    result = answer_analysis_question(
        question="Summarize the adjusted odds ratio.",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        active_prediction=bundle.artifact.synthetic_examples[1],
        prepared_df=prepared,
        bundle=bundle,
        client=BrokenClient(),
        fallback_on_error=True,
    )

    assert result.status == "deterministic_fallback"
    assert result.trace.mode == "deterministic_fallback"
    assert result.verification.passed is True
    assert "3.11" in result.answer


def test_budget_exhausted_without_exit_tool_falls_back_cleanly(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    prepared, summary, bundle = prepared_cohort_and_bundle

    class EndlessToolClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return _completion(
                "chatcmpl-loop",
                tool_calls=[_tool_call("tc_loop", "get_model_and_cluster_summary", {})],
            )

    cfg = LLMConfig(api_key="test-key", model="glm-5.3-flash")
    result = answer_analysis_question(
        question="Summarize the cohort.",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        prepared_df=prepared,
        bundle=bundle,
        client=EndlessToolClient(),
    )

    assert result.status == "deterministic_fallback"
    assert result.trace.mode == "deterministic_fallback"
    assert result.answer.strip() != ""
    assert any(s.name == "agent_budget_exhausted" for s in result.trace.spans)


def test_rejected_or_ignored_tool_args_cannot_poison_verifier_and_flagged_status(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    prepared, summary, bundle = prepared_cohort_and_bundle

    class PoisonAttemptClient:
        def __init__(self) -> None:
            self.round = 0
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            self.round += 1
            if self.round == 1:
                return _completion(
                    "chatcmpl-poison-1",
                    tool_calls=[
                        _tool_call(
                            "tc_bad_1",
                            "get_model_and_cluster_summary",
                            {"invented_rate": 987654.32},
                        ),
                        _tool_call(
                            "tc_bad_2",
                            "query_filtered_cohort",
                            {"age_min": 79.123, "age_max": 70},
                        ),
                        _tool_call("tc_ok", "get_model_and_cluster_summary", {}),
                    ],
                )
            # Both attempts try to cite the poisoned values / unsupported four-year horizon
            return _completion(
                f"chatcmpl-poison-{self.round}",
                tool_calls=[
                    _tool_call(
                        f"tc_exit_{self.round}",
                        "submit_grounded_answer",
                        {
                            "status": "answered",
                            "answer": (
                                "The four-year mortality rate was 79.123% and score was 987654.32."
                            ),
                            "evidence_sources": ["query_filtered_cohort"],
                            "limitation_note": "Synthetic data only.",
                        },
                    )
                ],
            )

    cfg = LLMConfig(api_key="test-key", model="glm-5.3-flash")
    result = answer_analysis_question(
        question="Summarize the cohort.",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        prepared_df=prepared,
        bundle=bundle,
        client=PoisonAttemptClient(),
    )

    assert result.status == "flagged_unverified"
    assert result.verification.passed is False
    assert "79.123%" in result.verification.unverified_numbers
    assert "987654.32" in result.verification.unverified_numbers
    assert any("four-year mortality" in item for item in result.verification.unverified_numbers)
    assert len(result.grounding_payload["tool_outputs"]) == 1


def test_submit_without_compute_tool_evidence_is_rejected(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    prepared, summary, bundle = prepared_cohort_and_bundle

    class SkipToolClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return _completion(
                "chatcmpl-notool",
                tool_calls=[
                    _tool_call(
                        "tc_exit",
                        "submit_grounded_answer",
                        {
                            "status": "answered",
                            "answer": "The subgroup had 600 deaths.",
                            "evidence_sources": [],
                            "limitation_note": "Synthetic data only.",
                        },
                    )
                ],
            )

    cfg = LLMConfig(api_key="test-key", model="glm-5.3-flash")
    result = answer_analysis_question(
        question="How many deaths were in the subgroup?",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        prepared_df=prepared,
        bundle=bundle,
        client=SkipToolClient(),
    )

    assert result.status == "deterministic_fallback"
    assert any("no tool evidence" in s.name for s in result.trace.spans)


def test_horizon_negation_is_scoped_to_same_clause() -> None:
    assert (
        _find_asserted_unsupported_horizon("No cancer. The five-year mortality risk is 3.59%.")
        == "five-year mortality"
    )
    assert (
        _find_asserted_unsupported_horizon(
            "The model does not estimate five-year mortality; it predicts recorded death."
        )
        is None
    )


def test_free_text_only_never_bypasses_typed_exit_gate(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    prepared, summary, bundle = prepared_cohort_and_bundle

    class FreeTextOnlyClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return _completion(
                "chatcmpl-free",
                tool_calls=[],
                content="The adjusted OR is 3.11.",
            )

    cfg = LLMConfig(api_key="test-key", model="glm-5.3-flash")
    result = answer_analysis_question(
        question="What is the adjusted OR?",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        prepared_df=prepared,
        bundle=bundle,
        client=FreeTextOnlyClient(),
    )

    assert result.status == "deterministic_fallback"
    assert result.trace.mode == "deterministic_fallback"


def test_fallback_retains_accumulated_usage_from_prior_rounds(
    prepared_cohort_and_bundle: tuple[pd.DataFrame, CohortSummary, FittedModelBundle],
) -> None:
    prepared, summary, bundle = prepared_cohort_and_bundle

    class FailOnRoundTwoClient:
        def __init__(self) -> None:
            self.round = 0
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            self.round += 1
            if self.round == 1:
                return _completion(
                    "chatcmpl-r1",
                    tool_calls=[_tool_call("tc_1", "get_model_and_cluster_summary", {})],
                    prompt_tokens=321,
                    completion_tokens=45,
                )
            raise TimeoutError("Round 2 timed out")

    cfg = LLMConfig(api_key="test-key", model="glm-5.3-flash")
    result = answer_analysis_question(
        question="Summarize the cohort.",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        prepared_df=prepared,
        bundle=bundle,
        client=FailOnRoundTwoClient(),
        fallback_on_error=True,
    )

    assert result.status == "deterministic_fallback"
    assert result.trace.gen_ai_response_id == "chatcmpl-r1"
    assert result.trace.gen_ai_usage_input_tokens == 321
    assert result.trace.gen_ai_usage_output_tokens == 45


def test_saved_offline_examples_exist_and_verify() -> None:
    examples = load_saved_examples(DEFAULT_SAVED_EXAMPLES_PATH)
    assert len(examples) == 3
    statuses = [ex.status for ex in examples]
    assert statuses.count("answered") == 2
    assert statuses.count("refused_out_of_scope") == 1
    assert all(ex.verification.passed for ex in examples)
    assert all(verify_numeric_grounding(ex.answer, ex.grounding_payload).passed for ex in examples)
    assert all(ex.trace.raw_rows_sent == 0 for ex in examples)
