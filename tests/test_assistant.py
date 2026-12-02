"""Unit and verification tests for the grounded AI assistant, guardrail, and OTel trace."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mltc_risk.assistant import (
    DEFAULT_SAVED_EXAMPLES_PATH,
    LLMConfig,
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
def cohort_and_bundle() -> tuple[CohortSummary, FittedModelBundle]:
    raw_df, _ = load_raw_dataset(DEFAULT_DATA_PATH)
    prepared = prepare_cohort(raw_df)
    return summarize_cohort(prepared), fit_mltc_models(prepared)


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
    cohort_and_bundle: tuple[CohortSummary, FittedModelBundle],
    unsupported_question: str,
) -> None:
    """Brief Check #3: Out-of-scope questions are cleanly refused by the deterministic guardrail."""
    summary, bundle = cohort_and_bundle
    # Intentionally unconfigured key: guardrail must refuse before touching any external API.
    cfg = LLMConfig(api_key=None)
    result = answer_analysis_question(
        question=unsupported_question,
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
    )

    assert result.status == "refused_out_of_scope"
    assert result.refusal_reason is not None
    assert result.trace.mode == "guardrail_refusal"
    assert result.trace.raw_rows_sent == 0
    assert "cannot answer" in result.answer.lower()
    span_names = [s.name for s in result.trace.spans]
    assert "scope_guardrail" in span_names
    assert "gen_ai.chat.completions" not in span_names


def test_numeric_verification_passes_grounded_and_flags_hallucination(
    cohort_and_bundle: tuple[CohortSummary, FittedModelBundle],
) -> None:
    summary, bundle = cohort_and_bundle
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


def test_live_api_call_produces_verified_answer_and_otel_trace(
    cohort_and_bundle: tuple[CohortSummary, FittedModelBundle],
) -> None:
    summary, bundle = cohort_and_bundle
    stub_reply = (
        "After adjusting for age, sex, education, and marital status (n = 9,156), "
        "each additional condition is associated with 39% higher odds of recorded death "
        "(OR 1.39, 95% CI 1.25–1.54). Results are from synthetic data only."
    )

    class StubClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            assert kwargs["model"] == "glm-4.5"
            return SimpleNamespace(
                id="chatcmpl-test-123",
                choices=[SimpleNamespace(message=SimpleNamespace(content=stub_reply))],
                usage=SimpleNamespace(prompt_tokens=512, completion_tokens=84),
            )

    cfg = LLMConfig(api_key="test-key", base_url="https://api.z.ai/api/paas/v4/", model="glm-4.5")
    result = answer_analysis_question(
        question="What is the adjusted per-condition odds ratio?",
        cohort_summary=summary,
        artifact=bundle.artifact,
        config=cfg,
        active_prediction=bundle.artifact.synthetic_examples[1],
        client=StubClient(),
    )

    assert result.status == "answered"
    assert result.verification.passed is True
    assert result.trace.mode == "live_api"
    assert result.trace.provider_host == "api.z.ai"
    assert result.trace.gen_ai_response_id == "chatcmpl-test-123"
    assert result.trace.gen_ai_usage_input_tokens == 512
    assert result.trace.gen_ai_usage_output_tokens == 84
    assert result.trace.raw_rows_sent == 0
    assert [s.name for s in result.trace.spans] == [
        "build_grounding_payload",
        "scope_guardrail",
        "gen_ai.chat.completions",
        "verify_numeric_grounding",
    ]


def test_saved_offline_examples_exist_and_verify() -> None:
    examples = load_saved_examples(DEFAULT_SAVED_EXAMPLES_PATH)
    assert len(examples) == 3
    statuses = [ex.status for ex in examples]
    assert statuses.count("answered") == 2
    assert statuses.count("refused_out_of_scope") == 1
    assert all(ex.verification.passed for ex in examples)
    assert all(verify_numeric_grounding(ex.answer, ex.grounding_payload).passed for ex in examples)
    assert all(ex.trace.raw_rows_sent == 0 for ex in examples)
