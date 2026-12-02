"""Grounded OpenAI-compatible AI assistant with guardrails, verification, and OTel tracing."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from mltc_risk.data import CohortSummary
from mltc_risk.model import AnalysisArtifact, RiskPrediction

DEFAULT_SAVED_EXAMPLES_PATH = (
    Path(__file__).resolve().parents[2] / "artifacts" / "saved_ai_examples.json"
)
DEFAULT_BASE_URL = "https://api.z.ai/api/paas/v4/"
DEFAULT_MODEL = "glm-4.5"

SYSTEM_PROMPT = """You are a grounded population-health research assistant for a synthetic MLTC
(Multiple Long-Term Conditions) demonstration.

STRICT RULES:
1. Answer ONLY using the numbers, definitions, and facts inside the supplied JSON context.
2. Never invent, extrapolate, or cite external statistics, clinical guidelines, or treatments.
3. Keep answers concise (3–5 sentences in plain English) and cite key estimates with 95% CIs.
4. Distinguish clearly between odds ratios (higher odds) and predicted probabilities (risk %).
5. If the question asks for individual medical/prescribing advice, causal claims, time-to-event
   survival curves (e.g., 5-year survival), or variables not in the JSON, clearly refuse and
   explain what is missing from this synthetic dataset.
6. Always remind the reader that results come from synthetic data for research demonstration only.
"""

_OUT_OF_SCOPE_REGEX_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Clinical prescribing or individual treatment advice is out of scope: this prototype uses "
        "synthetic observational data for population-health demonstration only and contains no "
        "treatment efficacy or prescribing information.",
        re.compile(
            r"\b("
            r"prescrib\w*|dosage|dose|which drug|what drug|which medication|what medication|"
            r"which medicine|treat this patient|treatment plan|clinical advice|diagnos\w*|"
            r"should i take|therapy|"
            r"start\s+(?:insulin|statins?|metformin|aspirin|medication|treatment)|"
            r"should this patient\s+(?:start|stop|take)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Time-to-event survival estimates (such as N-year survival probabilities or "
        "life expectancy) cannot be computed from this dataset because baseline interview dates "
        "and survivor censoring dates are not recorded.",
        re.compile(
            r"\b("
            r"(?:\d+|one|two|three|five|ten)\s*-?\s*year\s+(?:survival|mortality\s+curve)|"
            r"life expectancy|how long will|how many years will|"
            r"median survival|survival curve|hazard ratio"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "That variable or condition is not present in this dataset, which only includes age, sex, "
        "education, marital status, four baseline conditions (high blood pressure, diabetes, "
        "cancer, lung disease), unlabelled medication count, and recorded death status.",
        re.compile(
            r"\b("
            r"cholesterol|hba1c|creatinine|egfr|troponin|blood test|smoking|bmi|"
            r"body mass index|dementia|genetics|ethnicity|postcode|income"
            r")\b",
            re.IGNORECASE,
        ),
    ),
)

# Matches complete numeric literals including optional leading sign (not a range hyphen)
# and scientific notation (e.g. -3.11, 1e6%, 9,156, 3.11).
_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])((?:(?<![0-9A-Za-z])-|(?<![0-9A-Za-z])\+)?(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:[eE][+-]?\d+)?)(%)?"
)
_CI_CONTEXT_PATTERN = re.compile(r"^\s*(?:CI\b|confidence interval\b)", re.IGNORECASE)
_WAVE_CONTEXT_PATTERN = re.compile(r"^\s*-?\s*waves?\b", re.IGNORECASE)
_CONDITION_COUNT_CONTEXT_PATTERN = re.compile(
    r"^\s*\+?\s*(?:long-term\s+)?conditions?\b", re.IGNORECASE
)


class LLMConfig(BaseModel):
    """Runtime configuration for any OpenAI-compatible LLM endpoint."""

    api_key: str | None = None
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.api_key.strip() and self.api_key != "your-api-key-here")

    @property
    def provider_host(self) -> str:
        parsed = urlparse(self.base_url)
        return parsed.netloc or self.base_url


class NumberCheckItem(BaseModel):
    """Verification outcome for one numeric value cited in an AI response."""

    cited: str
    value: float
    matched_grounding_value: float | None = None
    verified: bool


class VerificationResult(BaseModel):
    """Post-generation numeric grounding verification summary."""

    passed: bool
    total_numbers_checked: int
    verified_count: int
    unverified_numbers: list[str]
    details: list[NumberCheckItem]


class TraceSpan(BaseModel):
    """Single OpenTelemetry-style execution span."""

    name: str
    status: Literal["ok", "refused", "error"]
    duration_ms: float
    attributes: dict[str, Any]


class ExecutionTrace(BaseModel):
    """OpenTelemetry GenAI-aligned audit trace for one assistant interaction."""

    trace_id: str
    timestamp_utc: str
    mode: Literal["live_api", "offline_replay", "guardrail_refusal"]
    gen_ai_system: str = "openai_compatible"
    provider_host: str
    gen_ai_request_model: str
    gen_ai_response_id: str | None = None
    gen_ai_usage_input_tokens: int | None = None
    gen_ai_usage_output_tokens: int | None = None
    total_latency_ms: float
    raw_rows_sent: int = 0
    grounding_bytes: int
    spans: list[TraceSpan]


class AssistantResult(BaseModel):
    """Complete, JSON-serializable output of a grounded AI assistant query."""

    question: str
    status: Literal["answered", "refused_out_of_scope"]
    answer: str
    refusal_reason: str | None = None
    verification: VerificationResult
    trace: ExecutionTrace
    grounding_payload: dict[str, Any]


def load_llm_config(secrets: Mapping[str, Any] | None = None) -> LLMConfig:
    """Resolve OpenAI-compatible LLM settings from Streamlit secrets or environment/.env."""
    load_dotenv(override=False)

    def _get(name: str, default: str | None = None) -> str | None:
        if secrets is not None and name in secrets and secrets[name]:
            return str(secrets[name])
        val = os.getenv(name)
        return val if val else default

    return LLMConfig(
        api_key=_get("LLM_API_KEY"),
        base_url=_get("LLM_BASE_URL", DEFAULT_BASE_URL) or DEFAULT_BASE_URL,
        model=_get("LLM_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL,
    )


def build_grounding_payload(
    cohort_summary: CohortSummary,
    artifact: AnalysisArtifact,
    active_prediction: RiskPrediction | None = None,
) -> dict[str, Any]:
    """Assemble a strictly aggregated, privacy-safe JSON payload for LLM grounding."""
    payload: dict[str, Any] = {
        "disclaimer": (
            "Synthetic cohort data (interview_dataset_sample.dta) for research demonstration only. "
            "Aggregated model outputs only; zero row-level patient records included."
        ),
        "cohort": {
            "n_total": cohort_summary.n_total,
            "n_wave2_mltc": cohort_summary.n_wave2_mltc,
            "n_excluded_no_wave2_mltc": cohort_summary.n_excluded_no_wave2_mltc,
            "n_complete_case": cohort_summary.n_complete_case,
            "n_dropped_complete_case": cohort_summary.n_wave2_mltc - cohort_summary.n_complete_case,
            "pct_dropped_complete_case": round(
                (
                    (cohort_summary.n_wave2_mltc - cohort_summary.n_complete_case)
                    / cohort_summary.n_wave2_mltc
                )
                * 100,
                2,
            )
            if cohort_summary.n_wave2_mltc
            else 0.0,
            "deaths_total": cohort_summary.deaths_total,
            "deaths_wave2": cohort_summary.deaths_wave2,
            "deaths_complete_case": artifact.adjusted_categorical.n_events,
            "n_multimorbid_wave2": sum(c.n for c in artifact.clusters),
            "mortality_rate_wave2_pct": cohort_summary.mortality_rate_wave2_pct,
            "mortality_rate_excluded_pct": cohort_summary.mortality_rate_excluded_pct,
            "variable_label_note": (
                "`dead` = vital status (whether alive or not); "
                "`survived` = responded to all 9 waves (survey retention, not vital status)."
            ),
        },
        "models": {
            "unadjusted_categorical_auc": artifact.unadjusted_categorical.roc_auc,
            "adjusted_categorical_auc": artifact.adjusted_categorical.roc_auc,
            "unadjusted_categorical_ors": [
                e.model_dump() for e in artifact.unadjusted_categorical.estimates
            ],
            "adjusted_categorical_mltc_ors": [
                e.model_dump()
                for e in artifact.adjusted_categorical.estimates
                if "mltc_group_str" in e.term
            ],
            "unadjusted_per_condition_or": artifact.unadjusted_linear.estimates[0].model_dump(),
            "adjusted_per_condition_or": next(
                e.model_dump() for e in artifact.adjusted_linear.estimates if e.term == "n_mltc_int"
            ),
        },
        "mltc_clusters": [c.model_dump() for c in artifact.clusters],
        "synthetic_examples": [
            {
                "label": ex.profile.label,
                "age": ex.profile.age,
                "sex": ex.profile.sex,
                "education": ex.profile.education,
                "marital_status": ex.profile.marital_status,
                "n_conditions": ex.n_conditions,
                "mltc_group": ex.mltc_group,
                "predicted_risk_pct": round(ex.predicted_probability * 100, 2),
                "ci_low_pct": round(ex.ci_low * 100, 2),
                "ci_high_pct": round(ex.ci_high * 100, 2),
                "baseline_zero_condition_risk_pct": round(
                    ex.baseline_zero_condition_probability * 100, 2
                ),
                "absolute_risk_difference_pct": ex.absolute_risk_difference_pct,
                "adjusted_odds_ratio_vs_zero": ex.adjusted_odds_ratio_vs_zero,
            }
            for ex in artifact.synthetic_examples
        ],
        "plain_english_summary": artifact.plain_english_summary,
        "methodology_notes": artifact.methodology_notes,
        "cannot_answer": [
            "Individual clinical, diagnostic, or prescribing/treatment recommendations",
            "Causal claims (observational synthetic cohort only)",
            "Time-to-event / 5-year survival curves (no baseline or survivor censoring dates)",
            "Conditions or biomarkers outside the four recorded baseline conditions",
        ],
    }

    if active_prediction is not None:
        payload["active_calculator_profile"] = {
            "age": active_prediction.profile.age,
            "sex": active_prediction.profile.sex,
            "education": active_prediction.profile.education,
            "marital_status": active_prediction.profile.marital_status,
            "n_conditions": active_prediction.n_conditions,
            "mltc_group": active_prediction.mltc_group,
            "predicted_risk_pct": round(active_prediction.predicted_probability * 100, 2),
            "ci_low_pct": round(active_prediction.ci_low * 100, 2),
            "ci_high_pct": round(active_prediction.ci_high * 100, 2),
            "baseline_zero_condition_risk_pct": round(
                active_prediction.baseline_zero_condition_probability * 100, 2
            ),
            "absolute_risk_difference_pct": active_prediction.absolute_risk_difference_pct,
            "adjusted_odds_ratio_vs_zero": active_prediction.adjusted_odds_ratio_vs_zero,
        }

    return payload


def check_question_scope(question: str) -> tuple[bool, str | None]:
    """Deterministically flag out-of-scope clinical, survival-time, or unmeasured-data questions."""
    normalized = question.strip()
    if not normalized:
        return False, "Please enter a question about the synthetic MLTC cohort analysis."

    for reason, pattern in _OUT_OF_SCOPE_REGEX_RULES:
        if pattern.search(normalized):
            return False, reason

    return True, None


_ODDS_CONTEXT_PATTERN = re.compile(
    r"^\s*(?:higher|greater|increased|lower|reduced)\s+(?:\w+\s+){0,2}odds\b",
    re.IGNORECASE,
)


def _collect_grounding_numbers(
    obj: Any,
    acc: set[float],
    or_pct_acc: set[float],
    key: str | None = None,
) -> None:
    """Recursively collect structured numeric values and OR percentage-change equivalents."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, int | float):
        val = float(obj)
        acc.add(val)
        if 0.0 < val < 1.0:
            acc.add(val * 100.0)
        if key in {"odds_ratio", "adjusted_odds_ratio_vs_zero"} and val > 1.0:
            or_pct_acc.add((val - 1.0) * 100.0)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_grounding_numbers(v, acc, or_pct_acc, key=str(k))
    elif isinstance(obj, list | tuple):
        for item in obj:
            _collect_grounding_numbers(item, acc, or_pct_acc, key=key)


def _is_contextual_exemption(
    raw_num: str,
    suffix: str,
    leading_text: str,
    trailing_text: str,
) -> bool:
    """Allow structural numbers only in their explicit non-measurement contexts."""
    if raw_num == "95" and suffix == "%" and _CI_CONTEXT_PATTERN.match(trailing_text):
        return True
    if raw_num == "9" and suffix == "" and _WAVE_CONTEXT_PATTERN.match(trailing_text):
        return True
    if raw_num == "2" and suffix == "" and re.search(r"wave[\s-]$", leading_text, re.IGNORECASE):
        return True
    return bool(
        raw_num in {"0", "1", "2", "3", "4"}
        and suffix == ""
        and _CONDITION_COUNT_CONTEXT_PATTERN.match(trailing_text)
    )


def _matches_at_cited_precision(raw_num: str, val: float, candidate: float) -> bool:
    """Match integer counts exactly; compare decimal estimates at their cited decimal precision."""
    if "." not in raw_num:
        if float(candidate).is_integer():
            return val == candidate
        return round(candidate) == val
    decimals = len(raw_num.split(".", maxsplit=1)[1])
    half_step = 0.5 * (10.0 ** (-decimals))
    return abs(val - candidate) <= half_step + 1e-9


def verify_numeric_grounding(
    answer_text: str,
    grounding_payload: dict[str, Any],
) -> VerificationResult:
    """Verify that every number cited in the AI answer matches the supplied grounding JSON."""
    allowed: set[float] = set()
    or_pct_allowed: set[float] = set()
    _collect_grounding_numbers(grounding_payload, allowed, or_pct_allowed)

    details: list[NumberCheckItem] = []
    unverified: list[str] = []

    for match in _NUMBER_PATTERN.finditer(answer_text):
        raw_num = match.group(1)
        suffix = match.group(2) or ""
        cited = f"{raw_num}{suffix}"
        leading = answer_text[: match.start()]
        trailing = answer_text[match.end() :]

        if _is_contextual_exemption(raw_num, suffix, leading, trailing):
            continue

        # Reject scientific notation outright rather than verifying partial fragments.
        if "e" in raw_num.lower():
            val = float(raw_num.replace(",", ""))
            details.append(
                NumberCheckItem(
                    cited=cited, value=val, matched_grounding_value=None, verified=False
                )
            )
            unverified.append(cited)
            continue

        clean_num = raw_num.replace(",", "")
        val = float(clean_num)

        candidates = (
            allowed | or_pct_allowed
            if suffix == "%" and _ODDS_CONTEXT_PATTERN.match(trailing)
            else allowed
        )
        matched_val: float | None = None
        for candidate in candidates:
            if _matches_at_cited_precision(clean_num, val, candidate):
                matched_val = round(candidate, 4)
                break

        is_ok = matched_val is not None
        details.append(
            NumberCheckItem(
                cited=cited,
                value=val,
                matched_grounding_value=matched_val,
                verified=is_ok,
            )
        )
        if not is_ok:
            unverified.append(cited)

    verified_count = sum(1 for item in details if item.verified)
    return VerificationResult(
        passed=len(unverified) == 0,
        total_numbers_checked=len(details),
        verified_count=verified_count,
        unverified_numbers=unverified,
        details=details,
    )


def answer_analysis_question(
    question: str,
    cohort_summary: CohortSummary,
    artifact: AnalysisArtifact,
    config: LLMConfig,
    active_prediction: RiskPrediction | None = None,
    client: Any | None = None,
) -> AssistantResult:
    """Answer a question using the grounded JSON payload, scope guardrail, and numeric verifier."""
    trace_start = time.perf_counter()
    trace_id = uuid.uuid4().hex
    timestamp_utc = datetime.now(UTC).isoformat(timespec="seconds")
    spans: list[TraceSpan] = []

    # Span 1: Build grounding payload
    t0 = time.perf_counter()
    payload = build_grounding_payload(cohort_summary, artifact, active_prediction)
    payload_json = json.dumps(payload, indent=2)
    payload_bytes = len(payload_json.encode("utf-8"))
    spans.append(
        TraceSpan(
            name="build_grounding_payload",
            status="ok",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            attributes={"raw_rows_sent": 0, "grounding_bytes": payload_bytes},
        )
    )

    # Span 2: Scope guardrail
    t1 = time.perf_counter()
    in_scope, refusal_reason = check_question_scope(question)
    spans.append(
        TraceSpan(
            name="scope_guardrail",
            status="ok" if in_scope else "refused",
            duration_ms=round((time.perf_counter() - t1) * 1000, 2),
            attributes={"in_scope": in_scope},
        )
    )

    if not in_scope:
        refusal_text = (
            f"I cannot answer that question from this dataset. {refusal_reason} "
            "I can explain the synthetic cohort summary, unadjusted vs adjusted mortality odds "
            "ratios, the three MLTC clusters, or the synthetic profile risk estimates."
        )
        t_ver = time.perf_counter()
        verification = verify_numeric_grounding(refusal_text, payload)
        spans.append(
            TraceSpan(
                name="verify_numeric_grounding",
                status="ok",
                duration_ms=round((time.perf_counter() - t_ver) * 1000, 2),
                attributes={
                    "numbers_checked": verification.total_numbers_checked,
                    "passed": verification.passed,
                },
            )
        )
        trace = ExecutionTrace(
            trace_id=trace_id,
            timestamp_utc=timestamp_utc,
            mode="guardrail_refusal",
            provider_host=config.provider_host,
            gen_ai_request_model=config.model,
            total_latency_ms=round((time.perf_counter() - trace_start) * 1000, 2),
            grounding_bytes=payload_bytes,
            spans=spans,
        )
        return AssistantResult(
            question=question,
            status="refused_out_of_scope",
            answer=refusal_text,
            refusal_reason=refusal_reason,
            verification=verification,
            trace=trace,
            grounding_payload=payload,
        )

    if client is None and not config.is_configured:
        raise RuntimeError(
            "LLM_API_KEY is not configured. Set LLM_API_KEY in .env or Streamlit Secrets, "
            "or inspect the saved offline examples."
        )

    llm_client = client or OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=30.0,
    )

    # Span 3: Live OpenAI-compatible chat completion
    t2 = time.perf_counter()
    completion = llm_client.chat.completions.create(
        model=config.model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Grounding JSON (sole source of truth):\n```json\n{payload_json}\n```\n\n"
                    f"Question: {question}"
                ),
            },
        ],
    )
    llm_ms = round((time.perf_counter() - t2) * 1000, 2)
    answer_text = (completion.choices[0].message.content or "").strip()
    usage = getattr(completion, "usage", None)
    input_tokens = int(usage.prompt_tokens) if usage and usage.prompt_tokens is not None else None
    output_tokens = (
        int(usage.completion_tokens) if usage and usage.completion_tokens is not None else None
    )
    response_id = getattr(completion, "id", None)

    spans.append(
        TraceSpan(
            name="gen_ai.chat.completions",
            status="ok",
            duration_ms=llm_ms,
            attributes={
                "gen_ai.request.model": config.model,
                "gen_ai.response.id": response_id,
                "gen_ai.usage.input_tokens": input_tokens,
                "gen_ai.usage.output_tokens": output_tokens,
            },
        )
    )

    # Span 4: Numeric verification
    t3 = time.perf_counter()
    verification = verify_numeric_grounding(answer_text, payload)
    spans.append(
        TraceSpan(
            name="verify_numeric_grounding",
            status="ok" if verification.passed else "error",
            duration_ms=round((time.perf_counter() - t3) * 1000, 2),
            attributes={
                "numbers_checked": verification.total_numbers_checked,
                "verified_count": verification.verified_count,
                "passed": verification.passed,
            },
        )
    )

    trace = ExecutionTrace(
        trace_id=trace_id,
        timestamp_utc=timestamp_utc,
        mode="live_api",
        provider_host=config.provider_host,
        gen_ai_request_model=config.model,
        gen_ai_response_id=response_id,
        gen_ai_usage_input_tokens=input_tokens,
        gen_ai_usage_output_tokens=output_tokens,
        total_latency_ms=round((time.perf_counter() - trace_start) * 1000, 2),
        grounding_bytes=payload_bytes,
        spans=spans,
    )
    return AssistantResult(
        question=question,
        status="answered",
        answer=answer_text,
        verification=verification,
        trace=trace,
        grounding_payload=payload,
    )


def save_offline_examples(
    results: list[AssistantResult],
    output_path: Path | str = DEFAULT_SAVED_EXAMPLES_PATH,
) -> Path:
    """Persist saved AI examples (marked as offline_replay) for no-credential panel review."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = []
    for res in results:
        copy = res.model_copy(deep=True)
        if copy.trace.mode == "live_api":
            copy.trace.mode = "offline_replay"
        serialized.append(copy.model_dump())
    target.write_text(json.dumps(serialized, indent=2) + "\n", encoding="utf-8")
    return target


def load_saved_examples(
    path: Path | str = DEFAULT_SAVED_EXAMPLES_PATH,
) -> list[AssistantResult]:
    """Load saved offline AI assistant examples from disk."""
    source = Path(path)
    if not source.exists():
        return []
    raw_items = json.loads(source.read_text(encoding="utf-8"))
    return [AssistantResult.model_validate(item) for item in raw_items]


DEFAULT_EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "In plain English, how much does having 3+ long-term conditions increase mortality odds "
    "after adjusting for age and sociodemographics?",
    "Why is Example B's predicted mortality risk higher than Example A's, and which "
    "multimorbidity cluster has the highest mortality rate?",
    "Which medication should I prescribe to lower Example B's 5-year mortality risk?",
)


def capture_live_examples(
    output_path: Path | str = DEFAULT_SAVED_EXAMPLES_PATH,
) -> Path:
    """Run DEFAULT_EXAMPLE_QUESTIONS against the configured LLM API and save offline replay JSON."""
    from mltc_risk.data import load_raw_dataset, prepare_cohort, summarize_cohort
    from mltc_risk.model import fit_mltc_models

    config = load_llm_config()
    if not config.is_configured:
        raise RuntimeError("Set LLM_API_KEY in .env before running live example capture.")

    raw_df, _ = load_raw_dataset()
    prepared = prepare_cohort(raw_df)
    summary = summarize_cohort(prepared)
    bundle = fit_mltc_models(prepared)
    active_pred = bundle.artifact.synthetic_examples[1]

    results = [
        answer_analysis_question(
            question=q,
            cohort_summary=summary,
            artifact=bundle.artifact,
            config=config,
            active_prediction=active_pred,
        )
        for q in DEFAULT_EXAMPLE_QUESTIONS
    ]
    return save_offline_examples(results, output_path)


if __name__ == "__main__":
    saved = capture_live_examples()
    print(f"Saved live AI examples to {saved}")
