"""Bounded 4-tool grounded AI agent with typed exit gate, numeric verification, and OTel tracing."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from mltc_risk.cohort import CohortFilter, summarize_filtered_cohort
from mltc_risk.data import CohortSummary
from mltc_risk.model import (
    AnalysisArtifact,
    FittedModelBundle,
    PatientProfile,
    RiskPrediction,
    predict_patient_risk,
)

DEFAULT_SAVED_EXAMPLES_PATH = (
    Path(__file__).resolve().parents[2] / "artifacts" / "saved_ai_examples.json"
)
DEFAULT_BASE_URL = "https://api.z.ai/api/paas/v4/"
DEFAULT_MODEL = "glm-5.3-flash"
MAX_AGENT_ROUNDS = 5
MAX_REPAIR_RETRIES = 1

SYSTEM_PROMPT = """You are a bounded population-health research agent for a synthetic MLTC
(Multiple Long-Term Conditions) demonstration.

STRICT OPERATING RULES:
1. You NEVER see raw patient rows. Use ONLY the provided read-only/compute-only tools to retrieve
   aggregated cohort statistics, model odds ratios, cluster summaries, or synthetic profile
   predictions.
2. Call the relevant compute tool(s) BEFORE answering. Never invent or guess numbers from memory.
3. You MUST finish by calling the `submit_grounded_answer` tool — it is the ONLY valid exit.
4. Every number you cite in `answer` MUST come directly from the tool outputs returned in this run
   (use exact integer counts and match decimal precision; distinguish odds ratios from predicted
   mortality risk percentages). NEVER attach a fixed time horizon (e.g. "5-year" or "10-year") to
   predicted mortality risk — the model predicts recorded death status without a fixed horizon.
5. If a question asks for clinical/prescribing advice, causal claims, N-year survival curves, or
   variables not present in the dataset, call `submit_grounded_answer` with `status="refused"`
   and explain clearly what the dataset lacks.
6. Keep `answer` concise (3–5 sentences in plain English) and remind the reader that results come
   from synthetic data for research demonstration only.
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

_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])((?:(?<![0-9A-Za-z])-|(?<![0-9A-Za-z])\+)?(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:[eE][+-]?\d+)?)(%)?"
)
_CI_CONTEXT_PATTERN = re.compile(r"^\s*(?:CI\b|confidence interval\b)", re.IGNORECASE)
_WAVE_CONTEXT_PATTERN = re.compile(r"^\s*-?\s*waves?\b", re.IGNORECASE)
_CONDITION_COUNT_CONTEXT_PATTERN = re.compile(
    r"^\s*\+?\s*(?:(?:or|to|and|vs\.?|–|-)\s*\d+\+?\s+)?(?:long-term\s+)?conditions?\b",
    re.IGNORECASE,
)
_INCREASE_ODDS_CONTEXT_PATTERN = re.compile(
    r"^\s*(?:higher|greater|increased)\s+(?:\w+\s+){0,2}odds\b",
    re.IGNORECASE,
)
_UNSUPPORTED_HORIZON_OUTPUT_PATTERN = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|fifteen|twenty|thirty)\s*-?\s*year\s+(?:mortality|survival)\b",
    re.IGNORECASE,
)
_HORIZON_NEGATION_PATTERN = re.compile(
    r"\b(?:not|no|cannot|can't|without|never|does\s+not|do\s+not|unable\s+to|lacks?)\b",
    re.IGNORECASE,
)


def _find_asserted_unsupported_horizon(text: str) -> str | None:
    """Return an asserted N-year mortality/survival phrase, ignoring negated disclaimers."""
    for match in _UNSUPPORTED_HORIZON_OUTPUT_PATTERN.finditer(text):
        window = text[max(0, match.start() - 45) : match.start()]
        clause_prefix = re.split(r"[.!?;\n]", window)[-1]
        if not _HORIZON_NEGATION_PATTERN.search(clause_prefix):
            return match.group(0)
    return None


AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_model_and_cluster_summary",
            "description": (
                "Read-only tool returning aggregated cohort totals, missingness counts, "
                "unadjusted and sociodemographic-adjusted mortality odds ratios (with 95% CIs "
                "and ROC-AUC), the three co-occurring MLTC clusters, and synthetic Examples A & B."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_filtered_cohort",
            "description": (
                "Compute-only tool that filters the synthetic cohort in Python and returns ONLY "
                "aggregated statistics (matched n, mean age, deaths, crude mortality rate %, "
                "condition prevalences %, MLTC distribution). Never returns raw patient rows."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "wave2_only": {
                        "type": "boolean",
                        "description": "Restrict to Wave-2 MLTC cohort (default true).",
                    },
                    "sex": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["Woman", "Man"]},
                    },
                    "education": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "Less than upper secondary",
                                "Upper secondary / vocational",
                                "Tertiary",
                                "Other",
                            ],
                        },
                    },
                    "marital_status": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "Married",
                                "Widowed",
                                "Divorced",
                                "Never married",
                                "Partnered",
                                "Separated",
                            ],
                        },
                    },
                    "mltc_groups": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["0", "1", "2", "3+"]},
                    },
                    "age_min": {"type": "number", "minimum": 50, "maximum": 90},
                    "age_max": {"type": "number", "minimum": 50, "maximum": 90},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_synthetic_profile_risk",
            "description": (
                "Compute-only tool that runs the packaged sociodemographic-adjusted logistic "
                "regression model for a hypothetical synthetic patient profile (age 50–90) and "
                "returns predicted mortality risk %, 95% CI, 0-condition peer baseline %, "
                "risk difference (pp), and adjusted odds ratio."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "age": {"type": "number", "minimum": 50, "maximum": 90},
                    "sex": {"type": "string", "enum": ["Woman", "Man"]},
                    "education": {
                        "type": "string",
                        "enum": [
                            "Less than upper secondary",
                            "Upper secondary / vocational",
                            "Tertiary",
                            "Other",
                        ],
                    },
                    "marital_status": {
                        "type": "string",
                        "enum": [
                            "Married",
                            "Widowed",
                            "Divorced",
                            "Never married",
                            "Partnered",
                            "Separated",
                        ],
                    },
                    "high_blood_pressure": {"type": "boolean"},
                    "diabetes": {"type": "boolean"},
                    "cancer": {"type": "boolean"},
                    "lung_disease": {"type": "boolean"},
                },
                "required": ["age", "sex", "education", "marital_status"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_grounded_answer",
            "description": (
                "REQUIRED EXIT TOOL. Call this once you have gathered all needed tool outputs "
                "to submit your final verified plain-English answer (or typed refusal). "
                "Every number in `answer` will be checked deterministically against tool outputs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["answered", "refused"],
                        "description": "Use 'refused' if the dataset cannot answer the question.",
                    },
                    "answer": {
                        "type": "string",
                        "description": "Concise 3–5 sentence plain-English answer or refusal.",
                    },
                    "evidence_sources": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tool names or fields used (e.g. query_filtered_cohort).",
                    },
                    "limitation_note": {
                        "type": "string",
                        "description": "Brief reminder of synthetic data / observational limits.",
                    },
                },
                "required": ["status", "answer", "evidence_sources", "limitation_note"],
                "additionalProperties": False,
            },
        },
    },
]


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


class GroundedAnswer(BaseModel):
    """Typed exit payload validated when the agent calls `submit_grounded_answer`."""

    status: Literal["answered", "refused"]
    answer: str = Field(min_length=1)
    evidence_sources: list[str] = Field(default_factory=list)
    limitation_note: str = (
        "Results come from synthetic cohort data for research demonstration only."
    )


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
    """OpenTelemetry GenAI-aligned audit trace for one bounded-agent run."""

    trace_id: str
    timestamp_utc: str
    mode: Literal["live_api", "offline_replay", "guardrail_refusal", "deterministic_fallback"]
    gen_ai_system: str = "openai_compatible"
    provider_host: str
    gen_ai_request_model: str
    gen_ai_response_id: str | None = None
    gen_ai_usage_input_tokens: int | None = None
    gen_ai_usage_output_tokens: int | None = None
    tool_calls_count: int = 0
    repair_attempts: int = 0
    total_latency_ms: float
    raw_rows_sent: int = 0
    grounding_bytes: int
    spans: list[TraceSpan]


class AssistantResult(BaseModel):
    """Complete, JSON-serializable output of a bounded grounded-agent query."""

    question: str
    status: Literal[
        "answered", "flagged_unverified", "refused_out_of_scope", "deterministic_fallback"
    ]
    answer: str
    evidence_sources: list[str] = Field(default_factory=list)
    limitation_note: str | None = None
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


def _format_prediction_payload(pred: RiskPrediction) -> dict[str, Any]:
    return {
        "label": pred.profile.label,
        "age": pred.profile.age,
        "sex": pred.profile.sex,
        "education": pred.profile.education,
        "marital_status": pred.profile.marital_status,
        "high_blood_pressure": pred.profile.high_blood_pressure,
        "diabetes": pred.profile.diabetes,
        "cancer": pred.profile.cancer,
        "lung_disease": pred.profile.lung_disease,
        "n_conditions": pred.n_conditions,
        "mltc_group": pred.mltc_group,
        "predicted_risk_pct": round(pred.predicted_probability * 100, 2),
        "ci_low_pct": round(pred.ci_low * 100, 2),
        "ci_high_pct": round(pred.ci_high * 100, 2),
        "baseline_zero_condition_risk_pct": round(
            pred.baseline_zero_condition_probability * 100, 2
        ),
        "absolute_risk_difference_pct": pred.absolute_risk_difference_pct,
        "adjusted_odds_ratio_vs_zero": pred.adjusted_odds_ratio_vs_zero,
    }


def build_grounding_payload(
    cohort_summary: CohortSummary,
    artifact: AnalysisArtifact,
    active_prediction: RiskPrediction | None = None,
) -> dict[str, Any]:
    """Assemble a strictly aggregated, privacy-safe JSON payload for LLM grounding."""
    dropped_cc = cohort_summary.n_wave2_mltc - cohort_summary.n_complete_case
    pct_dropped = (
        round((dropped_cc / cohort_summary.n_wave2_mltc) * 100, 2)
        if cohort_summary.n_wave2_mltc
        else 0.0
    )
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
            "n_dropped_complete_case": dropped_cc,
            "pct_dropped_complete_case": pct_dropped,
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
            _format_prediction_payload(ex) for ex in artifact.synthetic_examples
        ],
        "plain_english_summary": artifact.plain_english_summary,
        "methodology_notes": artifact.methodology_notes,
        "cannot_answer": [
            "Individual clinical, diagnostic, or prescribing/treatment recommendations",
            "Causal claims (observational synthetic cohort only)",
            "Time-to-event / N-year survival curves (no baseline or survivor censoring dates)",
            "Conditions or biomarkers outside the four recorded baseline conditions",
        ],
    }

    if active_prediction is not None:
        payload["active_calculator_profile"] = _format_prediction_payload(active_prediction)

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
            if suffix == "%" and _INCREASE_ODDS_CONTEXT_PATTERN.match(trailing)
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


def _build_deterministic_fallback_answer(
    artifact: AnalysisArtifact,
    active_prediction: RiskPrediction | None,
) -> str:
    parts = [artifact.plain_english_summary]
    if active_prediction is not None:
        parts.append(
            f"Active synthetic profile ({int(active_prediction.profile.age)}-year-old "
            f"{active_prediction.profile.sex.lower()}, {active_prediction.n_conditions} "
            f"condition(s)): predicted mortality risk "
            f"{active_prediction.predicted_probability * 100:.2f}% "
            f"(95% CI {active_prediction.ci_low * 100:.2f}%–"
            f"{active_prediction.ci_high * 100:.2f}%, "
            f"adjusted OR {active_prediction.adjusted_odds_ratio_vs_zero:.2f} vs 0 conditions)."
        )
    return " ".join(parts)


def _execute_compute_tool(
    tool_name: str,
    raw_args: dict[str, Any],
    base_payload: dict[str, Any],
    prepared_df: pd.DataFrame | None,
    bundle: FittedModelBundle | None,
) -> dict[str, Any]:
    """Execute one read-only or compute-only tool locally (never exposing raw patient rows)."""
    if tool_name == "get_model_and_cluster_summary":
        if raw_args:
            return {
                "error": (
                    "get_model_and_cluster_summary accepts no arguments; "
                    f"received unexpected keys: {sorted(raw_args)}."
                )
            }
        return base_payload

    if tool_name == "query_filtered_cohort":
        if prepared_df is None:
            return {"error": "Prepared cohort DataFrame is not available in this context."}
        try:
            flt = CohortFilter.model_validate(raw_args)
            stats = summarize_filtered_cohort(prepared_df, flt)
            return {"filter": flt.model_dump(exclude_none=True), "result": stats.model_dump()}
        except (ValidationError, ValueError) as exc:
            return {"error": str(exc)}

    if tool_name == "predict_synthetic_profile_risk":
        if bundle is None:
            return {"error": "Fitted model bundle is not available in this context."}
        try:
            profile = PatientProfile.model_validate(raw_args)
            pred = predict_patient_risk(bundle, profile)
            return _format_prediction_payload(pred)
        except (ValidationError, ValueError) as exc:
            return {"error": str(exc)}

    return {"error": f"Unknown tool: {tool_name}"}


AgentEventCallback = Callable[[str, str, dict[str, Any] | None], None]


def answer_analysis_question(
    question: str,
    cohort_summary: CohortSummary,
    artifact: AnalysisArtifact,
    config: LLMConfig,
    active_prediction: RiskPrediction | None = None,
    prepared_df: pd.DataFrame | None = None,
    bundle: FittedModelBundle | None = None,
    client: Any | None = None,
    fallback_on_error: bool = False,
    on_event: AgentEventCallback | None = None,
) -> AssistantResult:
    """Run the bounded 4-tool grounded agent with typed exit gate and numeric verification."""
    trace_start = time.perf_counter()
    trace_id = uuid.uuid4().hex
    timestamp_utc = datetime.now(UTC).isoformat(timespec="seconds")
    spans: list[TraceSpan] = []

    def _emit(phase: str, message: str, detail: dict[str, Any] | None = None) -> None:
        if on_event is not None:
            on_event(phase, message, detail)

    # Span 1: Base grounding context (0 raw rows)
    t0 = time.perf_counter()
    base_payload = build_grounding_payload(cohort_summary, artifact, active_prediction)
    evidence_pool: dict[str, Any] = {"base_summary": base_payload, "tool_outputs": []}
    base_bytes = len(json.dumps(base_payload).encode("utf-8"))
    spans.append(
        TraceSpan(
            name="build_grounding_payload",
            status="ok",
            duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            attributes={"raw_rows_sent": 0, "grounding_bytes": base_bytes},
        )
    )

    # Span 2: Deterministic pre-call guardrail
    t1 = time.perf_counter()
    in_scope, refusal_reason = check_question_scope(question)
    guard_ms = round((time.perf_counter() - t1) * 1000, 2)
    spans.append(
        TraceSpan(
            name="scope_guardrail",
            status="ok" if in_scope else "refused",
            duration_ms=guard_ms,
            attributes={"in_scope": in_scope},
        )
    )
    scope_label = "in scope" if in_scope else "refused out of scope"
    _emit(
        "step_done" if in_scope else "step_error",
        f"Scope guardrail: {scope_label} ({guard_ms:.1f} ms)",
        {"in_scope": in_scope},
    )

    if not in_scope:
        refusal_text = (
            f"I cannot answer that question from this dataset. {refusal_reason} "
            "I can query aggregated cohort subgroups, run synthetic profile risk predictions, "
            "or explain the unadjusted vs adjusted odds ratios and three MLTC clusters."
        )
        t_ver = time.perf_counter()
        verification = verify_numeric_grounding(refusal_text, evidence_pool)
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
            grounding_bytes=base_bytes,
            spans=spans,
        )
        return AssistantResult(
            question=question,
            status="refused_out_of_scope",
            answer=refusal_text,
            evidence_sources=["scope_guardrail"],
            refusal_reason=refusal_reason,
            verification=verification,
            trace=trace,
            grounding_payload=evidence_pool,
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

    active_context_note = ""
    if active_prediction is not None:
        active_context_note = (
            f"\nActive calculator profile context: "
            f"{json.dumps(_format_prediction_payload(active_prediction))}"
        )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}{active_context_note}"},
    ]

    total_in_tokens = 0
    total_out_tokens = 0
    has_token_usage = False
    last_response_id: str | None = None
    tool_calls_count = 0
    repair_attempts = 0
    final_answer_text = ""
    final_status: Literal["answered", "flagged_unverified", "refused_out_of_scope"] = "answered"
    final_sources: list[str] = []
    final_limitation: str | None = None
    final_verification: VerificationResult | None = None
    typed_exit_accepted = False

    try:
        for round_idx in range(1, MAX_AGENT_ROUNDS + 1):
            _emit("llm_start", f"Inferencing with {config.model} (round {round_idx})...", None)
            t_llm = time.perf_counter()
            completion = llm_client.chat.completions.create(
                model=config.model,
                temperature=0.1,
                messages=messages,
                tools=AGENT_TOOLS,
                tool_choice="auto",
            )
            llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)
            msg = completion.choices[0].message
            last_response_id = getattr(completion, "id", last_response_id)

            usage = getattr(completion, "usage", None)
            in_tok = int(usage.prompt_tokens) if usage and usage.prompt_tokens is not None else None
            out_tok = (
                int(usage.completion_tokens)
                if usage and usage.completion_tokens is not None
                else None
            )
            if in_tok is not None and out_tok is not None:
                total_in_tokens += in_tok
                total_out_tokens += out_tok
                has_token_usage = True

            tool_calls = getattr(msg, "tool_calls", None) or []
            requested_names = [tc.function.name for tc in tool_calls]
            spans.append(
                TraceSpan(
                    name=f"gen_ai.chat.completions (round {round_idx})",
                    status="ok",
                    duration_ms=llm_ms,
                    attributes={
                        "gen_ai.request.model": config.model,
                        "gen_ai.response.id": last_response_id,
                        "gen_ai.usage.input_tokens": in_tok,
                        "gen_ai.usage.output_tokens": out_tok,
                        "tool_calls": requested_names,
                    },
                )
            )
            next_action = ", ".join(requested_names) if requested_names else "text reply"
            _emit(
                "step_done",
                f"LLM round {round_idx} complete ({llm_ms:.0f} ms) → {next_action}",
                {"model": config.model, "tool_calls": requested_names},
            )

            # Append assistant turn to conversation history
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
            }
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ]
            messages.append(assistant_msg)

            if not tool_calls:
                final_answer_text = (msg.content or "").strip()
                if round_idx < MAX_AGENT_ROUNDS:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Please finish by calling the `submit_grounded_answer` tool "
                                "with your verified answer."
                            ),
                        }
                    )
                    continue
                break

            exited_cleanly = False
            for tc in tool_calls:
                fn_name = tc.function.name
                try:
                    parsed_args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(parsed_args, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                except (json.JSONDecodeError, ValueError) as exc:
                    err_payload = {"error": f"Invalid tool arguments: {exc}"}
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(err_payload),
                        }
                    )
                    spans.append(
                        TraceSpan(
                            name=f"tool:{fn_name}",
                            status="error",
                            duration_ms=0.0,
                            attributes={"error": str(exc)},
                        )
                    )
                    continue

                if fn_name == "submit_grounded_answer":
                    t_exit = time.perf_counter()
                    try:
                        typed = GroundedAnswer.model_validate(parsed_args)
                    except ValidationError as exc:
                        err_out = {"ok": False, "error": f"Schema validation failed: {exc}"}
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(err_out),
                            }
                        )
                        spans.append(
                            TraceSpan(
                                name="exit:submit_grounded_answer",
                                status="error",
                                duration_ms=round((time.perf_counter() - t_exit) * 1000, 2),
                                attributes={"error": str(exc)},
                            )
                        )
                        continue

                    final_answer_text = typed.answer.strip()
                    final_sources = list(typed.evidence_sources)
                    final_limitation = typed.limitation_note

                    if typed.status == "refused":
                        final_status = "refused_out_of_scope"
                        final_verification = verify_numeric_grounding(
                            final_answer_text, evidence_pool
                        )
                        spans.append(
                            TraceSpan(
                                name="exit:submit_grounded_answer",
                                status="refused",
                                duration_ms=round((time.perf_counter() - t_exit) * 1000, 2),
                                attributes={"model_refusal": True},
                            )
                        )
                        typed_exit_accepted = True
                        exited_cleanly = True
                        break

                    if not evidence_pool["tool_outputs"]:
                        if round_idx < MAX_AGENT_ROUNDS:
                            no_tool_feedback = {
                                "ok": False,
                                "error": (
                                    "You must call at least one compute tool "
                                    "(get_model_and_cluster_summary, query_filtered_cohort, or "
                                    "predict_synthetic_profile_risk) before submitting an answer."
                                ),
                            }
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": json.dumps(no_tool_feedback),
                                }
                            )
                            spans.append(
                                TraceSpan(
                                    name="exit:submit_grounded_answer (no tool evidence)",
                                    status="error",
                                    duration_ms=round((time.perf_counter() - t_exit) * 1000, 2),
                                    attributes={"error": "No compute tool called before exit"},
                                )
                            )
                            continue
                        break

                    live_evidence: dict[str, Any] = {
                        "tool_outputs": evidence_pool["tool_outputs"],
                    }
                    if active_prediction is not None:
                        live_evidence["active_calculator_profile"] = _format_prediction_payload(
                            active_prediction
                        )
                    verification = verify_numeric_grounding(final_answer_text, live_evidence)
                    asserted_horizon = _find_asserted_unsupported_horizon(final_answer_text)
                    if asserted_horizon is not None:
                        verification = VerificationResult(
                            passed=False,
                            total_numbers_checked=verification.total_numbers_checked,
                            verified_count=verification.verified_count,
                            unverified_numbers=[
                                *verification.unverified_numbers,
                                f"unsupported horizon '{asserted_horizon}'",
                            ],
                            details=verification.details,
                        )
                    final_verification = verification
                    if verification.passed:
                        spans.append(
                            TraceSpan(
                                name="exit:submit_grounded_answer",
                                status="ok",
                                duration_ms=round((time.perf_counter() - t_exit) * 1000, 2),
                                attributes={
                                    "verified_count": verification.verified_count,
                                    "total_numbers_checked": verification.total_numbers_checked,
                                    "passed": True,
                                },
                            )
                        )
                        _emit(
                            "exit_gate",
                            (
                                f"Validated exit gate: {verification.verified_count}/"
                                f"{verification.total_numbers_checked} numbers matched"
                            ),
                            {"passed": True},
                        )
                        typed_exit_accepted = True
                        exited_cleanly = True
                        break

                    if repair_attempts < MAX_REPAIR_RETRIES and round_idx < MAX_AGENT_ROUNDS:
                        repair_attempts += 1
                        repair_feedback = {
                            "ok": False,
                            "unverified_numbers": verification.unverified_numbers,
                            "instruction": (
                                "Your answer failed deterministic grounding checks (unverified "
                                "numbers or unsupported time horizon). Rewrite `answer` using "
                                "ONLY exact values returned by the tools, without fixed time "
                                "horizons like '5-year', and call `submit_grounded_answer` again."
                            ),
                        }
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(repair_feedback),
                            }
                        )
                        spans.append(
                            TraceSpan(
                                name="exit:submit_grounded_answer (repair requested)",
                                status="error",
                                duration_ms=round((time.perf_counter() - t_exit) * 1000, 2),
                                attributes={
                                    "unverified_numbers": verification.unverified_numbers,
                                    "repair_attempt": repair_attempts,
                                },
                            )
                        )
                        _emit(
                            "step_error",
                            "Numeric check flagged mismatch — requesting bounded repair retry",
                            {"unverified_numbers": verification.unverified_numbers},
                        )
                        continue

                    final_status = "flagged_unverified"
                    spans.append(
                        TraceSpan(
                            name="exit:submit_grounded_answer (budget exhausted)",
                            status="error",
                            duration_ms=round((time.perf_counter() - t_exit) * 1000, 2),
                            attributes={
                                "unverified_numbers": verification.unverified_numbers,
                                "passed": False,
                            },
                        )
                    )
                    typed_exit_accepted = True
                    exited_cleanly = True
                    break

                # Execute read-only / compute-only tool
                t_tool = time.perf_counter()
                tool_calls_count += 1
                tool_output = _execute_compute_tool(
                    fn_name, parsed_args, base_payload, prepared_df, bundle
                )
                tool_ms = round((time.perf_counter() - t_tool) * 1000, 2)
                tool_succeeded = "error" not in tool_output
                if tool_succeeded:
                    # Retain only validated tool outputs (never raw/rejected arguments).
                    evidence_pool["tool_outputs"].append({"tool": fn_name, "output": tool_output})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_output),
                    }
                )
                spans.append(
                    TraceSpan(
                        name=f"tool:{fn_name}",
                        status="ok" if tool_succeeded else "error",
                        duration_ms=tool_ms,
                        attributes={
                            "arguments": parsed_args,
                            "raw_rows_returned": 0,
                            "output": tool_output,
                        },
                    )
                )
                _emit(
                    "tool_done" if tool_succeeded else "step_error",
                    f"Computed tool `{fn_name}` ({tool_ms:.1f} ms · 0 raw rows)",
                    {"arguments": parsed_args, "output": tool_output},
                )

            if exited_cleanly:
                break

    except Exception as exc:
        if not fallback_on_error:
            raise
        spans.append(
            TraceSpan(
                name="gen_ai.chat.completions (provider error)",
                status="error",
                duration_ms=0.0,
                attributes={"error": str(exc)},
            )
        )
        fallback_text = _build_deterministic_fallback_answer(artifact, active_prediction)
        fallback_ver = verify_numeric_grounding(fallback_text, evidence_pool)
        trace = ExecutionTrace(
            trace_id=trace_id,
            timestamp_utc=timestamp_utc,
            mode="deterministic_fallback",
            provider_host=config.provider_host,
            gen_ai_request_model=config.model,
            gen_ai_response_id=last_response_id,
            gen_ai_usage_input_tokens=total_in_tokens if has_token_usage else None,
            gen_ai_usage_output_tokens=total_out_tokens if has_token_usage else None,
            tool_calls_count=tool_calls_count,
            repair_attempts=repair_attempts,
            total_latency_ms=round((time.perf_counter() - trace_start) * 1000, 2),
            grounding_bytes=len(json.dumps(evidence_pool).encode("utf-8")),
            spans=spans,
        )
        return AssistantResult(
            question=question,
            status="deterministic_fallback",
            answer=fallback_text,
            evidence_sources=["deterministic_model_summary"],
            limitation_note=(
                f"LLM provider unavailable ({type(exc).__name__}); displaying verified "
                "deterministic summary from synthetic cohort data."
            ),
            verification=fallback_ver,
            trace=trace,
            grounding_payload=evidence_pool,
        )

    if not typed_exit_accepted or not final_answer_text.strip():
        spans.append(
            TraceSpan(
                name="agent_budget_exhausted",
                status="error",
                duration_ms=0.0,
                attributes={"max_rounds": MAX_AGENT_ROUNDS},
            )
        )
        fallback_text = _build_deterministic_fallback_answer(artifact, active_prediction)
        fallback_ver = verify_numeric_grounding(fallback_text, evidence_pool)
        trace = ExecutionTrace(
            trace_id=trace_id,
            timestamp_utc=timestamp_utc,
            mode="deterministic_fallback",
            provider_host=config.provider_host,
            gen_ai_request_model=config.model,
            gen_ai_response_id=last_response_id,
            gen_ai_usage_input_tokens=total_in_tokens if has_token_usage else None,
            gen_ai_usage_output_tokens=total_out_tokens if has_token_usage else None,
            tool_calls_count=tool_calls_count,
            repair_attempts=repair_attempts,
            total_latency_ms=round((time.perf_counter() - trace_start) * 1000, 2),
            grounding_bytes=len(json.dumps(evidence_pool).encode("utf-8")),
            spans=spans,
        )
        return AssistantResult(
            question=question,
            status="deterministic_fallback",
            answer=fallback_text,
            evidence_sources=["deterministic_model_summary"],
            limitation_note=(
                "Agent reached its round budget without submitting a final answer; "
                "displaying verified deterministic summary from synthetic cohort data."
            ),
            verification=fallback_ver,
            trace=trace,
            grounding_payload=evidence_pool,
        )

    if final_verification is None:
        final_verification = verify_numeric_grounding(final_answer_text, evidence_pool)

    trace = ExecutionTrace(
        trace_id=trace_id,
        timestamp_utc=timestamp_utc,
        mode="live_api",
        provider_host=config.provider_host,
        gen_ai_request_model=config.model,
        gen_ai_response_id=last_response_id,
        gen_ai_usage_input_tokens=total_in_tokens if has_token_usage else None,
        gen_ai_usage_output_tokens=total_out_tokens if has_token_usage else None,
        tool_calls_count=tool_calls_count,
        repair_attempts=repair_attempts,
        total_latency_ms=round((time.perf_counter() - trace_start) * 1000, 2),
        grounding_bytes=len(json.dumps(evidence_pool).encode("utf-8")),
        spans=spans,
    )
    return AssistantResult(
        question=question,
        status=final_status,
        answer=final_answer_text,
        evidence_sources=final_sources,
        limitation_note=final_limitation,
        verification=final_verification,
        trace=trace,
        grounding_payload=evidence_pool,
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
    "What is the crude mortality rate and diabetes prevalence among women aged 70–80 "
    "with 2 or 3+ long-term conditions?",
    "Compare the predicted mortality risk of a 65-year-old married man with upper secondary "
    "education and 0 conditions versus the same man with diabetes and lung disease.",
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
            prepared_df=prepared,
            bundle=bundle,
        )
        for q in DEFAULT_EXAMPLE_QUESTIONS
    ]
    return save_offline_examples(results, output_path)


if __name__ == "__main__":
    saved = capture_live_examples()
    print(f"Saved live AI examples to {saved}")
