# MLTC Risk & AI Engineering Prototype

> **Research Demonstration Only — Synthetic Data**  
> All analyses and prototypes in this repository use synthetic data (`data/interview_dataset_sample.dta`) and are not intended for clinical decision-making.

## Overview

Prototype repository for the University of Southampton (HMAI) **Research Fellow in AI Engineering and Commercialisation** interview task.

- **Cohort & Table 1 (`src/mltc_risk/data.py`, `cohort.py`):** Typed Stata loader preserving variable/value labels (`dead` = vital status vs `survived` = 9-wave participation; `.o:other` preserved), compact Table 1 across Full (`16,731`), Wave-2 (`9,170`), and Complete-Case (`9,156`) cohorts, and aggregated-only cohort filtering.
- **Statistical Modelling & Clustering (`src/mltc_risk/model.py`):** Unadjusted vs sociodemographic-adjusted binary logistic regression (ORs with 95% CIs, ROC-AUC `0.603 → 0.785`), packaged Pydantic-validated risk predictor (`predict_patient_risk`), two synthetic examples (`3.40%` vs `9.85%`), and three mutually exclusive co-occurring MLTC clusters (`n = 1,430`).
- **Bounded 4-Tool AI Agent (`src/mltc_risk/assistant.py`):** *"Compiler, not a chatbot"* architecture using the official OpenAI SDK (defaulting to Z.AI `glm-5.3-flash`, swappable via `LLM_BASE_URL`) with read-only/compute-only Python tools (`0` raw patient rows leave Python), a typed exit gate (`submit_grounded_answer`), deterministic numeric verification with 1-retry bounded repair, pre-call scope guardrails, OpenTelemetry GenAI-aligned tracing, and saved offline examples (`artifacts/saved_ai_examples.json`).
- **Interactive Prototype (`app.py`):** Locally runnable (and Streamlit Community Cloud–ready) 4-view UI: **Risk explorer**, **Model & clusters**, **AI assistant & trace**, and **Cohort & Table 1**.

## Bounded AI Architecture

```mermaid
flowchart TD
    subgraph DATA["Deterministic Data & Model Layer (Pure Python — 0 Raw Rows Leave Here)"]
        DTA["Synthetic Stata File (16,731 rows)"] --> CLEAN["data.py: Labels, .o:other, dead vs survived"]
        CLEAN --> MODEL["model.py: Wave-2 Logit (n=9,156) + 3 Clusters (n=1,430)"]
        CLEAN --> FILTER["cohort.py: Aggregated subgroup filter"]
    end

    Q["User Question"] --> GUARD{"Pre-call scope_guardrail"}
    GUARD -->|"Out of scope (0 tokens)"| REFUSE["Deterministic Refusal"]
    GUARD -->|"In scope"| P1

    subgraph P1["Phase 1: Gather Evidence (Compute Tool Loop — Required First)"]
        LLM1["OpenAI SDK → Z.AI glm-5.3-flash"] -->|"Call compute tool(s)"| TOOLS["Read/Compute Tools: get_model_and_cluster_summary · query_filtered_cohort · predict_synthetic_profile_risk"]
        TOOLS -->|"Aggregated JSON only (0 raw rows)"| LLM1
    end

    MODEL -.-> TOOLS
    FILTER -.-> TOOLS

    P1 -->|"Once >=1 tool output collected"| P2

    subgraph P2["Phase 2: Verified Exit Gate (Only Valid Exit)"]
        EXIT["submit_grounded_answer(status, answer, evidence_sources)"] --> VER{"verify_numeric_grounding + horizon check"}
        VER -->|"All claims verified"| PASS["Verified Answer + Live Step Trace"]
        VER -->|"Mismatch (<=1 repair retry)"| P1
        VER -->|"Budget exhausted"| FLAG["Flagged Unverified Answer (status = flagged_unverified)"]
    end
```

## Quickstart

```bash
# Install dependencies (requires uv: https://docs.astral.sh/uv/)
uv sync

# Launch the Streamlit prototype locally (works without API keys via offline replay)
uv run streamlit run app.py

# Run all automated checks (including Brief Checks #1, #2, and #3)
uv run pytest -v

# Run linter and formatter checks
uv run ruff check .
uv run ruff format --check .
```

## Live LLM Configuration (Optional)

Copy `.env.example` to `.env` (gitignored) to enable live queries with any OpenAI-compatible provider (Z.AI, OpenAI, OpenRouter, or local Ollama/vLLM):

```env
LLM_API_KEY=your-api-key-here
LLM_BASE_URL=https://api.z.ai/api/paas/v4/
LLM_MODEL=glm-5.3-flash
```

To refresh `artifacts/saved_ai_examples.json` with live traces from your configured model:

```bash
uv run python -m mltc_risk.assistant
```
