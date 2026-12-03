# MLTC Studio

A population-health analytics and bounded AI agent prototype for exploring Multiple Long-Term Conditions (MLTC) mortality risk on synthetic cohort data.

**Live Demo:** [Launch MLTC Studio on Streamlit Community Cloud](https://southampton-interview-2grylxq8rtpjjqheodu5zh.streamlit.app/) *(no API key or local setup required)*

> **Research Demonstration Only — Synthetic Data**  
> All analyses use synthetic data (`data/interview_dataset_sample.dta`) and are not intended for clinical decision-making.

## Quickstart

```bash
# Install dependencies (requires uv: https://docs.astral.sh/uv/)
uv sync

# Launch MLTC Studio locally (works without API keys via offline replay)
uv run streamlit run app.py

# Run tests, linter, and format checks
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```

## What's Inside

- **Data Sources (`app_pages/data_sources.py`)** — Read-only synthetic cohort overview, automated data-quality checks, cohort attrition funnel, Table 1 CSV export, and enterprise connector previews.
- **Workflows Hub (`app_pages/workflows.py`)** — Launch and track task-oriented workflows backed by a local SQLite workspace store (`artifacts/workspace.db`): **Cohort profiling**, **Risk modeling & phenotyping**, **Risk simulation**, and **AI analyst**.
- **Contextual AI Analyst (`src/mltc_risk/ui/ai_panel.py`, `assistant.py`)** — Available both as a standalone workflow and as a right-side drawer from any other workflow, with live step traces, numeric grounding verification, and OTel JSON export.
- **Interactive Visualizations (`src/mltc_risk/ui/charts.py`)** — Apache ECharts charts on a clean light theme (`.streamlit/config.toml`) for condition prevalence, MLTC distributions, odds-ratio attenuation, cluster mortality, and counterfactual risk comparisons.

## Bounded AI Agent Flow

```mermaid
flowchart LR
    Q["User Question"] --> GUARD{"Pre-call Guardrail"}
    GUARD -->|"Out of scope (0 tokens)"| REFUSE["Refuse"]
    GUARD -->|"In scope"| GATHER

    subgraph GATHER["Step 1: Gather Evidence"]
        LLM["LLM (glm-5.3-flash)"] <-->|"Tool call / aggregated JSON (0 raw rows)"| TOOLS["Read-Only Tools: cohort · risk · ORs"]
    end

    GATHER -->|"Submit draft"| EXIT

    subgraph EXIT["Step 2: Verify & Exit"]
        GATE["submit_grounded_answer"] --> CHECK{"Numeric & Horizon Check"}
        CHECK -->|"Pass"| DONE["Verified Answer + Live Trace"]
        CHECK -->|"Budget hit"| FLAG["Flagged Answer"]
    end

    CHECK -.->|"Mismatch (<=1 retry)"| LLM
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

## Technical Details

- **Cohort & Table 1 (`src/mltc_risk/data.py`, `cohort.py`):** Typed Stata loader preserving variable/value labels (`dead` = vital status vs `survived` = 9-wave participation; `.o:other` preserved as `"Other"`), compact Table 1 across Full (`16,731`), Wave-2 (`9,170`), and Complete-Case (`9,156`) cohorts, and aggregated-only cohort filtering.
- **Statistical Modelling & Clustering (`src/mltc_risk/model.py`):** Unadjusted vs sociodemographic-adjusted binary logistic regression (ORs with 95% CIs, ROC-AUC `0.603 → 0.785`), Pydantic-validated risk predictor (`predict_patient_risk`), two synthetic benchmark profiles (`3.40%` vs `9.85%`), and three mutually exclusive co-occurring MLTC clusters (`n = 1,430`).
- **Bounded 4-Tool AI Agent (`src/mltc_risk/assistant.py`):** *"Compiler, not a chatbot"* design built on the official OpenAI SDK with read-only/compute-only Python tools (`0` raw patient rows leave Python), typed exit gate (`submit_grounded_answer`), deterministic numeric verification with 1-retry bounded repair, pre-call scope guardrails, OpenTelemetry GenAI-aligned tracing, and offline saved replay (`artifacts/saved_ai_examples.json`).
- **Workspace Persistence (`src/mltc_risk/workspace_db.py`):** Stdlib `sqlite3` store (`artifacts/workspace.db`, overridable via `MLTC_WORKSPACE_DB_PATH`) persisting workflows, filter presets, and run history.

## Context

Prototype repository created for the University of Southampton (HMAI) **Research Fellow in AI Engineering and Commercialisation** interview task.
