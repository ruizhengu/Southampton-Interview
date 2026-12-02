# MLTC Risk & AI Engineering Prototype

> **Research Demonstration Only — Synthetic Data**  
> All analyses and prototypes in this repository use synthetic data (`data/interview_dataset_sample.dta`) and are not intended for clinical decision-making.

## Overview

Prototype repository for the University of Southampton (HMAI) Research Fellow in AI Engineering and Commercialisation interview task.

Currently implemented:
- Reproducible `uv`-managed Python package (`src/mltc_risk/`)
- Typed Stata dataset ingestion with explicit handling of Wave-2 block missingness, Stata extended codes (`.o:other`), and `dead` vs `survived` variable labels
- Compact Table 1 cohort & missingness summary + validated aggregated-only cohort filtering
- Interactive Streamlit app (`app.py`) ready for local execution or Streamlit Community Cloud deployment

## Quickstart

```bash
# Install dependencies (requires uv: https://docs.astral.sh/uv/)
uv sync

# Launch the Streamlit prototype locally
uv run streamlit run app.py

# Run tests and linter
uv run pytest -v
uv run ruff check .
```

## Configuration (Upcoming AI Module)

Copy `.env.example` to `.env` to configure any OpenAI-compatible provider (e.g., Z.AI, OpenAI, or local Ollama/vLLM). Never commit `.env`.
