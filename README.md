# MLTC Risk & AI Engineering Prototype

> **Research Demonstration Only — Synthetic Data**  
> All analyses and prototypes in this repository use synthetic data (`data/interview_dataset_sample.dta`) and are not intended for clinical decision-making.

## Overview

Prototype repository for the University of Southampton (HMAI) Research Fellow in AI Engineering and Commercialisation interview task.

Current PR (`feat/setup-and-data-loader`) establishes:
- Reproducible `uv`-managed Python project structure (`src/mltc_risk/`)
- Typed Stata dataset ingestion with explicit handling of Wave-2 block missingness, Stata extended codes (`.o:other`), and `dead` vs `survived` variable labels
- Deterministic cohort & missingness summary utilities and unit tests

## Quickstart

```bash
# Install dependencies (requires uv: https://docs.astral.sh/uv/)
uv sync

# Run unit tests
uv run pytest

# Run linter
uv run ruff check .
```

## Configuration (Upcoming AI Module)

Copy `.env.example` to `.env` to configure any OpenAI-compatible provider (e.g., Z.AI, OpenAI, or local Ollama/vLLM). Never commit `.env`.
