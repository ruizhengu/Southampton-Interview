# Agent Engineering Guidelines

> **Synthetic Data Only:** This repository is a research demonstration using synthetic data (`data/interview_dataset_sample.dta`). Never present outputs as clinical advice or commit real patient data or API keys.

## Stack & Conventions
- **Python 3.11+** managed via `uv` (`pyproject.toml` + `uv.lock`, with `requirements.txt` kept in sync for `pip` users).
- **Package layout:** reusable logic in `src/mltc_risk/`, UI in `app.py` (Streamlit), tests in `tests/`.
- **LLM integration:** use the official `openai` SDK configured via `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` environment variables (never hardcode keys or lock to one vendor). Always provide an offline saved-output mode so reviewers need no API credentials.

## Data & Modelling Rules
- Read and respect Stata variable/value labels (`dead` = vital status; `survived` = 9-wave participation).
- Never silently coerce extended Stata codes (e.g., `.o:other` in `education_baseline`) to `NaN` or drop rows without explicit reporting.
- Fail loudly on missing required columns, duplicate IDs, or unseen category codes.

## Required Verification Before Every Commit
Run the `validate` skill (`.agents/skills/validate/SKILL.md`):
1. `git diff --check`
2. `uv run ruff check .`
3. `uv run ruff format --check .`
4. `uv run pytest -v`

Never claim a check passed without running it on the current diff.

## PR Workflow
- Keep PRs small and single-purpose.
- Use `.agents/skills/triage-pr-comments/SKILL.md` to triage CodeRabbit and human review comments with explicit `FIX`, `FOLLOW-UP`, or `REJECT` verdicts.
