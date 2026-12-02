---
name: validate
description: Run all repository validation gates (whitespace, ruff lint, ruff format, pytest, and secret hygiene) before committing or opening a PR. Use after any code change or when asked to validate, run checks, or run tests.
---

# Validate

Run every applicable gate from the repository root before committing. Never claim a gate passed unless you ran it on the current working tree; if a gate cannot run, report it explicitly as **not run** with the reason.

## Gates

### 1. Whitespace & Secret Hygiene
```bash
git diff --check
git status --short
```
Confirm `.env` and any API keys/credentials are not staged or tracked.

### 2. Lint & Formatting
```bash
uv run ruff check .
uv run ruff format --check .
```
If formatting fails, run `uv run ruff format .` and re-verify both checks.

### 3. Unit & Integration Tests
```bash
uv run pytest -v
```

### 4. Dependency Export (only if `pyproject.toml` or `uv.lock` changed)
```bash
uv export --no-hashes --no-dev --offline -o requirements.txt
```

## Output Summary
Report each gate with a one-line status (`PASS`, `FAIL`, or `NOT RUN — <reason>`) and the exact test count.
