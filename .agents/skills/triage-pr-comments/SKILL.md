---
name: triage-pr-comments
description: Fetch, evaluate, and respond to GitHub PR review comments (including CodeRabbit and human reviewers) with evidence-backed FIX, FOLLOW-UP, or REJECT verdicts.
---

# Triage PR Review Comments

Evaluate every unresolved review comment against the actual code and tests — never blindly accept or dismiss bot suggestions.

## Steps

1. **Fetch comments and review threads:**
   ```bash
   gh pr view <pr-number> --json reviews,comments,title,headRefName
   gh api repos/{owner}/{repo}/pulls/<pr-number>/comments
   ```
2. **Verify each comment against the code:**
   - A comment warrants **FIX** if it identifies a real bug, data/statistical pitfall, missing validation, security/secret leak, or clear maintainability win within the PR's scope.
   - Mark **FOLLOW-UP** if it is valid but belongs in a later PR (e.g., modelling, UI, or deployment scope).
   - Mark **REJECT** if it is a false positive, contradicts the dataset schema/requirements, or adds unnecessary complexity.
3. **Present a concise triage table:**

   | # | File & Line | Reviewer | Summary | Verdict | Evidence / Action |
   |---|---|---|---|---|---|
   | 1 | `path:line` | coderabbitai | ... | `FIX` / `FOLLOW-UP` / `REJECT` | ... |

4. **Apply `FIX` items** in one clean commit, run the `validate` skill (`.agents/skills/validate/SKILL.md`), push, and reply concisely on each thread with the verdict and commit SHA (for fixes) or brief rationale (for follow-ups/rejections).
