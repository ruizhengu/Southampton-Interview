"""Compact Table 1 generation and aggregated cohort filtering helpers."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from mltc_risk.data import (
    EDUCATION_LABELS,
    MARITAL_STATUS_LABELS,
    MLTC_COLUMNS,
    MLTC_GROUP_ORDER,
    SEX_LABELS,
)

CONDITION_DISPLAY_NAMES: dict[str, str] = {
    "mltc_bp_baseline": "High blood pressure",
    "mltc_diab_baseline": "Diabetes",
    "mltc_cancer_baseline": "Cancer",
    "mltc_lungdisease_baseline": "Lung disease",
}

_VALID_SEX = frozenset(SEX_LABELS.values())
_VALID_EDUCATION = frozenset(EDUCATION_LABELS.values())
_VALID_MARITAL = frozenset(MARITAL_STATUS_LABELS.values())
_VALID_MLTC_GROUPS = frozenset(MLTC_GROUP_ORDER)

_REQUIRED_PREPARED_COLS: tuple[str, ...] = (
    "age_baseline",
    "sex_clean",
    "education_clean",
    "marital_status_clean",
    "medication_baseline",
    "dead_bool",
    "responded_all_waves",
    "has_wave2_mltc",
    "is_complete_case",
    "n_mltc",
    "mltc_group",
    *MLTC_COLUMNS,
)


def _ensure_prepared(df: pd.DataFrame) -> None:
    """Ensure the DataFrame contains the columns added by `prepare_cohort()`."""
    missing = [col for col in _REQUIRED_PREPARED_COLS if col not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame must be prepared via `prepare_cohort()` first; missing columns: {missing}"
        )


def _validate_subset(values: list[str] | None, allowed: frozenset[str], field_name: str) -> None:
    if values is None:
        return
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown values for '{field_name}': {unknown}. Allowed: {sorted(allowed)}"
        )


class CohortFilter(BaseModel):
    """Validated filter specification for aggregated cohort exploration."""

    wave2_only: bool = True
    sex: list[str] | None = None
    education: list[str] | None = None
    marital_status: list[str] | None = None
    mltc_groups: list[str] | None = None
    age_min: float | None = Field(default=None, ge=0.0, le=120.0)
    age_max: float | None = Field(default=None, ge=0.0, le=120.0)

    @model_validator(mode="after")
    def _check_ranges_and_categories(self) -> CohortFilter:
        if self.age_min is not None and self.age_max is not None and self.age_min > self.age_max:
            raise ValueError(
                f"age_min ({self.age_min}) must be less than or equal to age_max ({self.age_max})."
            )
        _validate_subset(self.sex, _VALID_SEX, "sex")
        _validate_subset(self.education, _VALID_EDUCATION, "education")
        _validate_subset(self.marital_status, _VALID_MARITAL, "marital_status")
        _validate_subset(self.mltc_groups, _VALID_MLTC_GROUPS, "mltc_groups")
        return self


class FilteredCohortStats(BaseModel):
    """Aggregated-only summary for a filtered slice of the cohort (no row-level records)."""

    n_matched: int
    age_mean: float | None
    age_sd: float | None
    deaths: int
    mortality_rate_pct: float | None
    responded_all_waves_pct: float | None
    sex_counts: dict[str, int]
    mltc_group_counts: dict[str, int]
    condition_prevalence_pct: dict[str, float]


def _fmt_count_pct(count: int, total: int) -> str:
    if total == 0:
        return "0 (0.0%)"
    return f"{count:,} ({(count / total) * 100:.1f}%)"


def _mean_sd(series: pd.Series) -> tuple[float | None, float | None]:
    valid = series.dropna()
    if valid.empty:
        return None, None
    mean = float(valid.mean())
    sd = 0.0 if len(valid) == 1 else float(valid.std(ddof=1))
    return mean, sd


def _fmt_mean_sd(series: pd.Series) -> str:
    mean, sd = _mean_sd(series)
    if mean is None or sd is None:
        return "—"
    return f"{mean:.1f} ({sd:.1f})"


def _fmt_median_iqr(series: pd.Series) -> str:
    valid = series.dropna()
    if valid.empty:
        return "—"
    q25, q50, q75 = valid.quantile([0.25, 0.50, 0.75])
    return f"{float(q50):.1f} [{float(q25):.1f}–{float(q75):.1f}]"


def build_table1(df: pd.DataFrame) -> pd.DataFrame:
    """Build a compact cohort summary table (Table 1) including missingness.

    Compares three nested populations:
    - Full Cohort: all records in the dataset
    - Wave-2 MLTC Cohort: records with non-missing baseline MLTC flags
    - Complete-Case Cohort: Wave-2 MLTC records with complete sociodemographic covariates
    """
    _ensure_prepared(df)

    cohorts: list[tuple[str, pd.DataFrame]] = [
        ("Full Cohort", df),
        ("Wave-2 MLTC Cohort", df[df["has_wave2_mltc"]]),
        ("Complete-Case Cohort", df[df["is_complete_case"]]),
    ]

    rows: list[dict[str, str]] = []

    def add_row(section: str, characteristic: str, fn: Callable[[pd.DataFrame], str]) -> None:
        row: dict[str, str] = {"Section": section, "Characteristic": characteristic}
        for label, sub in cohorts:
            row[label] = fn(sub)
        rows.append(row)

    # 1. Sample size
    add_row("Cohort size", "Participants, n", lambda s: f"{len(s):,}")

    # 2. Age
    add_row(
        "Sociodemographics", "Age (years), mean (SD)", lambda s: _fmt_mean_sd(s["age_baseline"])
    )
    add_row(
        "Sociodemographics",
        "Age (years), median [IQR]",
        lambda s: _fmt_median_iqr(s["age_baseline"]),
    )
    add_row(
        "Sociodemographics",
        "Age missing, n (%)",
        lambda s: _fmt_count_pct(int(s["age_baseline"].isna().sum()), len(s)),
    )

    # 3. Sex
    for sex_label in ("Woman", "Man"):
        add_row(
            "Sociodemographics",
            f"Sex: {sex_label}, n (%)",
            lambda s, val=sex_label: _fmt_count_pct(int((s["sex_clean"] == val).sum()), len(s)),
        )

    # 4. Education (preserving `.o:other` as "Other")
    for edu_label in EDUCATION_LABELS.values():
        display = "Other (.o:other)" if edu_label == "Other" else edu_label
        add_row(
            "Sociodemographics",
            f"Education: {display}, n (%)",
            lambda s, val=edu_label: _fmt_count_pct(
                int((s["education_clean"] == val).sum()), len(s)
            ),
        )
    add_row(
        "Sociodemographics",
        "Education missing, n (%)",
        lambda s: _fmt_count_pct(int(s["education_clean"].isna().sum()), len(s)),
    )

    # 5. Marital status (compact: Married/Partnered, Widowed, Divorced/Separated, Never married)
    marital_groups: list[tuple[str, tuple[str, ...]]] = [
        ("Married / partnered", ("Married", "Married (spouse absent)", "Partnered")),
        ("Widowed", ("Widowed",)),
        ("Divorced / separated", ("Divorced", "Separated")),
        ("Never married", ("Never married",)),
    ]
    for group_label, members in marital_groups:
        add_row(
            "Sociodemographics",
            f"Marital status: {group_label}, n (%)",
            lambda s, vals=members: _fmt_count_pct(
                int(s["marital_status_clean"].isin(vals).sum()), len(s)
            ),
        )
    add_row(
        "Sociodemographics",
        "Marital status missing, n (%)",
        lambda s: _fmt_count_pct(int(s["marital_status_clean"].isna().sum()), len(s)),
    )

    # 6. Four long-term conditions
    for col in MLTC_COLUMNS:
        display_name = CONDITION_DISPLAY_NAMES[col]
        add_row(
            "Long-term conditions",
            f"{display_name} (yes), n (%)",
            lambda s, c=col: _fmt_count_pct(int((s[c].astype("string") == "yes").sum()), len(s)),
        )
    add_row(
        "Long-term conditions",
        "Any baseline MLTC missing, n (%)",
        lambda s: _fmt_count_pct(int((~s["has_wave2_mltc"]).sum()), len(s)),
    )

    # 7. MLTC count groups
    for grp in MLTC_GROUP_ORDER:
        add_row(
            "MLTC count",
            f"{grp} condition(s), n (%)",
            lambda s, g=grp: _fmt_count_pct(int((s["mltc_group"] == g).sum()), len(s)),
        )

    # 8. Medication (unlabelled in .dta; reported for transparency)
    add_row(
        "Medication",
        "Medication count (0–4), median [IQR]",
        lambda s: _fmt_median_iqr(s["medication_baseline"]),
    )
    add_row(
        "Medication",
        "Medication missing, n (%)",
        lambda s: _fmt_count_pct(int(s["medication_baseline"].isna().sum()), len(s)),
    )

    # 9. Survival & follow-up (explicitly distinguishing `dead` vs `survived`)
    add_row(
        "Survival & follow-up",
        "Recorded death (`dead` = yes), n (%)",
        lambda s: _fmt_count_pct(int(s["dead_bool"].sum()), len(s)),
    )
    add_row(
        "Survival & follow-up",
        "Responded to all 9 waves (`survived` = yes), n (%)",
        lambda s: _fmt_count_pct(int(s["responded_all_waves"].sum()), len(s)),
    )

    return pd.DataFrame(rows)


def filter_cohort(df: pd.DataFrame, cohort_filter: CohortFilter) -> pd.DataFrame:
    """Return a filtered copy of the prepared cohort DataFrame matching `cohort_filter`."""
    _ensure_prepared(df)

    mask = pd.Series(True, index=df.index)
    if cohort_filter.wave2_only:
        mask &= df["has_wave2_mltc"]
    if cohort_filter.sex is not None:
        mask &= df["sex_clean"].isin(cohort_filter.sex)
    if cohort_filter.education is not None:
        mask &= df["education_clean"].isin(cohort_filter.education)
    if cohort_filter.marital_status is not None:
        mask &= df["marital_status_clean"].isin(cohort_filter.marital_status)
    if cohort_filter.mltc_groups is not None:
        mask &= df["mltc_group"].isin(cohort_filter.mltc_groups)
    if cohort_filter.age_min is not None:
        mask &= df["age_baseline"] >= cohort_filter.age_min
    if cohort_filter.age_max is not None:
        mask &= df["age_baseline"] <= cohort_filter.age_max

    return df.loc[mask].copy()


def summarize_filtered_cohort(
    df: pd.DataFrame,
    cohort_filter: CohortFilter | None = None,
) -> FilteredCohortStats:
    """Filter the prepared cohort and return aggregated-only statistics (never row-level data)."""
    active_filter = cohort_filter or CohortFilter()
    sub = filter_cohort(df, active_filter)
    n_matched = len(sub)

    if n_matched == 0:
        return FilteredCohortStats(
            n_matched=0,
            age_mean=None,
            age_sd=None,
            deaths=0,
            mortality_rate_pct=None,
            responded_all_waves_pct=None,
            sex_counts={label: 0 for label in SEX_LABELS.values()},
            mltc_group_counts={grp: 0 for grp in MLTC_GROUP_ORDER},
            condition_prevalence_pct={name: 0.0 for name in CONDITION_DISPLAY_NAMES.values()},
        )

    raw_mean, raw_sd = _mean_sd(sub["age_baseline"])
    age_mean = round(raw_mean, 2) if raw_mean is not None else None
    age_sd = round(raw_sd, 2) if raw_sd is not None else None

    deaths = int(sub["dead_bool"].sum())
    mortality_rate_pct = round((deaths / n_matched) * 100, 2)
    responded_pct = round(float(sub["responded_all_waves"].mean() * 100), 2)

    sex_counts = {label: int((sub["sex_clean"] == label).sum()) for label in SEX_LABELS.values()}
    mltc_group_counts = {grp: int((sub["mltc_group"] == grp).sum()) for grp in MLTC_GROUP_ORDER}
    condition_prevalence_pct: dict[str, float] = {}
    for col in MLTC_COLUMNS:
        observed = int(sub[col].notna().sum())
        yes_count = int((sub[col].astype("string") == "yes").sum())
        condition_prevalence_pct[CONDITION_DISPLAY_NAMES[col]] = (
            round((yes_count / observed) * 100, 2) if observed else 0.0
        )

    return FilteredCohortStats(
        n_matched=n_matched,
        age_mean=age_mean,
        age_sd=age_sd,
        deaths=deaths,
        mortality_rate_pct=mortality_rate_pct,
        responded_all_waves_pct=responded_pct,
        sex_counts=sex_counts,
        mltc_group_counts=mltc_group_counts,
        condition_prevalence_pct=condition_prevalence_pct,
    )
