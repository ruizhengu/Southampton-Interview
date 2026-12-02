"""Data ingestion, validation, and cohort summary utilities for the synthetic MLTC dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "interview_dataset_sample.dta"

MLTC_COLUMNS: tuple[str, ...] = (
    "mltc_bp_baseline",
    "mltc_diab_baseline",
    "mltc_cancer_baseline",
    "mltc_lungdisease_baseline",
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "idauniq",
    "age_baseline",
    "sex",
    "education_baseline",
    "marital_status_baseline",
    "survived",
    "dead_date",
    "dead",
    *MLTC_COLUMNS,
    "medication_baseline",
)

SEX_LABELS: dict[str, str] = {
    "1.man": "Man",
    "2.woman": "Woman",
}

EDUCATION_LABELS: dict[str, str] = {
    "1.less than upper secondary": "Less than upper secondary",
    "2.upper secondary and vocational training": "Upper secondary / vocational",
    "3.tertiary": "Tertiary",
    ".o:other": "Other",
}

MARITAL_STATUS_LABELS: dict[str, str] = {
    "1.married": "Married",
    "2.Married, spouse absent": "Married (spouse absent)",
    "3.partnered": "Partnered",
    "4.separated": "Separated",
    "5.divorced": "Divorced",
    "7.widowed": "Widowed",
    "8.never married": "Never married",
}

MLTC_GROUP_ORDER: tuple[str, ...] = ("0", "1", "2", "3+")


class CohortSummary(BaseModel):
    """Deterministic summary of cohort size, missingness, and baseline distributions."""

    n_total: int
    n_wave2_mltc: int
    n_excluded_no_wave2_mltc: int
    n_complete_case: int
    deaths_total: int
    deaths_wave2: int
    deaths_excluded: int
    mortality_rate_wave2_pct: float
    mortality_rate_excluded_pct: float
    missing_counts_total: dict[str, int]
    missing_counts_wave2: dict[str, int]
    mltc_count_distribution_wave2: dict[str, int]
    condition_prevalence_wave2_pct: dict[str, float]


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...], context: str) -> None:
    """Raise ValueError if any expected columns are missing from df."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def load_raw_dataset(
    path: Path | str = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load the Stata `.dta` file and return the raw DataFrame alongside its variable labels."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    with pd.read_stata(data_path, iterator=True) as reader:
        variable_labels = dict(reader.variable_labels())
        df = reader.read(convert_categoricals=True)

    _require_columns(df, REQUIRED_COLUMNS, "Dataset")

    if df["idauniq"].duplicated().any():
        dup_count = int(df["idauniq"].duplicated().sum())
        raise ValueError(f"Expected unique 'idauniq' values, found {dup_count} duplicates.")

    return df, variable_labels


def _map_labelled_category(
    series: pd.Series,
    mapping: dict[str, str],
    column_name: str,
) -> pd.Series:
    """Map known Stata category strings to clean labels while failing loudly on unseen values."""
    as_str = series.astype("string")
    non_null_vals = set(as_str.dropna().unique())
    unknown = sorted(non_null_vals - set(mapping))
    if unknown:
        raise ValueError(f"Unexpected values in '{column_name}': {unknown}")
    return as_str.map(mapping)


def _parse_yes_no_required(series: pd.Series, column_name: str) -> pd.Series:
    """Convert a non-null 'yes'/'no' Stata column into a strict boolean Series."""
    if series.isna().any():
        raise ValueError(f"Column '{column_name}' contains unexpected missing values.")
    as_str = series.astype("string")
    unknown = sorted(set(as_str.unique()) - {"yes", "no"})
    if unknown:
        raise ValueError(f"Unexpected values in '{column_name}': {unknown}")
    return (as_str == "yes").astype(bool)


def prepare_cohort(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean categorical encodings and derive MLTC and analytic-cohort indicators.

    Important variable-label distinctions preserved here:
    - `dead` ("whether alive or not") is mapped to `dead_bool`.
    - `survived` ("responded to all 9 waves") is mapped to `responded_all_waves`,
      not vital status.
    - `.o:other` in `education_baseline` is preserved as `"Other"` rather than missing.
    """
    _require_columns(raw_df, REQUIRED_COLUMNS, "Input DataFrame")

    df = raw_df.copy()

    df["dead_bool"] = _parse_yes_no_required(df["dead"], "dead")
    df["responded_all_waves"] = _parse_yes_no_required(df["survived"], "survived")

    df["sex_clean"] = _map_labelled_category(df["sex"], SEX_LABELS, "sex")
    df["education_clean"] = _map_labelled_category(
        df["education_baseline"], EDUCATION_LABELS, "education_baseline"
    )
    df["marital_status_clean"] = _map_labelled_category(
        df["marital_status_baseline"], MARITAL_STATUS_LABELS, "marital_status_baseline"
    )

    mltc_str = df[list(MLTC_COLUMNS)].astype("string")
    for col in MLTC_COLUMNS:
        unknown = sorted(set(mltc_str[col].dropna().unique()) - {"yes", "no"})
        if unknown:
            raise ValueError(f"Unexpected values in '{col}': {unknown}")

    df["has_wave2_mltc"] = mltc_str.notna().all(axis=1)

    mltc_sum = (mltc_str == "yes").sum(axis=1)
    df["n_mltc"] = mltc_sum.where(df["has_wave2_mltc"], pd.NA).astype("Int64")

    group_labels = df["n_mltc"].clip(upper=3).astype("string").replace("3", "3+")
    df["mltc_group"] = pd.Categorical(group_labels, categories=list(MLTC_GROUP_ORDER), ordered=True)

    df["is_complete_case"] = (
        df["has_wave2_mltc"]
        & df["age_baseline"].notna()
        & df["sex_clean"].notna()
        & df["education_clean"].notna()
        & df["marital_status_clean"].notna()
    )

    return df


def summarize_cohort(df: pd.DataFrame) -> CohortSummary:
    """Compute a deterministic cohort and missingness summary from a prepared DataFrame."""
    required_derived = ("has_wave2_mltc", "is_complete_case", "dead_bool", "n_mltc")
    _require_columns(
        df,
        (*REQUIRED_COLUMNS, *required_derived),
        "Prepared DataFrame (call `prepare_cohort()` first)",
    )

    wave2 = df[df["has_wave2_mltc"]]
    excluded = df[~df["has_wave2_mltc"]]

    n_total = len(df)
    n_wave2 = len(wave2)
    n_excluded = len(excluded)

    deaths_total = int(df["dead_bool"].sum())
    deaths_wave2 = int(wave2["dead_bool"].sum())
    deaths_excluded = int(excluded["dead_bool"].sum())

    mort_wave2 = round((deaths_wave2 / n_wave2) * 100, 2) if n_wave2 else 0.0
    mort_excluded = round((deaths_excluded / n_excluded) * 100, 2) if n_excluded else 0.0

    missing_total = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    missing_wave2 = {col: int(wave2[col].isna().sum()) for col in REQUIRED_COLUMNS}

    count_dist = {str(k): int(v) for k, v in wave2["n_mltc"].value_counts().sort_index().items()}

    prevalence = {
        col: round(float((wave2[col].astype("string") == "yes").mean() * 100), 2)
        if n_wave2
        else 0.0
        for col in MLTC_COLUMNS
    }

    return CohortSummary(
        n_total=n_total,
        n_wave2_mltc=n_wave2,
        n_excluded_no_wave2_mltc=n_excluded,
        n_complete_case=int(df["is_complete_case"].sum()),
        deaths_total=deaths_total,
        deaths_wave2=deaths_wave2,
        deaths_excluded=deaths_excluded,
        mortality_rate_wave2_pct=mort_wave2,
        mortality_rate_excluded_pct=mort_excluded,
        missing_counts_total=missing_total,
        missing_counts_wave2=missing_wave2,
        mltc_count_distribution_wave2=count_dist,
        condition_prevalence_wave2_pct=prevalence,
    )
