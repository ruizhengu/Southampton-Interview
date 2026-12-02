"""Unit tests for synthetic MLTC dataset ingestion, validation, and cohort summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mltc_risk.data import (
    DEFAULT_DATA_PATH,
    MLTC_COLUMNS,
    load_raw_dataset,
    prepare_cohort,
    summarize_cohort,
)


@pytest.fixture(scope="module")
def raw_and_labels() -> tuple[pd.DataFrame, dict[str, str]]:
    return load_raw_dataset(DEFAULT_DATA_PATH)


@pytest.fixture(scope="module")
def prepared_df(raw_and_labels: tuple[pd.DataFrame, dict[str, str]]) -> pd.DataFrame:
    raw_df, _ = raw_and_labels
    return prepare_cohort(raw_df)


def test_load_raw_dataset_shape_and_labels(
    raw_and_labels: tuple[pd.DataFrame, dict[str, str]],
) -> None:
    raw_df, labels = raw_and_labels
    assert raw_df.shape == (16_731, 13)
    assert raw_df["idauniq"].is_unique
    assert labels["dead"] == "whether alive or not"
    assert labels["survived"] == "responded to all 9 waves"


def test_prepare_cohort_preserves_other_education_and_vital_status(
    prepared_df: pd.DataFrame,
) -> None:
    # `.o:other` must be preserved as "Other", not silently coerced to NaN
    assert int((prepared_df["education_clean"] == "Other").sum()) == 1_246
    assert int(prepared_df["education_clean"].isna().sum()) == 305

    # `dead_bool` and `responded_all_waves` must remain distinct
    assert int(prepared_df["dead_bool"].sum()) == 654
    assert int(prepared_df["responded_all_waves"].sum()) == 3_146
    assert not (prepared_df["dead_bool"] & prepared_df["responded_all_waves"]).any()


def test_prepare_cohort_wave2_and_mltc_derivations(prepared_df: pd.DataFrame) -> None:
    assert int(prepared_df["has_wave2_mltc"].sum()) == 9_170
    assert int(prepared_df["is_complete_case"].sum()) == 9_156

    # Non-Wave-2 rows must have missing n_mltc and mltc_group
    excluded = prepared_df[~prepared_df["has_wave2_mltc"]]
    assert excluded["n_mltc"].isna().all()
    assert excluded["mltc_group"].isna().all()

    # Wave-2 rows must have valid integer counts 0..4 and grouped categories 0..3+
    wave2 = prepared_df[prepared_df["has_wave2_mltc"]]
    assert wave2["n_mltc"].notna().all()
    assert set(wave2["n_mltc"].unique()) == {0, 1, 2, 3, 4}
    assert set(wave2["mltc_group"].unique()) == {"0", "1", "2", "3+"}
    assert int((wave2["mltc_group"] == "3+").sum()) == 177


def test_summarize_cohort_consistency(prepared_df: pd.DataFrame) -> None:
    summary = summarize_cohort(prepared_df)
    assert summary.n_total == 16_731
    assert summary.n_wave2_mltc == 9_170
    assert summary.n_excluded_no_wave2_mltc == 7_561
    assert summary.n_wave2_mltc + summary.n_excluded_no_wave2_mltc == summary.n_total
    assert summary.n_complete_case == 9_156
    assert summary.deaths_wave2 == 600
    assert summary.deaths_excluded == 54
    assert summary.mortality_rate_wave2_pct == pytest.approx(6.54, abs=0.01)
    assert sum(summary.mltc_count_distribution_wave2.values()) == summary.n_wave2_mltc
    assert set(summary.condition_prevalence_wave2_pct) == set(MLTC_COLUMNS)


def test_load_raw_dataset_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(tmp_path / "does_not_exist.dta")


def test_prepare_cohort_rejects_unknown_category(
    raw_and_labels: tuple[pd.DataFrame, dict[str, str]],
) -> None:
    raw_df, _ = raw_and_labels
    bad_df = raw_df.head(5).copy()
    bad_df["education_baseline"] = bad_df["education_baseline"].astype("object")
    bad_df.iloc[0, bad_df.columns.get_loc("education_baseline")] = "unexpected_code"

    with pytest.raises(ValueError, match="Unexpected values in 'education_baseline'"):
        prepare_cohort(bad_df)


def test_summarize_cohort_requires_prepared_dataframe(
    raw_and_labels: tuple[pd.DataFrame, dict[str, str]],
) -> None:
    raw_df, _ = raw_and_labels
    with pytest.raises(ValueError, match="prepare_cohort"):
        summarize_cohort(raw_df)


def test_prepare_cohort_rejects_missing_required_column(
    raw_and_labels: tuple[pd.DataFrame, dict[str, str]],
) -> None:
    raw_df, _ = raw_and_labels
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_cohort(raw_df.drop(columns=["dead"]))


def test_prepare_cohort_rejects_missing_dead_value(
    raw_and_labels: tuple[pd.DataFrame, dict[str, str]],
) -> None:
    raw_df, _ = raw_and_labels
    bad_df = raw_df.head(5).copy()
    bad_df["dead"] = bad_df["dead"].astype("object")
    bad_df.iloc[0, bad_df.columns.get_loc("dead")] = None

    with pytest.raises(ValueError, match="Column 'dead' contains unexpected missing values"):
        prepare_cohort(bad_df)


def test_prepare_and_summarize_empty_dataframe(
    raw_and_labels: tuple[pd.DataFrame, dict[str, str]],
) -> None:
    raw_df, _ = raw_and_labels
    empty_prepared = prepare_cohort(raw_df.iloc[0:0].copy())
    summary = summarize_cohort(empty_prepared)
    assert summary.n_total == 0
    assert summary.n_wave2_mltc == 0
    assert summary.mortality_rate_wave2_pct == 0.0
