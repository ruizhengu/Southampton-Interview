"""Unit tests for Table 1 generation and aggregated cohort filtering."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from mltc_risk.cohort import (
    CONDITION_DISPLAY_NAMES,
    CohortFilter,
    build_table1,
    filter_cohort,
    summarize_filtered_cohort,
)
from mltc_risk.data import DEFAULT_DATA_PATH, load_raw_dataset, prepare_cohort


@pytest.fixture(scope="module")
def prepared_df() -> pd.DataFrame:
    raw_df, _ = load_raw_dataset(DEFAULT_DATA_PATH)
    return prepare_cohort(raw_df)


def test_build_table1_structure_and_key_counts(prepared_df: pd.DataFrame) -> None:
    table1 = build_table1(prepared_df)

    assert list(table1.columns) == [
        "Section",
        "Characteristic",
        "Full Cohort",
        "Wave-2 MLTC Cohort",
        "Complete-Case Cohort",
    ]

    by_char = table1.set_index("Characteristic")
    assert by_char.loc["Participants, n", "Full Cohort"] == "16,731"
    assert by_char.loc["Participants, n", "Wave-2 MLTC Cohort"] == "9,170"
    assert by_char.loc["Participants, n", "Complete-Case Cohort"] == "9,156"

    # Preserves `.o:other` explicitly and separates `dead` vs `survived`
    assert by_char.loc["Education: Other (.o:other), n (%)", "Wave-2 MLTC Cohort"] == "784 (8.5%)"
    assert by_char.loc["Recorded death (`dead` = yes), n (%)", "Wave-2 MLTC Cohort"] == "600 (6.5%)"
    assert (
        by_char.loc["Responded to all 9 waves (`survived` = yes), n (%)", "Wave-2 MLTC Cohort"]
        == "3,146 (34.3%)"
    )
    assert by_char.loc["Any baseline MLTC missing, n (%)", "Full Cohort"] == "7,561 (45.2%)"
    assert by_char.loc["Any baseline MLTC missing, n (%)", "Wave-2 MLTC Cohort"] == "0 (0.0%)"


def test_build_table1_rejects_unprepared_dataframe() -> None:
    raw_df, _ = load_raw_dataset(DEFAULT_DATA_PATH)
    with pytest.raises(ValueError, match="prepare_cohort"):
        build_table1(raw_df)


def test_build_table1_handles_empty_dataframe(prepared_df: pd.DataFrame) -> None:
    empty_table = build_table1(prepared_df.iloc[0:0].copy()).set_index("Characteristic")
    assert empty_table.loc["Participants, n", "Full Cohort"] == "0"
    assert empty_table.loc["Age (years), mean (SD)", "Full Cohort"] == "—"
    assert empty_table.loc["Recorded death (`dead` = yes), n (%)", "Full Cohort"] == "0 (0.0%)"


def test_filter_cohort_and_summarize_default_wave2(prepared_df: pd.DataFrame) -> None:
    stats = summarize_filtered_cohort(prepared_df)
    assert stats.n_matched == 9_170
    assert stats.deaths == 600
    assert stats.mortality_rate_pct == pytest.approx(6.54, abs=0.01)
    assert sum(stats.sex_counts.values()) == 9_170
    assert sum(stats.mltc_group_counts.values()) == 9_170
    assert set(stats.condition_prevalence_pct) == set(CONDITION_DISPLAY_NAMES.values())


def test_filter_cohort_multi_criteria(prepared_df: pd.DataFrame) -> None:
    flt = CohortFilter(
        wave2_only=True,
        sex=["Woman"],
        age_min=70,
        age_max=80,
        mltc_groups=["2", "3+"],
    )
    filtered = filter_cohort(prepared_df, flt)
    assert len(filtered) > 0
    assert (filtered["sex_clean"] == "Woman").all()
    assert filtered["age_baseline"].between(70, 80).all()
    assert filtered["mltc_group"].isin(["2", "3+"]).all()

    stats = summarize_filtered_cohort(prepared_df, flt)
    assert stats.n_matched == len(filtered)
    assert stats.sex_counts["Man"] == 0
    assert stats.sex_counts["Woman"] == len(filtered)
    assert stats.mltc_group_counts["0"] == 0
    assert stats.mltc_group_counts["1"] == 0


def test_summarize_filtered_cohort_empty_slice(prepared_df: pd.DataFrame) -> None:
    # Dataset baseline age is 50..90, so age 100..110 yields an empty slice
    flt = CohortFilter(age_min=100, age_max=110)
    stats = summarize_filtered_cohort(prepared_df, flt)
    assert stats.n_matched == 0
    assert stats.age_mean is None
    assert stats.age_sd is None
    assert stats.deaths == 0
    assert stats.mortality_rate_pct is None


def test_summarize_filtered_cohort_handles_all_missing_wave2_rows(
    prepared_df: pd.DataFrame,
) -> None:
    non_wave2 = prepared_df[~prepared_df["has_wave2_mltc"]].head(50)
    stats = summarize_filtered_cohort(non_wave2, CohortFilter(wave2_only=False))
    assert stats.n_matched == 50
    assert stats.age_mean is None
    assert stats.age_sd is None
    assert all(val == 0.0 for val in stats.condition_prevalence_pct.values())


def test_summarize_filtered_cohort_wave2_false_uses_observed_denominator(
    prepared_df: pd.DataFrame,
) -> None:
    full_stats = summarize_filtered_cohort(prepared_df, CohortFilter(wave2_only=False))
    wave2_stats = summarize_filtered_cohort(prepared_df, CohortFilter(wave2_only=True))
    assert full_stats.n_matched == 16_731
    # Missing condition flags must not dilute prevalence among observed participants
    assert full_stats.condition_prevalence_pct == wave2_stats.condition_prevalence_pct


def test_cohort_filter_validation_errors() -> None:
    with pytest.raises(ValidationError, match="age_min"):
        CohortFilter(age_min=80, age_max=60)

    with pytest.raises(ValidationError, match="Unknown values for 'sex'"):
        CohortFilter(sex=["Unknown"])

    with pytest.raises(ValidationError, match="Unknown values for 'mltc_groups'"):
        CohortFilter(mltc_groups=["5+"])
