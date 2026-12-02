"""Unit and verification tests for logistic regression models, predictor, and MLTC clusters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from pydantic import ValidationError

from mltc_risk.data import DEFAULT_DATA_PATH, load_raw_dataset, prepare_cohort
from mltc_risk.model import (
    ADJUSTED_CAT_FORMULA,
    DEFAULT_SYNTHETIC_EXAMPLES,
    AnalysisArtifact,
    FittedModelBundle,
    PatientProfile,
    export_analysis_artifact,
    fit_mltc_models,
    predict_patient_risk,
    summarize_mltc_clusters,
)


@pytest.fixture(scope="module")
def prepared_df() -> pd.DataFrame:
    raw_df, _ = load_raw_dataset(DEFAULT_DATA_PATH)
    return prepare_cohort(raw_df)


@pytest.fixture(scope="module")
def fitted_bundle(prepared_df: pd.DataFrame) -> FittedModelBundle:
    return fit_mltc_models(prepared_df)


def test_brief_check_1_packaged_predictor_agrees_with_original_model(
    prepared_df: pd.DataFrame,
    fitted_bundle: FittedModelBundle,
) -> None:
    """Brief Check #1: Packaged predictor reproduces independent statsmodels fit exactly."""
    cc = prepared_df[prepared_df["is_complete_case"]].copy()
    cc["dead_int"] = cc["dead_bool"].astype(int)
    cc["mltc_group_str"] = cc["mltc_group"].astype(str)
    reference_model = smf.logit(ADJUSTED_CAT_FORMULA, data=cc).fit(disp=False)

    for example in DEFAULT_SYNTHETIC_EXAMPLES:
        packaged_pred = predict_patient_risk(fitted_bundle, example)
        row = pd.DataFrame(
            [
                {
                    "mltc_group_str": example.mltc_group,
                    "age_baseline": float(example.age),
                    "sex_clean": example.sex,
                    "education_clean": example.education,
                    "marital_status_clean": example.marital_status,
                }
            ]
        )
        expected_prob = float(reference_model.predict(row).iloc[0])
        assert packaged_pred.predicted_probability == pytest.approx(expected_prob, abs=1e-4)

    ref_or_3plus = float(
        np.exp(reference_model.params["C(mltc_group_str, Treatment(reference='0'))[T.3+]"])
    )
    est_3plus = next(
        e
        for e in fitted_bundle.artifact.adjusted_categorical.estimates
        if e.term.endswith("[T.3+]")
    )
    assert est_3plus.odds_ratio == pytest.approx(ref_or_3plus, abs=1e-3)


def test_brief_check_2_missing_and_invalid_inputs_rejected() -> None:
    """Brief Check #2: Missing fields, out-of-range ages, and unseen categories fail cleanly."""
    with pytest.raises(ValidationError):
        PatientProfile(  # type: ignore[call-arg]
            sex="Woman",
            education="Tertiary",
            marital_status="Married",
        )

    with pytest.raises(ValidationError):
        PatientProfile(
            age=35.0,  # below cohort minimum (50)
            sex="Woman",
            education="Tertiary",
            marital_status="Married",
        )

    with pytest.raises(ValidationError):
        PatientProfile(
            age=105.0,  # above cohort maximum (90)
            sex="Man",
            education="Tertiary",
            marital_status="Married",
        )

    with pytest.raises(ValidationError):
        PatientProfile(
            age=70.0,
            sex="Woman",
            education="Tertiary",
            marital_status="Married (spouse absent)",  # type: ignore[arg-type]
        )


def test_model_convergence_and_monotonic_dose_response(fitted_bundle: FittedModelBundle) -> None:
    art = fitted_bundle.artifact
    for summary in (
        art.unadjusted_categorical,
        art.adjusted_categorical,
        art.unadjusted_linear,
        art.adjusted_linear,
    ):
        assert summary.converged is True
        assert summary.n_obs == 9_156
        assert summary.n_events == 599

    assert art.adjusted_categorical.roc_auc > art.unadjusted_categorical.roc_auc
    assert art.adjusted_categorical.roc_auc == pytest.approx(0.785, abs=0.005)

    # Synthetic Example B (3 conditions) must exceed Example A (0 conditions) at same demographics
    ex_a, ex_b = art.synthetic_examples
    assert ex_a.mltc_group == "0"
    assert ex_b.mltc_group == "3+"
    assert ex_b.predicted_probability > ex_a.predicted_probability
    assert ex_b.absolute_risk_difference_pct > 0
    assert ex_b.adjusted_odds_ratio_vs_zero == pytest.approx(3.11, abs=0.05)


def test_mltc_clusters_partition_multimorbid_cohort_completely(
    prepared_df: pd.DataFrame,
) -> None:
    clusters = summarize_mltc_clusters(prepared_df)
    assert len(clusters) == 3

    expected_multimorbid = int((prepared_df["has_wave2_mltc"] & (prepared_df["n_mltc"] >= 2)).sum())
    assert expected_multimorbid == 1_430
    assert sum(c.n for c in clusters) == expected_multimorbid
    assert sum(c.pct_of_multimorbid for c in clusters) == pytest.approx(100.0, abs=0.2)


def test_export_analysis_artifact_roundtrip(
    fitted_bundle: FittedModelBundle,
    tmp_path: Path,
) -> None:
    out_file = export_analysis_artifact(fitted_bundle, tmp_path / "analysis_results.json")
    assert out_file.exists()
    loaded = AnalysisArtifact.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert loaded.adjusted_categorical.n_obs == 9_156
    assert len(loaded.clusters) == 3
    assert len(loaded.synthetic_examples) == 2
