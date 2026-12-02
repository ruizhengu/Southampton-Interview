"""Logistic regression modelling, packaged risk prediction, and MLTC co-occurrence clusters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score
from statsmodels.discrete.discrete_model import BinaryResultsWrapper

from mltc_risk.data import MLTC_COLUMNS

DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "analysis_results.json"

SexOption = Literal["Woman", "Man"]
EducationOption = Literal[
    "Less than upper secondary",
    "Upper secondary / vocational",
    "Tertiary",
    "Other",
]
MaritalStatusOption = Literal[
    "Married",
    "Widowed",
    "Divorced",
    "Never married",
    "Partnered",
    "Separated",
]

UNADJUSTED_CAT_FORMULA = "dead_int ~ C(mltc_group_str, Treatment(reference='0'))"
ADJUSTED_CAT_FORMULA = (
    "dead_int ~ C(mltc_group_str, Treatment(reference='0'))"
    " + age_baseline"
    " + C(sex_clean, Treatment(reference='Woman'))"
    " + C(education_clean, Treatment(reference='Upper secondary / vocational'))"
    " + C(marital_status_clean, Treatment(reference='Married'))"
)
UNADJUSTED_LIN_FORMULA = "dead_int ~ n_mltc_int"
ADJUSTED_LIN_FORMULA = (
    "dead_int ~ n_mltc_int"
    " + age_baseline"
    " + C(sex_clean, Treatment(reference='Woman'))"
    " + C(education_clean, Treatment(reference='Upper secondary / vocational'))"
    " + C(marital_status_clean, Treatment(reference='Married'))"
)

_TERM_LABELS: dict[str, str] = {
    "C(mltc_group_str, Treatment(reference='0'))[T.1]": "1 condition (vs 0)",
    "C(mltc_group_str, Treatment(reference='0'))[T.2]": "2 conditions (vs 0)",
    "C(mltc_group_str, Treatment(reference='0'))[T.3+]": "3+ conditions (vs 0)",
    "n_mltc_int": "Per +1 condition (linear trend)",
    "age_baseline": "Age (+1 year)",
    "C(sex_clean, Treatment(reference='Woman'))[T.Man]": "Sex: Man (vs Woman)",
    "C(education_clean, Treatment(reference='Upper secondary / vocational'))[T.Less than upper secondary]": (  # noqa: E501
        "Education: Less than upper secondary (vs Upper secondary)"
    ),
    "C(education_clean, Treatment(reference='Upper secondary / vocational'))[T.Tertiary]": (
        "Education: Tertiary (vs Upper secondary)"
    ),
    "C(education_clean, Treatment(reference='Upper secondary / vocational'))[T.Other]": (
        "Education: Other / .o:other (vs Upper secondary)"
    ),
    "C(marital_status_clean, Treatment(reference='Married'))[T.Widowed]": (
        "Marital status: Widowed (vs Married)"
    ),
    "C(marital_status_clean, Treatment(reference='Married'))[T.Divorced]": (
        "Marital status: Divorced (vs Married)"
    ),
    "C(marital_status_clean, Treatment(reference='Married'))[T.Never married]": (
        "Marital status: Never married (vs Married)"
    ),
    "C(marital_status_clean, Treatment(reference='Married'))[T.Partnered]": (
        "Marital status: Partnered (vs Married)"
    ),
    "C(marital_status_clean, Treatment(reference='Married'))[T.Separated]": (
        "Marital status: Separated (vs Married)"
    ),
}


class OddsRatioEstimate(BaseModel):
    """Single exponentiated logistic regression coefficient with 95% confidence interval."""

    term: str
    label: str
    odds_ratio: float
    ci_low: float
    ci_high: float
    p_value: float


class ModelFitSummary(BaseModel):
    """Summary of a fitted logistic regression model."""

    name: str
    n_obs: int
    n_events: int
    roc_auc: float
    converged: bool
    estimates: list[OddsRatioEstimate]


class ClusterProfile(BaseModel):
    """Summary of one interpretable co-occurring MLTC group (among adults with >=2 conditions)."""

    cluster_name: str
    definition: str
    n: int
    pct_of_multimorbid: float
    mean_age: float
    deaths: int
    mortality_rate_pct: float
    top_patterns: list[str]


class PatientProfile(BaseModel):
    """Validated synthetic patient profile for packaged adjusted risk prediction."""

    label: str = "Custom Synthetic Profile"
    age: float = Field(ge=50.0, le=90.0, description="Baseline age in years (cohort range: 50–90).")
    sex: SexOption
    education: EducationOption
    marital_status: MaritalStatusOption
    high_blood_pressure: bool = False
    diabetes: bool = False
    cancer: bool = False
    lung_disease: bool = False

    @property
    def n_conditions(self) -> int:
        return (
            int(self.high_blood_pressure)
            + int(self.diabetes)
            + int(self.cancer)
            + int(self.lung_disease)
        )

    @property
    def mltc_group(self) -> str:
        return "3+" if self.n_conditions >= 3 else str(self.n_conditions)


class RiskPrediction(BaseModel):
    """Predicted mortality probability and comparison vs an identical 0-condition peer."""

    profile: PatientProfile
    n_conditions: int
    mltc_group: str
    predicted_probability: float
    ci_low: float
    ci_high: float
    baseline_zero_condition_probability: float
    absolute_risk_difference_pct: float
    adjusted_odds_ratio_vs_zero: float


class AnalysisArtifact(BaseModel):
    """JSON-serializable analysis output shared by slides, Streamlit UI, and LLM grounding."""

    unadjusted_categorical: ModelFitSummary
    adjusted_categorical: ModelFitSummary
    unadjusted_linear: ModelFitSummary
    adjusted_linear: ModelFitSummary
    clusters: list[ClusterProfile]
    synthetic_examples: list[RiskPrediction]
    plain_english_summary: str
    methodology_notes: dict[str, str]


@dataclass
class FittedModelBundle:
    """In-memory bundle holding the fitted adjusted model alongside the serialized artifact."""

    adjusted_categorical_result: BinaryResultsWrapper
    artifact: AnalysisArtifact


DEFAULT_SYNTHETIC_EXAMPLES: tuple[PatientProfile, PatientProfile] = (
    PatientProfile(
        label="Example A — Lower-burden baseline (0 conditions)",
        age=70.0,
        sex="Woman",
        education="Upper secondary / vocational",
        marital_status="Married",
        high_blood_pressure=False,
        diabetes=False,
        cancer=False,
        lung_disease=False,
    ),
    PatientProfile(
        label="Example B — High-burden multimorbidity (3 conditions)",
        age=70.0,
        sex="Woman",
        education="Upper secondary / vocational",
        marital_status="Married",
        high_blood_pressure=True,
        diabetes=True,
        cancer=False,
        lung_disease=True,
    ),
)


def _prepare_complete_case(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "is_complete_case",
        "dead_bool",
        "n_mltc",
        "mltc_group",
        "age_baseline",
        "sex_clean",
        "education_clean",
        "marital_status_clean",
    }
    if not required.issubset(df.columns):
        raise ValueError("DataFrame must be prepared via `prepare_cohort()` before model fitting.")

    cc = df[df["is_complete_case"]].copy()
    if cc.empty:
        raise ValueError("Complete-case cohort is empty; cannot fit logistic regression models.")

    cc["dead_int"] = cc["dead_bool"].astype(int)
    cc["n_mltc_int"] = cc["n_mltc"].astype(int)
    cc["mltc_group_str"] = cc["mltc_group"].astype(str)
    return cc


def _extract_model_summary(
    name: str,
    result: BinaryResultsWrapper,
    cc: pd.DataFrame,
) -> ModelFitSummary:
    conf_int = result.conf_int()
    estimates: list[OddsRatioEstimate] = []
    for term in result.params.index:
        if term == "Intercept":
            continue
        estimates.append(
            OddsRatioEstimate(
                term=term,
                label=_TERM_LABELS.get(term, term),
                odds_ratio=round(float(np.exp(result.params[term])), 3),
                ci_low=round(float(np.exp(conf_int.loc[term, 0])), 3),
                ci_high=round(float(np.exp(conf_int.loc[term, 1])), 3),
                p_value=round(float(result.pvalues[term]), 4),
            )
        )

    preds = result.predict(cc)
    auc = round(float(roc_auc_score(cc["dead_int"], preds)), 3)

    return ModelFitSummary(
        name=name,
        n_obs=int(result.nobs),
        n_events=int(cc["dead_int"].sum()),
        roc_auc=auc,
        converged=bool(result.mle_retvals.get("converged", False)),
        estimates=estimates,
    )


def summarize_mltc_clusters(df: pd.DataFrame) -> list[ClusterProfile]:
    """Group adults with >=2 conditions into three mutually exclusive, interpretable profiles.

    Clustering rule (applied to the Wave-2 multimorbid subgroup, n_mltc >= 2):
    1. Complex / Oncology Multimorbidity: >=3 conditions, or any 2-condition pair with cancer.
    2. Cardiorespiratory: 2 conditions consisting of high blood pressure + lung disease.
    3. Cardiometabolic: 2 conditions involving diabetes (BP + diabetes, or diabetes + lung).
    """
    required = {"has_wave2_mltc", "n_mltc", "age_baseline", "dead_bool", *MLTC_COLUMNS}
    if not required.issubset(df.columns):
        raise ValueError("DataFrame must be prepared via `prepare_cohort()` before clustering.")

    mm = df[df["has_wave2_mltc"] & (df["n_mltc"] >= 2)].copy()
    if mm.empty:
        return []

    bp = mm["mltc_bp_baseline"].astype("string") == "yes"
    diab = mm["mltc_diab_baseline"].astype("string") == "yes"
    cancer = mm["mltc_cancer_baseline"].astype("string") == "yes"
    lung = mm["mltc_lungdisease_baseline"].astype("string") == "yes"

    short_names = {
        "mltc_bp_baseline": "BP",
        "mltc_diab_baseline": "Diabetes",
        "mltc_cancer_baseline": "Cancer",
        "mltc_lungdisease_baseline": "Lung",
    }
    mm["pattern"] = mm[list(MLTC_COLUMNS)].apply(
        lambda row: " + ".join(short_names[col] for col in MLTC_COLUMNS if str(row[col]) == "yes"),
        axis=1,
    )

    cluster_defs: list[tuple[str, str, pd.Series]] = [
        (
            "Cardiorespiratory",
            "High blood pressure + lung disease (2 conditions)",
            (mm["n_mltc"] == 2) & bp & lung,
        ),
        (
            "Cardiometabolic",
            "Diabetes with high blood pressure or lung disease (2 conditions)",
            (mm["n_mltc"] == 2) & diab & ~cancer,
        ),
        (
            "Complex / Oncology Multimorbidity",
            "3+ co-occurring conditions, or any cancer-involved multimorbidity",
            (mm["n_mltc"] >= 3) | cancer,
        ),
    ]

    total_mm = len(mm)
    profiles: list[ClusterProfile] = []
    for name, definition, mask in cluster_defs:
        sub = mm[mask]
        n = len(sub)
        if n == 0:
            continue
        deaths = int(sub["dead_bool"].sum())
        top_patterns = [
            f"{pat} (n={cnt})" for pat, cnt in sub["pattern"].value_counts().head(3).items()
        ]
        profiles.append(
            ClusterProfile(
                cluster_name=name,
                definition=definition,
                n=n,
                pct_of_multimorbid=round((n / total_mm) * 100, 1),
                mean_age=round(float(sub["age_baseline"].mean()), 1),
                deaths=deaths,
                mortality_rate_pct=round((deaths / n) * 100, 2),
                top_patterns=top_patterns,
            )
        )

    return profiles


def _profile_to_row(
    profile: PatientProfile, mltc_group_override: str | None = None
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "mltc_group_str": mltc_group_override or profile.mltc_group,
                "age_baseline": float(profile.age),
                "sex_clean": profile.sex,
                "education_clean": profile.education,
                "marital_status_clean": profile.marital_status,
            }
        ]
    )


def _predict_from_result(
    result: BinaryResultsWrapper,
    profile: PatientProfile,
) -> RiskPrediction:
    row = _profile_to_row(profile)
    pred_frame = result.get_prediction(row).summary_frame(alpha=0.05)

    prob = float(pred_frame["predicted"].iloc[0])
    ci_low = float(pred_frame["ci_lower"].iloc[0])
    ci_high = float(pred_frame["ci_upper"].iloc[0])

    zero_row = _profile_to_row(profile, mltc_group_override="0")
    zero_prob = float(result.predict(zero_row).iloc[0])

    if profile.mltc_group == "0":
        adj_or = 1.0
    else:
        term = f"C(mltc_group_str, Treatment(reference='0'))[T.{profile.mltc_group}]"
        adj_or = float(np.exp(result.params[term]))

    return RiskPrediction(
        profile=profile,
        n_conditions=profile.n_conditions,
        mltc_group=profile.mltc_group,
        predicted_probability=round(prob, 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        baseline_zero_condition_probability=round(zero_prob, 4),
        absolute_risk_difference_pct=round((prob - zero_prob) * 100, 2),
        adjusted_odds_ratio_vs_zero=round(adj_or, 3),
    )


def predict_patient_risk(
    bundle: FittedModelBundle,
    profile: PatientProfile,
) -> RiskPrediction:
    """Predict adjusted mortality probability with 95% CI for a validated synthetic profile."""
    return _predict_from_result(bundle.adjusted_categorical_result, profile)


def fit_mltc_models(df: pd.DataFrame) -> FittedModelBundle:
    """Fit unadjusted and sociodemographic-adjusted logistic models plus MLTC clusters."""
    cc = _prepare_complete_case(df)

    res_unadj_cat = smf.logit(UNADJUSTED_CAT_FORMULA, data=cc).fit(disp=False)
    res_adj_cat = smf.logit(ADJUSTED_CAT_FORMULA, data=cc).fit(disp=False)
    res_unadj_lin = smf.logit(UNADJUSTED_LIN_FORMULA, data=cc).fit(disp=False)
    res_adj_lin = smf.logit(ADJUSTED_LIN_FORMULA, data=cc).fit(disp=False)

    unadj_cat_summary = _extract_model_summary("Unadjusted (Categorical MLTC)", res_unadj_cat, cc)
    adj_cat_summary = _extract_model_summary("Adjusted (Categorical MLTC)", res_adj_cat, cc)
    unadj_lin_summary = _extract_model_summary("Unadjusted (Per +1 Condition)", res_unadj_lin, cc)
    adj_lin_summary = _extract_model_summary("Adjusted (Per +1 Condition)", res_adj_lin, cc)

    clusters = summarize_mltc_clusters(df)

    unadj_per_cond = unadj_lin_summary.estimates[0]
    adj_per_cond = next(e for e in adj_lin_summary.estimates if e.term == "n_mltc_int")
    adj_3plus = next(e for e in adj_cat_summary.estimates if e.term.endswith("[T.3+]"))

    n_total = len(df)
    n_wave2 = int(df["has_wave2_mltc"].sum())
    n_excluded = n_total - n_wave2
    n_cc = len(cc)
    n_dropped_cc = n_wave2 - n_cc
    dropped_pct = (n_dropped_cc / n_wave2 * 100) if n_wave2 else 0.0
    n_multimorbid = sum(c.n for c in clusters)

    plain_english = (
        f"In the Wave-2 complete-case synthetic cohort (n = {adj_cat_summary.n_obs:,}; "
        f"{adj_cat_summary.n_events:,} recorded deaths), each additional long-term condition was "
        f"associated with {round((unadj_per_cond.odds_ratio - 1) * 100)}% higher unadjusted odds "
        f"of death (OR {unadj_per_cond.odds_ratio:.2f}, 95% CI "
        f"{unadj_per_cond.ci_low:.2f}–{unadj_per_cond.ci_high:.2f}), attenuating to "
        f"{round((adj_per_cond.odds_ratio - 1) * 100)}% higher odds after adjusting for age, sex, "
        f"education, and marital status (OR {adj_per_cond.odds_ratio:.2f}, 95% CI "
        f"{adj_per_cond.ci_low:.2f}–{adj_per_cond.ci_high:.2f}). Compared with adults with no "
        f"conditions, those with 3+ conditions had {adj_3plus.odds_ratio:.2f} times the adjusted "
        f"odds of recorded death (95% CI {adj_3plus.ci_low:.2f}–{adj_3plus.ci_high:.2f})."
    )

    methodology_notes = {
        "model_choice": (
            "Binary logistic regression was chosen over Cox survival modelling because `dead_date` "
            "is only populated for deaths with no baseline interview or censoring dates for "
            "survivors. MLTC count is modelled as 0, 1, 2, 3+ (collapsing the sparse 4-condition "
            "cell) alongside a linear per-condition trend."
        ),
        "missing_data": (
            f"{n_excluded:,} of {n_total:,} records lack Wave-2 baseline MLTC flags. Within "
            f"Wave-2 (n={n_wave2:,}), only {n_dropped_cc:,} records ({dropped_pct:.2f}%) lack "
            f"education or marital status, supporting complete-case analysis (n={n_cc:,}) while "
            "preserving Stata's `.o:other` education code as an explicit category."
        ),
        "clustering": (
            f"Among adults with >=2 conditions (n={n_multimorbid:,}), three mutually exclusive "
            "clinical profiles (Cardiorespiratory, Cardiometabolic, and Complex / Oncology "
            "Multimorbidity) capture 100% of multimorbid participants transparently."
        ),
    }

    synthetic_examples = [
        _predict_from_result(res_adj_cat, example) for example in DEFAULT_SYNTHETIC_EXAMPLES
    ]
    artifact = AnalysisArtifact(
        unadjusted_categorical=unadj_cat_summary,
        adjusted_categorical=adj_cat_summary,
        unadjusted_linear=unadj_lin_summary,
        adjusted_linear=adj_lin_summary,
        clusters=clusters,
        synthetic_examples=synthetic_examples,
        plain_english_summary=plain_english,
        methodology_notes=methodology_notes,
    )
    return FittedModelBundle(adjusted_categorical_result=res_adj_cat, artifact=artifact)


def export_analysis_artifact(
    bundle: FittedModelBundle,
    output_path: Path | str = DEFAULT_ARTIFACT_PATH,
) -> Path:
    """Write the JSON-serializable AnalysisArtifact to disk for slides, UI, and LLM grounding."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(bundle.artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return target
