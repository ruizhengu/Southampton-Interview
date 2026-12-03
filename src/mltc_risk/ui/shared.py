"""Cached data/model loaders, workflow metadata, and shared workspace state helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

from mltc_risk import (
    DEFAULT_SYNTHETIC_EXAMPLES,
    AssistantResult,
    CohortSummary,
    FittedModelBundle,
    PatientProfile,
    build_table1,
    fit_mltc_models,
    load_raw_dataset,
    load_saved_examples,
    prepare_cohort,
    summarize_cohort,
)
from mltc_risk.workspace_db import DEFAULT_DATA_SOURCE_ID, WorkflowType

AGE_BOUNDS = (50, 90)
OBSERVED_MARITAL_OPTIONS: tuple[str, ...] = (
    "Married",
    "Widowed",
    "Divorced",
    "Never married",
    "Partnered",
    "Separated",
)

DATA_SOURCE_DISPLAY_NAME = "ELSA-MLTC Synthetic Cohort"
DATA_SOURCE_FILE_NAME = "interview_dataset_sample.dta"


@dataclass(frozen=True)
class WorkflowTypeMeta:
    """Display metadata for a workflow type."""

    key: WorkflowType
    label: str
    short_label: str
    icon: str
    badge_color: str
    summary: str


WORKFLOW_TYPE_META: dict[WorkflowType, WorkflowTypeMeta] = {
    "cohort_profiling": WorkflowTypeMeta(
        key="cohort_profiling",
        label="Cohort profiling",
        short_label="Cohort",
        icon=":material/filter_alt:",
        badge_color="blue",
        summary="Filter subgroups, inspect aggregated KPIs, and explore condition prevalence.",
    ),
    "risk_modeling": WorkflowTypeMeta(
        key="risk_modeling",
        label="Risk modeling & phenotyping",
        short_label="Modeling",
        icon=":material/analytics:",
        badge_color="violet",
        summary="Compare unadjusted vs. adjusted odds ratios and multimorbidity clusters.",
    ),
    "risk_simulation": WorkflowTypeMeta(
        key="risk_simulation",
        label="Risk simulation",
        short_label="Simulation",
        icon=":material/monitoring:",
        badge_color="green",
        summary="Benchmark counterfactual profiles and simulate individual mortality risk.",
    ),
    "ai_analyst": WorkflowTypeMeta(
        key="ai_analyst",
        label="AI analyst",
        short_label="AI analyst",
        icon=":material/smart_toy:",
        badge_color="orange",
        summary="Ask natural-language cohort and risk questions with verified tool traces.",
    ),
}


@dataclass(frozen=True)
class ConnectorPreview:
    """Read-only enterprise connector preview card metadata."""

    name: str
    category: str
    icon: str
    description: str


ENTERPRISE_CONNECTOR_PREVIEWS: tuple[ConnectorPreview, ...] = (
    ConnectorPreview(
        name="PostgreSQL",
        category="Relational database",
        icon=":material/storage:",
        description="Connect to population health marts and read-only clinical warehouses.",
    ),
    ConnectorPreview(
        name="MySQL",
        category="Relational database",
        icon=":material/dns:",
        description="Query operational registry tables with governed read-only credentials.",
    ),
    ConnectorPreview(
        name="Snowflake",
        category="Cloud data warehouse",
        icon=":material/ac_unit:",
        description="Federate cohort queries directly over Snowflake Secure Views.",
    ),
    ConnectorPreview(
        name="Databricks",
        category="Lakehouse",
        icon=":material/hub:",
        description="Bind Unity Catalog Delta tables for reproducible longitudinal cohorts.",
    ),
    ConnectorPreview(
        name="SAP HANA",
        category="Enterprise ERP / health",
        icon=":material/lan:",
        description="Integrate hospital administration and commissioning extracts.",
    ),
    ConnectorPreview(
        name="NHS Secure Data Environment",
        category="Trusted research environment",
        icon=":material/shield:",
        description="Zero-row-egress TRE connector for governed ICB and PCN analytics.",
    ),
)


@st.cache_data(show_spinner=False)
def get_raw_dataset_and_labels() -> tuple[pd.DataFrame, dict[str, str]]:
    """Load and cache the raw Stata dataset and its original variable labels."""
    return load_raw_dataset()


@st.cache_data(show_spinner=False)
def get_prepared_cohort() -> pd.DataFrame:
    """Load and clean the synthetic Stata cohort once per session."""
    raw_df, _ = get_raw_dataset_and_labels()
    return prepare_cohort(raw_df)


@st.cache_data(show_spinner=False)
def get_table1() -> pd.DataFrame:
    """Compute the cached compact Table 1 summary."""
    return build_table1(get_prepared_cohort())


@st.cache_data(show_spinner=False)
def get_cohort_summary() -> CohortSummary:
    """Compute the cached deterministic cohort summary."""
    return summarize_cohort(get_prepared_cohort())


@st.cache_resource(show_spinner=False)
def get_fitted_bundle() -> FittedModelBundle:
    """Fit and cache the logistic regression models and MLTC clusters."""
    return fit_mltc_models(get_prepared_cohort())


@st.cache_data(show_spinner=False)
def get_saved_ai_examples() -> list[AssistantResult]:
    """Load saved offline AI assistant examples for no-credential review."""
    return load_saved_examples()


def init_workspace_session_state() -> None:
    """Initialize shared cross-page session state keys once per user session."""
    if "saved_profile" not in st.session_state:
        st.session_state["saved_profile"] = DEFAULT_SYNTHETIC_EXAMPLES[1]
    if "active_data_source_id" not in st.session_state:
        st.session_state["active_data_source_id"] = DEFAULT_DATA_SOURCE_ID
    if "active_workflow_id" not in st.session_state:
        st.session_state["active_workflow_id"] = None


def sync_widgets_from_profile(profile: PatientProfile) -> None:
    """Populate risk-simulator widget keys from a PatientProfile."""
    st.session_state["profile_age"] = int(profile.age)
    st.session_state["profile_sex"] = profile.sex
    st.session_state["profile_education"] = profile.education
    st.session_state["profile_marital"] = profile.marital_status
    st.session_state["profile_bp"] = profile.high_blood_pressure
    st.session_state["profile_diab"] = profile.diabetes
    st.session_state["profile_cancer"] = profile.cancer
    st.session_state["profile_lung"] = profile.lung_disease


def load_example_profile(profile: PatientProfile) -> None:
    """Persist the selected synthetic benchmark profile and sync simulator widgets."""
    st.session_state["saved_profile"] = profile
    sync_widgets_from_profile(profile)


def format_timestamp_short(iso_ts: str | None) -> str:
    """Format an ISO UTC timestamp into a compact readable string."""
    if not iso_ts:
        return "Never run"
    return iso_ts.replace("T", " ").replace("Z", " UTC")


def render_sidebar_shell() -> None:
    """Render the persistent Synthesized-style sidebar context chrome."""
    summary = get_cohort_summary()
    with st.sidebar:
        st.markdown("### :material/biotech: MLTC Studio")
        st.caption("Population health analytics platform")

        with st.container(border=True):
            st.caption("ACTIVE DATA SOURCE")
            st.markdown(f"**{DATA_SOURCE_DISPLAY_NAME}**")
            st.caption(
                f":green[:material/check_circle: Connected] · Read-only  \n"
                f"Wave-2 cohort: **{summary.n_wave2_mltc:,}** / {summary.n_total:,} rows"
            )

        with st.popover(
            "Synthetic data demo",
            icon=":material/science:",
            width="stretch",
        ):
            st.markdown("**Research demonstration — synthetic data only**")
            st.caption(
                "Built on synthetic cohort data (`interview_dataset_sample.dta`) for "
                "Primary Care Network (PCN) / ICB population-health prototyping. "
                "All outputs are aggregated or synthetic estimates — never clinical advice."
            )


def get_active_workflow_context_summary(workflow_type: WorkflowType) -> dict[str, Any]:
    """Return lightweight context metadata to display inside the AI Analyst side drawer."""
    profile: PatientProfile = st.session_state["saved_profile"]
    if workflow_type == "risk_simulation":
        return {
            "source_workflow": "Risk simulation",
            "context_note": (
                f"Active simulator profile: Age {int(profile.age)}, {profile.sex}, "
                f"{profile.marital_status}, {profile.education}."
            ),
            "suggested_prompts": [
                (
                    f"Explain the predicted mortality risk for a {int(profile.age)}-year-old "
                    f"{profile.sex.lower()} compared to 0 conditions"
                ),
                "Compare mortality risk for a 65-year-old man with 0 vs 2 conditions",
            ],
        }
    if workflow_type == "risk_modeling":
        return {
            "source_workflow": "Risk modeling & phenotyping",
            "context_note": (
                "Context: Wave-2 complete-case logistic regression (n = 9,156) "
                "and 3 co-occurring MLTC clusters."
            ),
            "suggested_prompts": [
                (
                    "Summarize the adjusted odds ratios and which MLTC cluster "
                    "has the highest mortality"
                ),
                "Why do adjusted odds ratios attenuate compared with unadjusted estimates?",
            ],
        }
    return {
        "source_workflow": "Cohort profiling",
        "context_note": "Context: Aggregated synthetic Wave-2 cohort summaries (0 raw rows).",
        "suggested_prompts": [
            "What is the mortality rate and size for women aged 70 to 80 with 2+ conditions?",
            "How many participants are excluded due to missing Wave-2 MLTC flags?",
        ],
    }
