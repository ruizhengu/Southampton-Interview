"""Reusable Apache ECharts visualizations for MLTC Studio."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mltc_risk import CohortSummary, FittedModelBundle, RiskPrediction


def render_condition_prevalence_chart(prevalence_pct: dict[str, float]) -> None:
    """Render horizontal ECharts bar chart for baseline condition prevalence (%)."""
    df = pd.DataFrame(
        {
            "Condition": list(prevalence_pct.keys()),
            "Prevalence": [round(float(v), 2) for v in prevalence_pct.values()],
        }
    ).sort_values("Prevalence", ascending=True)

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 140, "right": 36, "top": 16, "bottom": 32},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "name": "%", "max": 100},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Prevalence (%)",
                    "encode": {"x": "Prevalence", "y": "Condition"},
                    "barMaxWidth": 28,
                    "label": {"show": True, "position": "right", "formatter": "{@[1]}%"},
                }
            ],
        },
        height=240,
        alt=(
            "Prevalence percentage of the four baseline long-term conditions in the filtered cohort"
        ),
    )


def render_mltc_distribution_chart(group_counts: dict[str, int]) -> None:
    """Render vertical ECharts bar chart for MLTC condition-count distribution."""
    df = pd.DataFrame(
        {
            "Conditions": list(group_counts.keys()),
            "Participants": [int(v) for v in group_counts.values()],
        }
    )

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 56, "right": 20, "top": 24, "bottom": 36},
            "dataset": {"source": df},
            "xAxis": {
                "type": "category",
                "name": "Conditions",
                "nameLocation": "middle",
                "nameGap": 24,
            },
            "yAxis": {"type": "value"},
            "series": [
                {
                    "type": "bar",
                    "name": "Participants",
                    "encode": {"x": "Conditions", "y": "Participants"},
                    "barMaxWidth": 42,
                    "label": {"show": True, "position": "top"},
                }
            ],
        },
        height=240,
        alt="Participant counts across 0, 1, 2, and 3+ baseline long-term conditions",
    )


def render_odds_ratio_chart(bundle: FittedModelBundle) -> None:
    """Render grouped ECharts bar chart comparing unadjusted vs adjusted odds ratios."""
    art = bundle.artifact
    unadj = {e.label: e for e in art.unadjusted_categorical.estimates}
    adj = {e.label: e for e in art.adjusted_categorical.estimates}
    labels = ["1 condition (vs 0)", "2 conditions (vs 0)", "3+ conditions (vs 0)"]

    df = pd.DataFrame(
        [
            {
                "Group": lbl.replace(" (vs 0)", ""),
                "Unadjusted OR": round(unadj[lbl].odds_ratio, 2),
                "Adjusted OR": round(adj[lbl].odds_ratio, 2),
            }
            for lbl in labels
        ]
    )

    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 48, "right": 24, "top": 36, "bottom": 32},
            "dataset": {"source": df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "Odds ratio"},
            "series": [
                {
                    "type": "bar",
                    "name": "Unadjusted OR",
                    "encode": {"x": "Group", "y": "Unadjusted OR"},
                    "barMaxWidth": 34,
                    "label": {"show": True, "position": "top"},
                    "markLine": {
                        "silent": True,
                        "symbol": "none",
                        "data": [{"yAxis": 1.0, "name": "No effect (OR = 1.0)"}],
                        "label": {"formatter": "OR = 1.0"},
                    },
                },
                {
                    "type": "bar",
                    "name": "Adjusted OR",
                    "encode": {"x": "Group", "y": "Adjusted OR"},
                    "barMaxWidth": 34,
                    "label": {"show": True, "position": "top"},
                },
            ],
        },
        height=300,
        alt=(
            "Adjusted mortality odds ratios rise steadily from 1 to 3+ conditions "
            "and attenuate slightly after sociodemographic adjustment"
        ),
    )


def render_cluster_mortality_chart(bundle: FittedModelBundle) -> None:
    """Render ECharts comparison of crude mortality rate and share across the 3 MLTC clusters."""
    df = pd.DataFrame(
        [
            {
                "Cluster": c.cluster_name,
                "Mortality rate (%)": round(c.mortality_rate_pct, 2),
                "Share of multimorbid (%)": round(c.pct_of_multimorbid, 1),
            }
            for c in bundle.artifact.clusters
        ]
    )

    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 48, "right": 24, "top": 36, "bottom": 42},
            "dataset": {"source": df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "%"},
            "series": [
                {
                    "type": "bar",
                    "name": "Mortality rate (%)",
                    "encode": {"x": "Cluster", "y": "Mortality rate (%)"},
                    "barMaxWidth": 36,
                    "label": {"show": True, "position": "top", "formatter": "{@[1]}%"},
                },
                {
                    "type": "bar",
                    "name": "Share of multimorbid (%)",
                    "encode": {"x": "Cluster", "y": "Share of multimorbid (%)"},
                    "barMaxWidth": 36,
                    "label": {"show": True, "position": "top", "formatter": "{@[2]}%"},
                },
            ],
        },
        height=260,
        alt="Crude mortality rate and cohort share across the three multimorbid condition clusters",
    )


def render_risk_comparison_chart(pred: RiskPrediction) -> None:
    """Render horizontal ECharts comparison of active profile risk vs 0-condition peer baseline."""
    df = pd.DataFrame(
        [
            {
                "Profile": "0-condition peer baseline",
                "Risk (%)": round(pred.baseline_zero_condition_probability * 100, 2),
            },
            {
                "Profile": f"Active profile ({pred.n_conditions} condition(s))",
                "Risk (%)": round(pred.predicted_probability * 100, 2),
            },
        ]
    )
    max_axis = max(25.0, round(pred.ci_high * 100 * 1.25, 0))

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 190, "right": 48, "top": 16, "bottom": 32},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "name": "Predicted mortality risk (%)", "max": max_axis},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Predicted risk (%)",
                    "encode": {"x": "Risk (%)", "y": "Profile"},
                    "barMaxWidth": 28,
                    "label": {"show": True, "position": "right", "formatter": "{@[1]}%"},
                }
            ],
        },
        height=170,
        alt=(
            f"Active synthetic profile predicted mortality risk of "
            f"{pred.predicted_probability * 100:.2f}% compared with "
            f"{pred.baseline_zero_condition_probability * 100:.2f}% for a 0-condition peer"
        ),
    )


def render_cohort_funnel_chart(summary: CohortSummary) -> None:
    """Render horizontal ECharts cohort attrition funnel for Data Sources quality view."""
    df = pd.DataFrame(
        [
            {"Stage": "Complete-case model cohort", "Participants": summary.n_complete_case},
            {"Stage": "Wave-2 MLTC cohort", "Participants": summary.n_wave2_mltc},
            {"Stage": "Full raw Stata dataset", "Participants": summary.n_total},
        ]
    )

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 185, "right": 56, "top": 16, "bottom": 32},
            "dataset": {"source": df},
            "xAxis": {"type": "value", "name": "Participants"},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Participants",
                    "encode": {"x": "Participants", "y": "Stage"},
                    "barMaxWidth": 28,
                    "label": {"show": True, "position": "right"},
                }
            ],
        },
        height=200,
        alt=(
            "Cohort attrition from 16,731 raw records to 9,170 Wave-2 "
            "and 9,156 complete-case participants"
        ),
    )
