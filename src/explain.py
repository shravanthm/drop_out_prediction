"""Model explanation engine.

Generates human-readable, plain-language top-3 contributing risk factors using
SHAP TreeExplainer and feature deviations from cohort benchmarks, with a robust
rule-based fallback.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

# Standard academic cohort benchmarks for fallback comparison
COHORT_BENCHMARKS = {
    "Attendance_Percent": 75.0,
    "Grade_Math": 55.0,
    "Grade_English": 55.0,
    "Grade_Science": 55.0,
    "Study_Hours": 2.5,
    "Extra_Courses": 1.0,
    "Certificates": 1.0,
    "Sports": 0.5,
    "Extra_Curriculum": 0.5,
    "Internet_Access": 0.8,
}


def fallback_rule_reasons(row: dict[str, Any]) -> list[str]:
    """Rule-based reason generator used as an infallible fallback."""
    reasons = []
    att = float(row.get("Attendance_Percent", 100))
    if att < 60:
        reasons.append(f"Low attendance ({att:.0f}%, below the 60% minimum required)")

    math = float(row.get("Grade_Math", 70))
    eng = float(row.get("Grade_English", 70))
    sci = float(row.get("Grade_Science", 70))
    avg = (math + eng + sci) / 3.0

    if avg < 50:
        reasons.append(f"Academic distress in core subjects (average {avg:.1f}%)")
    elif math < 40:
        reasons.append(f"Critical struggle in Mathematics ({math:.0f}%)")
    elif sci < 40:
        reasons.append(f"Critical struggle in Science ({sci:.0f}%)")

    hours = float(row.get("Study_Hours", 3))
    if hours < 2:
        reasons.append(f"Insufficient study time ({hours:.1f} hrs/day)")

    if float(row.get("Sports", 1)) == 0 and float(row.get("Extra_Curriculum", 1)) == 0:
        reasons.append("No active participation in sports or extracurricular activities")

    if float(row.get("Internet_Access", 1)) == 0:
        reasons.append("Lack of home internet connectivity for learning resources")

    return reasons[:3] if reasons else ["General academic performance and attendance monitoring recommended."]


def format_factor_text(feature: str, val: float, cohort_mean: float) -> str:
    """Translates a feature deviation into an empathetic, plain-language description."""
    if feature == "Attendance_Percent":
        return f"Attendance is low at {val:.0f}% (cohort benchmark: {cohort_mean:.0f}%)"
    elif feature == "Grade_Math":
        return f"Mathematics performance ({val:.0f}) is below expected standard ({cohort_mean:.0f})"
    elif feature == "Grade_Science":
        return f"Science performance ({val:.0f}) is below class average ({cohort_mean:.0f})"
    elif feature == "Grade_English":
        return f"English grade ({val:.0f}) needs additional language support"
    elif feature == "Study_Hours":
        return f"Study hours ({val:.1f} hrs/day) are below recommended revision time"
    elif feature == "Internet_Access" and val == 0:
        return "Lack of home internet access limiting self-paced study"
    elif feature in ("Sports", "Extra_Curriculum") and val == 0:
        return "Low engagement in extracurricular or co-curricular programs"
    elif feature in ("Extra_Courses", "Certificates") and val == 0:
        return "No supplementary coursework or skill certifications recorded"
    else:
        return f"Indicator '{feature}' ({val:.1f}) deviates from cohort standard"


def compute_shap_explanations(
    df: pd.DataFrame,
    model_wrapper: Any,
) -> list[list[str]]:
    """Computes top contributing factors using SHAP TreeExplainer."""
    try:
        import shap

        rf_model = getattr(model_wrapper, "explainer_rf", None)
        if rf_model is None:
            # Fallback to base estimator inside calibrated classifier if possible
            if hasattr(model_wrapper.classifier, "calibrated_classifiers_"):
                rf_model = model_wrapper.classifier.calibrated_classifiers_[0].estimator
            else:
                return []

        explainer = shap.TreeExplainer(rf_model)
        X = df[FEATURE_COLUMNS].astype(float)
        shap_values = explainer.shap_values(X)

        # In modern SHAP, binary classification shap_values is a list [class0, class1] or 3D array
        if isinstance(shap_values, list):
            sv = shap_values[1]  # positive class (dropout risk)
        elif len(shap_values.shape) == 3:
            sv = shap_values[:, :, 1]
        else:
            sv = shap_values

        cohort_means = df[FEATURE_COLUMNS].mean().to_dict()

        results = []
        for i in range(len(df)):
            row_sv = sv[i]
            # Higher positive SHAP value = pushes towards dropout risk
            sorted_indices = np.argsort(-row_sv)
            row_factors = []
            for idx in sorted_indices:
                feat = FEATURE_COLUMNS[idx]
                feat_val = float(X.iloc[i][feat])
                cohort_val = float(cohort_means.get(feat, COHORT_BENCHMARKS.get(feat, 50.0)))

                # Only include factors that positively contribute to risk or are below benchmarks
                if row_sv[idx] > 0 or feat_val < cohort_val:
                    row_factors.append(format_factor_text(feat, feat_val, cohort_val))
                if len(row_factors) >= 3:
                    break

            if not row_factors:
                row_factors = fallback_rule_reasons(df.iloc[i].to_dict())
            results.append(row_factors)

        return results
    except Exception as e:
        logger.warning(f"SHAP explanation computation failed; using fallback rules: {e}")
        return []


def get_top_contributing_factors(
    df: pd.DataFrame,
    model_wrapper: Any,
) -> list[list[str]]:
    """Primary entry point for obtaining top 3 contributing factors per student."""
    shap_results = compute_shap_explanations(df, model_wrapper)
    if shap_results and len(shap_results) == len(df):
        return shap_results

    # Fallback to feature deviation + rule engine
    results = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        reasons = fallback_rule_reasons(row_dict)
        results.append(reasons)

    return results
