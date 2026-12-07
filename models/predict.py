import json
import os
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd

from models.preprocessing import FEATURE_COLUMNS, FEATURE_METADATA


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAVED_MODEL_DIR = os.path.join(BASE_DIR, "models", "saved_model")
MODEL_BUNDLE_PATH = os.path.join(SAVED_MODEL_DIR, "credit_risk_pipeline.joblib")
METADATA_PATH = os.path.join(SAVED_MODEL_DIR, "model_metadata.json")

_BUNDLE_CACHE: Dict[str, Any] | None = None
_METADATA_CACHE: Dict[str, Any] | None = None


class PredictionInputError(Exception):
    """Raised when user prediction inputs fail validation."""

    def __init__(self, message: str, errors: List[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.errors = errors or [message]


def load_model_bundle() -> Dict[str, Any]:
    """Load and cache the trained joblib model bundle."""
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE is None:
        if not os.path.exists(MODEL_BUNDLE_PATH):
            raise FileNotFoundError(
                "Trained ML model bundle not found. Run `python models/train_model.py` first."
            )
        _BUNDLE_CACHE = joblib.load(MODEL_BUNDLE_PATH)
    return _BUNDLE_CACHE


def load_model_metadata() -> Dict[str, Any] | None:
    """Load saved training metadata and evaluation metrics if available."""
    global _METADATA_CACHE
    if _METADATA_CACHE is None and os.path.exists(METADATA_PATH):
        with open(METADATA_PATH, "r", encoding="utf-8") as fh:
            _METADATA_CACHE = json.load(fh)
    return _METADATA_CACHE


def validate_prediction_inputs(raw_inputs: Dict[str, Any]) -> Dict[str, float]:
    """Validate and coerce raw user input values to the exact training schema."""
    cleaned: Dict[str, float] = {}
    errors: List[str] = []

    for col in FEATURE_COLUMNS:
        meta = FEATURE_METADATA[col]
        raw_val = raw_inputs.get(col)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"'{meta['label']}' is required.")
            continue

        try:
            val = float(str(raw_val).strip())
        except ValueError:
            errors.append(f"'{meta['label']}' must be a valid number.")
            continue

        if pd.isna(val):
            errors.append(f"'{meta['label']}' cannot be NaN.")
            continue

        min_val = float(meta["min"])
        if val < min_val:
            errors.append(
                f"'{meta['label']}' must be at least {min_val:g} (received {val:g})."
            )
            continue

        if meta.get("integer"):
            val = float(int(round(val)))

        cleaned[col] = val

    if errors:
        raise PredictionInputError("Invalid prediction input values.", errors=errors)

    return cleaned


def predict_credit_risk(raw_inputs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run supervised ML credit risk prediction and compute model-faithful explanations.
    """
    validated = validate_prediction_inputs(raw_inputs)
    bundle = load_model_bundle()

    pipeline = bundle["pipeline"]
    model_name = bundle["model_name"]
    train_medians: Dict[str, float] = bundle["train_medians"]
    global_importance: List[Dict[str, Any]] = bundle["feature_importance"]

    input_df = pd.DataFrame([validated], columns=FEATURE_COLUMNS)
    prob_default = float(pipeline.predict_proba(input_df)[0, 1])
    predicted_class = int(pipeline.predict(input_df)[0])

    default_pct = round(prob_default * 100.0, 2)
    repayment_pct = round((1.0 - prob_default) * 100.0, 2)

    if prob_default < 0.30:
        risk_category = "Low Risk"
        risk_color = "success"
        predicted_label = "Low Delinquency Risk (Class 0)"
    elif prob_default < 0.60:
        risk_category = "Moderate Risk"
        risk_color = "warning"
        predicted_label = (
            "Moderate Delinquency Risk (Class 1)"
            if predicted_class == 1
            else "Moderate / Borderline Risk (Class 0)"
        )
    else:
        risk_category = "High Risk"
        risk_color = "danger"
        predicted_label = "Elevated Delinquency Risk (Class 1)"

    explanation = _explain_instance(
        pipeline=pipeline,
        validated=validated,
        base_prob=prob_default,
        train_medians=train_medians,
        global_importance=global_importance,
    )

    return {
        "model_name": model_name,
        "inputs": validated,
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "risk_category": risk_category,
        "risk_color": risk_color,
        "default_probability": default_pct,
        "repayment_probability": repayment_pct,
        "explanation": explanation,
    }


def _explain_instance(
    pipeline: Any,
    validated: Dict[str, float],
    base_prob: float,
    train_medians: Dict[str, float],
    global_importance: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute local baseline-perturbation feature impacts and group summaries.

    Measures exact probability shift when replacing each model feature individually
    with its training-set median baseline, preserving complete faithfulness to the
    deployed model and its exact feature set.
    """
    imp_lookup = {item["feature"]: item["importance_pct"] for item in global_importance}
    local_factors: List[Dict[str, Any]] = []
    group_totals: Dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        meta = FEATURE_METADATA[col]
        baseline_val = float(train_medians.get(col, validated[col]))
        perturbed = dict(validated)
        perturbed[col] = baseline_val
        perturbed_df = pd.DataFrame([perturbed], columns=FEATURE_COLUMNS)
        perturbed_prob = float(pipeline.predict_proba(perturbed_df)[0, 1])

        # Positive delta means borrower's value pushes default risk HIGHER than baseline
        delta_pct = round((base_prob - perturbed_prob) * 100.0, 2)
        if delta_pct > 0.5:
            direction = "increases_risk"
            direction_label = "Increases estimated risk"
        elif delta_pct < -0.5:
            direction = "reduces_risk"
            direction_label = "Reduces estimated risk"
        else:
            direction = "neutral"
            direction_label = "Minimal deviation from baseline"

        group_name = str(meta["group"])
        group_totals[group_name] = group_totals.get(group_name, 0.0) + abs(delta_pct)

        local_factors.append(
            {
                "feature": col,
                "label": meta["label"],
                "group": group_name,
                "user_value": validated[col],
                "baseline_median": baseline_val,
                "impact_pct": delta_pct,
                "abs_impact": round(abs(delta_pct), 2),
                "direction": direction,
                "direction_label": direction_label,
                "global_importance_pct": imp_lookup.get(col, 0.0),
            }
        )

    local_factors.sort(key=lambda item: (item["abs_impact"], item["global_importance_pct"]), reverse=True)

    group_summary = [
        {
            "group": grp,
            "total_abs_impact_pct": round(val, 2),
        }
        for grp, val in sorted(group_totals.items(), key=lambda x: x[1], reverse=True)
    ]

    return {
        "local_factors": local_factors,
        "top_drivers": local_factors[:5],
        "group_summary": group_summary,
        "global_importance": global_importance,
    }
