"""Model loading, inference, and prediction contract."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import (
    DECISION_THRESHOLD_DEFAULT,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
)

logger = logging.getLogger(__name__)


class ModelArtifactWrapper:
    """Encapsulates calibrated classifier, regressor, and explainer models."""

    def __init__(self, bundle: dict[str, Any]):
        self.classifier = bundle["classifier"]
        self.regressor = bundle.get("regressor")
        self.explainer_rf = bundle.get("explainer_rf")
        self.features = bundle.get("features", FEATURE_COLUMNS)
        self.default_threshold = float(bundle.get("threshold", DECISION_THRESHOLD_DEFAULT))
        self.trained_sklearn_version = bundle.get("sklearn_version", "unknown")

        if self.trained_sklearn_version != sklearn.__version__:
            warnings.warn(
                f"Model was trained with scikit-learn version {self.trained_sklearn_version}, "
                f"but current runtime is {sklearn.__version__}. Predictions may exhibit minor drift.",
                RuntimeWarning,
                stacklevel=2,
            )


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> ModelArtifactWrapper:
    """Load model artifact bundle and return wrapper."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at '{model_path}'. Run 'python scripts/train.py' first.")

    bundle = joblib.load(model_path)
    return ModelArtifactWrapper(bundle)


def predict_risk(
    df: pd.DataFrame,
    model_wrapper: ModelArtifactWrapper | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Unified, strongly-typed prediction contract.

    Returns a DataFrame containing:
    - risk_probability (float, 0.0 to 1.0)
    - risk_score (float)
    - risk_flag (int, 0 or 1)
    - risk_band (str, 'Low' / 'Medium' / 'High')
    - top_factors (list of str)
    """
    if model_wrapper is None:
        model_wrapper = load_model()

    from src.explain import get_top_contributing_factors

    # Ensure required features exist
    missing = [c for c in model_wrapper.features if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required features for prediction: {missing}")

    X = df[model_wrapper.features].astype(float)
    active_threshold = threshold if threshold is not None else model_wrapper.default_threshold

    # Calibrated probability
    if hasattr(model_wrapper.classifier, "predict_proba"):
        probs = model_wrapper.classifier.predict_proba(X)[:, 1]
    else:
        probs = model_wrapper.classifier.decision_function(X)

    flags = (probs >= active_threshold).astype(int)

    # Continuous score
    if model_wrapper.regressor is not None:
        scores = model_wrapper.regressor.predict(X)
    else:
        scores = -100.0 + (probs * 80.0)

    # Compute risk band
    bands = []
    for p in probs:
        if p < 0.30:
            bands.append("Low")
        elif p < 0.65:
            bands.append("Medium")
        else:
            bands.append("High")

    # Generate explanations
    factors = get_top_contributing_factors(df, model_wrapper)

    result_df = df.copy()
    result_df["risk_probability"] = np.round(probs, 4)
    result_df["risk_score"] = np.round(scores, 2)
    result_df["risk_flag"] = flags
    result_df["risk_band"] = bands
    result_df["top_factors"] = factors

    return result_df
