"""Tests for model prediction schema, typed outputs, and explanations."""

import pandas as pd

from src.model import load_model, predict_risk


def test_predict_risk_contract():
    model = load_model()

    # Load two distinct samples from training data (one unflagged, one flagged)
    train_df = pd.read_csv("data/training.csv")
    unflagged_sample = train_df[train_df["Risk_to_Dropout"] == 0].iloc[0:1].copy()
    flagged_sample = train_df[train_df["Risk_to_Dropout"] == 1].iloc[0:1].copy()

    test_batch = pd.concat([unflagged_sample, flagged_sample], ignore_index=True)
    test_batch["Student_ID"] = ["STU-01", "STU-02"]

    preds = predict_risk(test_batch, model_wrapper=model, threshold=0.40)

    # 1. Check typed output columns
    expected_cols = ["risk_probability", "risk_score", "risk_flag", "risk_band", "top_factors"]
    for col in expected_cols:
        assert col in preds.columns

    # 2. Verify probability bounds
    assert (preds["risk_probability"] >= 0.0).all()
    assert (preds["risk_probability"] <= 1.0).all()

    # 3. Verify risk flags match threshold logic
    for _, row in preds.iterrows():
        if row["risk_probability"] >= 0.40:
            assert row["risk_flag"] == 1
        else:
            assert row["risk_flag"] == 0

    # 4. Verify explanations exist and are non-empty list of strings
    factors = preds.iloc[0]["top_factors"]
    assert isinstance(factors, list)
    assert len(factors) > 0
    assert isinstance(factors[0], str)
