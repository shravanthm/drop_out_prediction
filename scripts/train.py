"""Model Training Pipeline for Student Dropout Risk Prediction.

Trains:
1. Calibrated Random Forest Classifier for `Risk_to_Dropout` (prioritizing recall).
2. Random Forest Regressor for continuous `Risk_Score`.
3. Logistic Regression baseline for comparison.

Evaluates via 5-fold Stratified K-Fold CV + Holdout test set.
Outputs model artifact and detailed `metadata.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "Grade_Math",
    "Grade_English",
    "Grade_Science",
    "Sports",
    "Extra_Courses",
    "Certificates",
    "Study_Hours",
    "Extra_Curriculum",
    "Internet_Access",
    "Attendance_Percent",
]


def compute_file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def evaluate_classifier(
    clf: object,
    X_val: np.ndarray | pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    threshold: float = 0.40,
) -> dict[str, float | list[list[int]]]:
    # Predict probabilities for positive class (1)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_val)[:, 1]
    else:
        probs = clf.decision_function(X_val)

    preds = (probs >= threshold).astype(int)

    cm = confusion_matrix(y_val, preds).tolist()
    precision = float(precision_score(y_val, preds, zero_division=0))
    recall = float(recall_score(y_val, preds, zero_division=0))
    f1 = float(f1_score(y_val, preds, zero_division=0))
    roc_auc = float(roc_auc_score(y_val, probs))
    pr_auc = float(average_precision_score(y_val, probs))

    return {
        "threshold": threshold,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": cm,
    }


def cross_validate_classifier(
    clf_factory,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
    threshold: float = 0.40,
) -> dict[str, float]:
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    precisions, recalls, f1s, roc_aucs, pr_aucs = [], [], [], [], []

    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

        model = clf_factory()
        model.fit(X_tr, y_tr)
        metrics = evaluate_classifier(model, X_va, y_va, threshold=threshold)

        precisions.append(metrics["precision"])
        recalls.append(metrics["recall"])
        f1s.append(metrics["f1"])
        roc_aucs.append(metrics["roc_auc"])
        pr_aucs.append(metrics["pr_auc"])

    return {
        "cv_precision_mean": round(float(np.mean(precisions)), 4),
        "cv_recall_mean": round(float(np.mean(recalls)), 4),
        "cv_f1_mean": round(float(np.mean(f1s)), 4),
        "cv_roc_auc_mean": round(float(np.mean(roc_aucs)), 4),
        "cv_pr_auc_mean": round(float(np.mean(pr_aucs)), 4),
    }


def train_and_evaluate(
    data_path: Path,
    output_dir: Path,
    decision_threshold: float = 0.40,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)

    missing_cols = [c for c in FEATURE_COLUMNS + ["Risk_Score", "Risk_to_Dropout"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    X = df[FEATURE_COLUMNS]
    y_class = df["Risk_to_Dropout"].astype(int)
    y_reg = df["Risk_Score"].astype(float)

    data_hash = compute_file_hash(data_path)

    print(f"📊 Dataset: {data_path} ({len(df)} samples)")
    print(f"   Positive class ratio: {y_class.mean() * 100:.2f}% ({y_class.sum()}/{len(y_class)})")

    # Stratified Train/Test Split
    X_train, X_test, y_train_cls, y_test_cls, y_train_reg, y_test_reg = train_test_split(
        X, y_class, y_reg, test_size=0.20, stratify=y_class, random_state=42
    )

    # 1. Baseline: Logistic Regression
    print("\n🔍 Cross-validating Logistic Regression Baseline...")
    lr_cv = cross_validate_classifier(
        lambda: Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", random_state=42))]
        ),
        X,
        y_class,
        threshold=decision_threshold,
    )
    print(
        f"   Baseline CV F1: {lr_cv['cv_f1_mean']}, Recall: {lr_cv['cv_recall_mean']}, ROC-AUC: {lr_cv['cv_roc_auc_mean']}"
    )

    # 2. Main Model: Calibrated Random Forest Classifier
    print("\n🌲 Training Calibrated Random Forest Classifier...")
    base_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
    )
    calibrated_clf = CalibratedClassifierCV(estimator=base_rf, method="sigmoid", cv=3)

    rf_cv = cross_validate_classifier(
        lambda: CalibratedClassifierCV(
            estimator=RandomForestClassifier(
                n_estimators=100, max_depth=8, min_samples_split=4, class_weight="balanced", random_state=42
            ),
            method="sigmoid",
            cv=3,
        ),
        X,
        y_class,
        threshold=decision_threshold,
    )
    print(f"   RF CV F1: {rf_cv['cv_f1_mean']}, Recall: {rf_cv['cv_recall_mean']}, ROC-AUC: {rf_cv['cv_roc_auc_mean']}")

    calibrated_clf.fit(X_train, y_train_cls)
    test_metrics_cls = evaluate_classifier(calibrated_clf, X_test, y_test_cls, threshold=decision_threshold)
    print("\n📈 Test Set Evaluation (Calibrated Classifier):")
    print(f"   Threshold: {decision_threshold} (chosen to prioritize recall)")
    print(f"   Precision: {test_metrics_cls['precision']}")
    print(f"   Recall:    {test_metrics_cls['recall']}")
    print(f"   F1-Score:  {test_metrics_cls['f1']}")
    print(f"   ROC-AUC:   {test_metrics_cls['roc_auc']}")
    print(f"   PR-AUC:    {test_metrics_cls['pr_auc']}")
    print(f"   Confusion Matrix: {test_metrics_cls['confusion_matrix']}")

    # 3. Regressor for Risk_Score
    print("\n📉 Training Random Forest Regressor for continuous Risk_Score...")
    regressor = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
    regressor.fit(X_train, y_train_reg)
    y_pred_reg = regressor.predict(X_test)
    reg_mse = float(mean_squared_error(y_test_reg, y_pred_reg))
    reg_r2 = float(r2_score(y_test_reg, y_pred_reg))
    print(f"   Regressor Test MSE: {reg_mse:.4f}, R²: {reg_r2:.4f}")

    # Feature Importances (from uncalibrated RF fit on full dataset)
    feature_explainer_rf = RandomForestClassifier(
        n_estimators=100, max_depth=8, min_samples_split=4, class_weight="balanced", random_state=42
    )
    feature_explainer_rf.fit(X, y_class)
    feature_importances = dict(
        zip(FEATURE_COLUMNS, [round(float(v), 4) for v in feature_explainer_rf.feature_importances_])
    )

    # Save Model Bundle
    model_bundle = {
        "classifier": calibrated_clf,
        "regressor": regressor,
        "explainer_rf": feature_explainer_rf,
        "features": FEATURE_COLUMNS,
        "threshold": decision_threshold,
        "sklearn_version": sklearn.__version__,
    }

    model_path = output_dir / "student_risk_model.pkl"
    joblib.dump(model_bundle, model_path)
    print(f"\n💾 Model bundle saved to {model_path}")

    # Save Metadata JSON
    metadata = {
        "training_date": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "dataset_name": data_path.name,
        "data_sha256": data_hash,
        "feature_columns": FEATURE_COLUMNS,
        "decision_threshold": decision_threshold,
        "classification_metrics": {
            "cross_validation": rf_cv,
            "test_set": test_metrics_cls,
        },
        "regression_metrics": {
            "test_mse": round(reg_mse, 4),
            "test_r2": round(reg_r2, 4),
        },
        "baseline_comparison": {
            "logistic_regression_cv": lr_cv,
        },
        "feature_importances": feature_importances,
    }

    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"📄 Metadata written to {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train student dropout risk models")
    parser.add_argument("--data", default="data/training.csv", help="Path to training CSV")
    parser.add_argument("--output", default="models", help="Output directory for model and metadata")
    parser.add_argument(
        "--threshold", type=float, default=0.40, help="Classification decision threshold (default: 0.40)"
    )
    args = parser.parse_args()

    train_and_evaluate(
        data_path=Path(args.data),
        output_dir=Path(args.output),
        decision_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
