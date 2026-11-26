"""Synthetic Noisy Label Generator.

Generates realistic, non-linear, probabilistic dropout labels with interactions
and stochastic noise. Used to test and validate models under realistic, non-trivial
conditions where metrics are not artificially perfect.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_noisy_labels(
    df: pd.DataFrame,
    noise_level: float = 0.35,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate probabilistic labels with feature interactions and noise."""
    rng = np.random.default_rng(seed)
    df = df.copy()

    # Normalized base metrics (0 to 1)
    math = df["Grade_Math"] / 100.0
    eng = df["Grade_English"] / 100.0
    sci = df["Grade_Science"] / 100.0
    att = df["Attendance_Percent"] / 100.0
    hours = np.clip(df["Study_Hours"] / 10.0, 0, 1)
    net = df["Internet_Access"]
    sports = df["Sports"]
    extra_curr = df["Extra_Curriculum"]

    # Non-linear interaction: low attendance + low STEM grades severely compound risk
    academic_avg = (math * 0.4) + (sci * 0.4) + (eng * 0.2)
    stem_crisis = np.where((math < 0.4) & (sci < 0.4), 1.2, 0.0)
    attendance_cliff = np.where(att < 0.6, (0.6 - att) * 2.5, 0.0)

    # Protective factors (buffering)
    protective_factor = (hours * 0.5) + (sports * 0.15) + (extra_curr * 0.15) + (net * 0.2)

    # Logit calculation (higher logit -> higher dropout probability)
    # Baseline intercept set so roughly 25-30% are high risk
    logit = (
        1.5
        - (academic_avg * 4.0)
        - (att * 3.5)
        + stem_crisis
        + attendance_cliff
        - (protective_factor * 2.0)
        + rng.normal(0, noise_level, size=len(df))
    )

    # Logistic sigmoid
    prob = 1.0 / (1.0 + np.exp(-logit))

    # Binary sampling based on probability
    dropout_flag = (rng.uniform(0, 1, size=len(df)) < prob).astype(int)

    # Continuous risk score (-100 to 0 scale roughly matching original range)
    risk_score = -100.0 + (prob * 80.0) + rng.normal(0, 3.0, size=len(df))

    df["Risk_Score"] = np.round(risk_score, 2)
    df["Risk_to_Dropout"] = dropout_flag
    df["Dropout_Probability_True"] = np.round(prob, 4)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate noisy labels for realistic evaluation")
    parser.add_argument("--input", default="data/training.csv", help="Input dataset path")
    parser.add_argument("--output", default="data/training_noisy.csv", help="Output dataset path")
    parser.add_argument("--noise", type=float, default=0.35, help="Standard deviation of noise")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    df = pd.read_csv(in_path)
    noisy_df = generate_noisy_labels(df, noise_level=args.noise)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    noisy_df.to_csv(out_path, index=False)

    print(f"Generated realistic noisy dataset at {out_path} ({len(noisy_df)} rows)")
    print(f"Positive dropout rate: {noisy_df['Risk_to_Dropout'].mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
