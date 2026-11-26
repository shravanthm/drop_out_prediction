"""Scheduled batch prediction CLI script.

Designed for automated cron jobs or CI/CD pipelines to scan a designated folder
for new student examination CSVs, validate schema, execute calibrated inference,
record longitudinal history into SQLite, and optionally emit summary reports.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import DECISION_THRESHOLD_DEFAULT, EXAM_OPTIONS
from src.data import validate_student_dataset
from src.history import init_db, record_assessment_run
from src.model import load_model, predict_risk


def process_folder(
    input_dir: Path,
    output_dir: Path,
    internal_name: str,
    threshold: float = DECISION_THRESHOLD_DEFAULT,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_files = list(input_dir.glob("*.csv"))

    if not csv_files:
        print(f"No CSV files found in {input_dir}")
        return

    init_db()
    model = load_model()

    print(f"🚀 Running batch prediction on {len(csv_files)} file(s) for '{internal_name}'...")

    for csv_file in csv_files:
        print(f"\n📂 Processing {csv_file.name}...")
        try:
            df = pd.read_csv(csv_file, dtype={"Student_ID": str})
            valid_df, report = validate_student_dataset(df)

            if not report.is_valid:
                print(f"   ⚠️ Validation warnings: {report.invalid_rows_count} bad row(s)")
                if report.missing_required_columns:
                    print(f"   ❌ Missing columns: {report.missing_required_columns}. Skipping.")
                    continue

            if valid_df.empty:
                print("   ❌ No valid rows to process. Skipping.")
                continue

            preds = predict_risk(valid_df, model_wrapper=model, threshold=threshold)
            tracked = record_assessment_run(preds, internal_name)

            out_csv = output_dir / f"predictions_{csv_file.stem}.csv"
            tracked.to_csv(out_csv, index=False)
            flagged_count = (tracked["risk_flag"] == 1).sum()
            print(f"   ✅ Processed {len(tracked)} students ({flagged_count} at-risk) -> {out_csv.name}")

        except Exception as e:
            print(f"   ❌ Error processing {csv_file.name}: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scheduled Batch Prediction on Student CSVs")
    parser.add_argument("--input-dir", default="data", help="Directory containing input exam CSVs")
    parser.add_argument("--output-dir", default="reports/batch_predictions", help="Directory for output CSVs")
    parser.add_argument("--internal", default="Internal 1", choices=EXAM_OPTIONS, help="Exam cycle name")
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD_DEFAULT, help="Decision threshold")
    args = parser.parse_args()

    process_folder(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        internal_name=args.internal,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
