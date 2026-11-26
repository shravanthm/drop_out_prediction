"""Data validation and ingestion layer.

Provides strict schema checks, range validations, email verification, duplicate
detection, and explicit error breakdown without silent imputation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Tuple

import pandas as pd

from src.config import FEATURE_COLUMNS, OPTIONAL_COLUMNS, REQUIRED_METADATA_COLUMNS

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@dataclass
class ValidationReport:
    is_valid: bool
    total_rows: int
    valid_rows_count: int
    invalid_rows_count: int
    missing_required_columns: list[str]
    row_errors: pd.DataFrame
    duplicate_ids: list[str]


def validate_email_format(email: str) -> bool:
    if not isinstance(email, str) or not email.strip():
        return False
    return bool(EMAIL_REGEX.match(email.strip()))


def validate_student_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, ValidationReport]:
    """Strictly validates uploaded student CSV dataset.

    Returns:
        (valid_df, validation_report)
    """
    cleaned_df = df.copy()
    cleaned_df.columns = [str(c).strip() for c in cleaned_df.columns]

    # Standardize Parent_Email column if present under alternative names
    for col in OPTIONAL_COLUMNS:
        if col in cleaned_df.columns and col != "Parent_Email":
            cleaned_df["Parent_Email"] = cleaned_df[col]
            break

    # 1. Column existence checks
    required_cols = REQUIRED_METADATA_COLUMNS + FEATURE_COLUMNS
    missing_cols = [c for c in required_cols if c not in cleaned_df.columns]

    if missing_cols:
        report = ValidationReport(
            is_valid=False,
            total_rows=len(cleaned_df),
            valid_rows_count=0,
            invalid_rows_count=len(cleaned_df),
            missing_required_columns=missing_cols,
            row_errors=pd.DataFrame(),
            duplicate_ids=[],
        )
        return pd.DataFrame(), report

    # 2. Check duplicate IDs
    cleaned_df["Student_ID"] = cleaned_df["Student_ID"].astype(str).str.strip()
    id_counts = cleaned_df["Student_ID"].value_counts()
    duplicate_ids = id_counts[id_counts > 1].index.tolist()

    error_records = []

    for idx, row in cleaned_df.iterrows():
        reasons = []
        sid = row["Student_ID"]

        if not sid or sid.lower() == "nan":
            reasons.append("Missing Student_ID")
        elif sid in duplicate_ids:
            reasons.append(f"Duplicate Student_ID ({sid})")

        # Name
        sname = str(row.get("Student_Name", "")).strip()
        if not sname or sname.lower() == "nan":
            reasons.append("Missing Student_Name")

        # Email formats
        if not validate_email_format(row.get("Email")):
            reasons.append(f"Invalid Student Email: {row.get('Email')}")
        if not validate_email_format(row.get("Mentor_Email")):
            reasons.append(f"Invalid Mentor Email: {row.get('Mentor_Email')}")
        if "Parent_Email" in row and pd.notna(row["Parent_Email"]) and str(row["Parent_Email"]).strip():
            if not validate_email_format(row["Parent_Email"]):
                reasons.append(f"Invalid Parent Email: {row.get('Parent_Email')}")

        # Numeric and range checks for features
        for f_col in FEATURE_COLUMNS:
            val = row.get(f_col)
            if pd.isna(val):
                reasons.append(f"Missing value in '{f_col}'")
                continue

            try:
                num_val = float(val)
            except (ValueError, TypeError):
                reasons.append(f"Non-numeric value '{val}' in '{f_col}'")
                continue

            # Specific range checks
            if f_col in ["Grade_Math", "Grade_English", "Grade_Science"]:
                if not (0.0 <= num_val <= 100.0):
                    reasons.append(f"Grade out of range [0-100] in '{f_col}' ({num_val})")
            elif f_col == "Attendance_Percent":
                if not (0.0 <= num_val <= 100.0):
                    reasons.append(f"Attendance out of range [0-100%] ({num_val})")
            elif f_col in ["Sports", "Extra_Curriculum", "Internet_Access"]:
                if num_val not in (0.0, 1.0):
                    reasons.append(f"Binary flag '{f_col}' must be 0 or 1 ({num_val})")
            elif f_col == "Study_Hours":
                if num_val < 0.0 or num_val > 24.0:
                    reasons.append(f"Study_Hours out of reasonable bounds [0-24] ({num_val})")
            elif f_col in ["Extra_Courses", "Certificates"]:
                if num_val < 0.0:
                    reasons.append(f"Count '{f_col}' cannot be negative ({num_val})")

        if reasons:
            error_records.append(
                {
                    "Row_Index": idx + 1,
                    "Student_ID": sid,
                    "Student_Name": sname,
                    "Validation_Errors": "; ".join(reasons),
                }
            )

    row_errors_df = pd.DataFrame(error_records)
    invalid_indices = [r["Row_Index"] - 1 for r in error_records]
    valid_df = cleaned_df.drop(index=invalid_indices).reset_index(drop=True)

    report = ValidationReport(
        is_valid=(len(error_records) == 0 and len(missing_cols) == 0),
        total_rows=len(cleaned_df),
        valid_rows_count=len(valid_df),
        invalid_rows_count=len(invalid_indices),
        missing_required_columns=[],
        row_errors=row_errors_df,
        duplicate_ids=duplicate_ids,
    )

    return valid_df, report
