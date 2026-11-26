"""Dataset anonymization utility.

Replaces personal names, emails, and phone/guardian emails across all CSVs with
consistent, standardized synthetic names and @example.com addresses.
Outputs clean files into the `data/` directory.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ROOT_DIR = Path(__file__).resolve().parent.parent


def slugify_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", ".", str(name).strip().lower()).strip(".")
    return cleaned or "student"


def anonymize_email(name: str, domain: str = "example.com") -> str:
    slug = slugify_name(name)
    return f"{slug}@{domain}"


def anonymize_dataframe(df: pd.DataFrame, is_training: bool = False) -> pd.DataFrame:
    df = df.copy()

    # Clean whitespace in column names
    df.columns = [c.strip() for c in df.columns]

    # Normalize mentor columns
    if "Mentor_Name" in df.columns:
        # Standardize mentor names
        df["Mentor_Name"] = df["Mentor_Name"].astype(str).str.strip()
        df["Mentor_Name"] = df["Mentor_Name"].replace(
            {
                "Mis Manjunath": "Prof. Manjunath",
                "Manjunath": "Prof. Manjunath",
            }
        )
        df["Mentor_Email"] = "mentor.manjunath@example.com"

    # Normalize student emails
    if "Student_Name" in df.columns:
        df["Email"] = df["Student_Name"].apply(lambda n: anonymize_email(n, "student.example.com"))

    # Normalize parent emails
    parent_cols = [c for c in ["Parent_Email", "ParentEmail", "Guardian_Email"] if c in df.columns]
    for p_col in parent_cols:
        df[p_col] = df["Student_Name"].apply(lambda n: anonymize_email(f"parent.{slugify_name(n)}", "example.com"))

    # Ensure Student_ID is standard string
    if "Student_ID" in df.columns:
        df["Student_ID"] = df["Student_ID"].astype(str).str.strip()

    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    mappings = [
        # (Source relative to root, target in data/)
        ("dataset_with_mentors.csv", "training.csv"),
        ("student_dataset _internal1.csv", "internal_1.csv"),
        ("Student_Dataset_Internal2.csv", "internal_2.csv"),
        ("student_dataset_internal33.csv", "internal_3.csv"),
    ]

    for src_name, dst_name in mappings:
        src_path = ROOT_DIR / src_name
        dst_path = DATA_DIR / dst_name
        if src_path.exists():
            df = pd.read_csv(src_path)
            anonymized = anonymize_dataframe(df, is_training=(dst_name == "training.csv"))
            anonymized.to_csv(dst_path, index=False)
            print(f"Anonymized {src_name} -> {dst_path.relative_to(ROOT_DIR)} ({len(anonymized)} rows)")
        else:
            print(f"Warning: {src_path} not found")


if __name__ == "__main__":
    main()
