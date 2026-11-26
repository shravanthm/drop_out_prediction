"""Global configuration, constants, schema definitions, and credentials loader."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
TEMPLATES_DIR = ROOT_DIR / "templates"
FONTS_DIR = ROOT_DIR / "fonts"
DEFAULT_DB_PATH = ROOT_DIR / "student_history.db"

# Model paths
DEFAULT_MODEL_PATH = MODELS_DIR / "student_risk_model.pkl"
DEFAULT_METADATA_PATH = MODELS_DIR / "metadata.json"

# Feature column definitions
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

# Required metadata columns in uploaded CSVs
REQUIRED_METADATA_COLUMNS = [
    "Student_ID",
    "Student_Name",
    "Email",
    "Mentor_Name",
    "Mentor_Email",
]

OPTIONAL_COLUMNS = ["Parent_Email", "ParentEmail", "Guardian_Email"]

# Assessment exam options
EXAM_OPTIONS = ["Internal 1", "Internal 2", "Internal 3"]

# Risk thresholds
DECISION_THRESHOLD_DEFAULT = 0.40  # Prioritizes recall
PROB_LOW_MAX = 0.30
PROB_HIGH_MIN = 0.65


@dataclass(frozen=True)
class SMTPConfig:
    host: str
    port: int
    sender_email: str
    app_password: str
    dry_run: bool


def get_smtp_config() -> SMTPConfig:
    """Load SMTP settings from Streamlit secrets, then environment variables, with safe defaults."""
    # Attempt loading from Streamlit secrets first
    secrets_smtp = {}
    try:
        if hasattr(st, "secrets") and "smtp" in st.secrets:
            secrets_smtp = dict(st.secrets["smtp"])
    except Exception:
        pass

    host = secrets_smtp.get("host") or os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(secrets_smtp.get("port") or os.environ.get("SMTP_PORT", 587))
    sender = secrets_smtp.get("sender_email") or os.environ.get("SENDER_EMAIL", "notifications@example.com")
    password = secrets_smtp.get("app_password") or os.environ.get("SMTP_APP_PASSWORD", "")

    # Default dry_run to True for safety
    dry_run_val = secrets_smtp.get("dry_run")
    if dry_run_val is None:
        dry_run_env = os.environ.get("SMTP_DRY_RUN", "true").lower()
        dry_run = dry_run_env in ("true", "1", "yes")
    else:
        dry_run = bool(dry_run_val)

    return SMTPConfig(
        host=host,
        port=port,
        sender_email=sender,
        app_password=password,
        dry_run=dry_run,
    )


def compute_risk_tier(probability: float, persistence_count: int) -> str:
    """Combines model probability and longitudinal persistence into a standardized risk tier."""
    if persistence_count <= 0 or probability < PROB_LOW_MAX:
        return "LOW RISK"
    elif persistence_count == 1:
        return "RISKY" if probability < PROB_HIGH_MIN else "HIGH RISK"
    elif persistence_count == 2:
        return "HIGH RISK"
    else:
        return "DROPOUT RISK"
