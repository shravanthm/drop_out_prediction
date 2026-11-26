"""Tests for SQLite history idempotence and trend calculations."""

from pathlib import Path

import pandas as pd

from src.history import get_student_trend_history, init_db, record_assessment_run


def test_idempotent_recording(tmp_path: Path):
    db_file = tmp_path / "test_history.db"
    init_db(db_file)

    test_data = pd.DataFrame(
        [
            {
                "Student_ID": "TEST-101",
                "Student_Name": "Rohan Deshmukh",
                "Email": "rohan@example.com",
                "Mentor_Name": "Prof. Rao",
                "Mentor_Email": "rao@example.com",
                "risk_probability": 0.60,
                "risk_score": -45.0,
                "risk_flag": 1,
                "risk_band": "Medium",
                "top_factors": ["Low attendance"],
                "Attendance_Percent": 55,
                "Grade_Math": 40,
                "Grade_English": 45,
                "Grade_Science": 48,
                "Study_Hours": 1.5,
            }
        ]
    )

    # First run for Internal 1
    run1 = record_assessment_run(test_data, "Internal 1", db_path=db_file)
    assert run1["Persistence_Count"].iloc[0] == 1
    assert run1["Risk_Tier"].iloc[0] == "RISKY"

    # Repeated identical click/run for Internal 1 (MUST NOT INCREMENT COUNT)
    run2 = record_assessment_run(test_data, "Internal 1", db_path=db_file)
    assert run2["Persistence_Count"].iloc[0] == 1
    assert run2["Risk_Tier"].iloc[0] == "RISKY"

    # Run for Internal 2: student flagged again
    test_data_int2 = test_data.copy()
    test_data_int2["risk_probability"] = 0.72  # Worsening trend
    run3 = record_assessment_run(test_data_int2, "Internal 2", db_path=db_file)
    assert run3["Persistence_Count"].iloc[0] == 2
    assert run3["Risk_Tier"].iloc[0] == "HIGH RISK"
    assert run3["Trend"].iloc[0] == "Worsening"

    # Check chronological history
    hist = get_student_trend_history("TEST-101", db_path=db_file)
    assert len(hist) == 2
    assert list(hist["internal_name"]) == ["Internal 1", "Internal 2"]
