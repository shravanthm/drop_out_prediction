"""Tests for CSV schema and data range validation."""

import pandas as pd

from src.data import validate_student_dataset


def test_validation_clean_data():
    df = pd.DataFrame(
        [
            {
                "Student_ID": "1001",
                "Student_Name": "Aarav Sharma",
                "Email": "aarav@student.example.com",
                "Mentor_Name": "Prof. Manjunath",
                "Mentor_Email": "mentor.manjunath@example.com",
                "Grade_Math": 75,
                "Grade_English": 80,
                "Grade_Science": 82,
                "Sports": 1,
                "Extra_Courses": 2,
                "Certificates": 1,
                "Study_Hours": 3.5,
                "Extra_Curriculum": 1,
                "Internet_Access": 1,
                "Attendance_Percent": 88,
            }
        ]
    )
    valid_df, report = validate_student_dataset(df)
    assert report.is_valid is True
    assert len(valid_df) == 1
    assert report.invalid_rows_count == 0


def test_validation_missing_required_column():
    df = pd.DataFrame([{"Student_ID": "1001", "Student_Name": "Aarav Sharma"}])
    valid_df, report = validate_student_dataset(df)
    assert report.is_valid is False
    assert len(report.missing_required_columns) > 0


def test_validation_out_of_range_and_invalid_email():
    df = pd.DataFrame(
        [
            {
                "Student_ID": "1002",
                "Student_Name": "Pooja Verma",
                "Email": "not-an-email",  # Invalid
                "Mentor_Name": "Prof. Manjunath",
                "Mentor_Email": "mentor@example.com",
                "Grade_Math": 150,  # Out of range (>100)
                "Grade_English": -10,  # Out of range (<0)
                "Grade_Science": 50,
                "Sports": 2,  # Binary flag must be 0 or 1
                "Extra_Courses": 0,
                "Certificates": 0,
                "Study_Hours": 2,
                "Extra_Curriculum": 0,
                "Internet_Access": 1,
                "Attendance_Percent": 105,  # Out of range
            }
        ]
    )
    valid_df, report = validate_student_dataset(df)
    assert report.is_valid is False
    assert report.invalid_rows_count == 1
    assert len(valid_df) == 0
    err_str = report.row_errors["Validation_Errors"].iloc[0]
    assert "Invalid Student Email" in err_str
    assert "Grade out of range" in err_str
    assert "Binary flag" in err_str


def test_validation_duplicate_student_id():
    df = pd.DataFrame(
        [
            {
                "Student_ID": "1001",
                "Student_Name": "Student One",
                "Email": "s1@example.com",
                "Mentor_Name": "Mentor A",
                "Mentor_Email": "m@example.com",
                "Grade_Math": 60,
                "Grade_English": 60,
                "Grade_Science": 60,
                "Sports": 0,
                "Extra_Courses": 0,
                "Certificates": 0,
                "Study_Hours": 2,
                "Extra_Curriculum": 0,
                "Internet_Access": 1,
                "Attendance_Percent": 75,
            },
            {
                "Student_ID": "1001",  # Duplicate ID
                "Student_Name": "Student Duplicate",
                "Email": "s2@example.com",
                "Mentor_Name": "Mentor A",
                "Mentor_Email": "m@example.com",
                "Grade_Math": 70,
                "Grade_English": 70,
                "Grade_Science": 70,
                "Sports": 0,
                "Extra_Courses": 0,
                "Certificates": 0,
                "Study_Hours": 2,
                "Extra_Curriculum": 0,
                "Internet_Access": 1,
                "Attendance_Percent": 80,
            },
        ]
    )
    valid_df, report = validate_student_dataset(df)
    assert report.is_valid is False
    assert "1001" in report.duplicate_ids
