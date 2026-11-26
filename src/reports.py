"""Modern PDF & ZIP report generator using fpdf2 with Unicode typography."""

from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from typing import Any

from fpdf import FPDF

from src.config import FONTS_DIR


def sanitize_filename(name: str) -> str:
    """Sanitize strings for safe cross-platform filesystem and ZIP naming."""
    clean = re.sub(r"[^\w\d\-]+", "_", str(name).strip()).strip("_")
    return clean or "report"


def create_unicode_pdf_instance() -> FPDF:
    """Instantiate FPDF2 and load DejaVuSans Unicode font."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)

    reg_font = FONTS_DIR / "DejaVuSans.ttf"
    bold_font = FONTS_DIR / "DejaVuSans-Bold.ttf"

    if reg_font.exists():
        pdf.add_font("DejaVu", "", str(reg_font))
        if bold_font.exists():
            pdf.add_font("DejaVu", "B", str(bold_font))
        else:
            pdf.add_font("DejaVu", "B", str(reg_font))
        pdf.set_font("DejaVu", size=10)
    else:
        # Fallback to standard core font if custom font missing
        pdf.set_font("Helvetica", size=10)

    return pdf


def get_font_family(pdf: FPDF) -> str:
    return "DejaVu" if "dejavu" in pdf.fonts else "Helvetica"


def generate_student_risk_pdf(
    student_data: dict[str, Any],
    internal_name: str,
    cohort_benchmarks: dict[str, float] | None = None,
) -> bytes:
    """Generates an individual student risk report as PDF bytes using fpdf2."""
    if cohort_benchmarks is None:
        cohort_benchmarks = {
            "Attendance_Percent": 75.0,
            "Grade_Math": 55.0,
            "Grade_English": 55.0,
            "Grade_Science": 55.0,
            "Study_Hours": 2.5,
        }

    pdf = create_unicode_pdf_instance()
    font = get_font_family(pdf)
    pdf.add_page()

    # Brand Header Banner
    pdf.set_fill_color(240, 244, 248)
    pdf.rect(0, 0, 210, 32, "F")

    pdf.set_xy(15, 8)
    pdf.set_font(font, "B", 15)
    pdf.set_text_color(24, 43, 73)
    pdf.cell(0, 8, "ACADEMIC EARLY-WARNING & SUPPORT REPORT", ln=True)

    pdf.set_font(font, "", 9)
    pdf.set_text_color(100, 116, 139)
    gen_time = datetime.now().strftime("%d %b %Y, %H:%M")
    pdf.cell(0, 5, f"Evaluation Cycle: {internal_name}  •  Report Generated: {gen_time}", ln=True)
    pdf.ln(8)

    # 1. Student & Mentor Summary
    pdf.set_font(font, "B", 11)
    pdf.set_text_color(30, 41, 59)
    pdf.cell(0, 7, "1. Student & Mentorship Profile", ln=True)
    pdf.set_draw_color(226, 232, 240)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    pdf.set_font(font, "", 9)
    pdf.set_text_color(51, 65, 85)

    sname = str(student_data.get("Student_Name", "Unknown"))
    sid = str(student_data.get("Student_ID", "N/A"))
    semail = str(student_data.get("Email", "N/A"))
    mname = str(student_data.get("Mentor_Name", "Not assigned"))
    memail = str(student_data.get("Mentor_Email", "N/A"))
    pemail = str(student_data.get("Parent_Email", "Not provided"))

    # Render Profile Table
    col_w1, col_w2 = 45, 135
    profile_rows = [
        ("Student Name:", sname),
        ("Student ID:", sid),
        ("Student Email:", semail),
        ("Faculty Mentor:", f"{mname} ({memail})"),
        ("Parent/Guardian Email:", pemail),
    ]

    for label, val in profile_rows:
        pdf.set_font(font, "B", 9)
        pdf.cell(col_w1, 6, label)
        pdf.set_font(font, "", 9)
        pdf.cell(col_w2, 6, str(val), ln=True)
    pdf.ln(4)

    # 2. Risk Assessment Findings
    pdf.set_font(font, "B", 11)
    pdf.cell(0, 7, "2. Machine Learning Risk Assessment", ln=True)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    prob = float(student_data.get("risk_probability", 0.0))
    tier = str(student_data.get("Risk_Tier", student_data.get("risk_band", "High Risk"))).upper()
    persistence = int(student_data.get("Persistence_Count", 1))
    trend = str(student_data.get("Trend", "Baseline"))

    # Highlight box for Risk Tier
    if "DROPOUT" in tier or "HIGH" in tier:
        pdf.set_fill_color(254, 242, 242)
        pdf.set_draw_color(248, 113, 113)
        pdf.set_text_color(185, 28, 28)
    else:
        pdf.set_fill_color(254, 243, 199)
        pdf.set_draw_color(251, 191, 36)
        pdf.set_text_color(180, 83, 9)

    pdf.rect(15, pdf.get_y(), 180, 18, "DF")
    pdf.set_xy(18, pdf.get_y() + 2)
    pdf.set_font(font, "B", 11)
    pdf.cell(70, 7, f"Risk Classification: {tier}")
    pdf.set_font(font, "", 9)
    pdf.cell(55, 7, f"Calibrated Probability: {prob * 100:.1f}%")
    pdf.cell(50, 7, f"Trend: {trend} (Flag #{persistence})", ln=True)
    pdf.set_xy(15, pdf.get_y() + 9)
    pdf.set_text_color(51, 65, 85)
    pdf.ln(4)

    # 3. Academic & Behavioral Breakdown vs Cohort Benchmark
    pdf.set_font(font, "B", 11)
    pdf.cell(0, 7, "3. Academic & Behavioral Indicators vs. Cohort", ln=True)
    pdf.set_draw_color(226, 232, 240)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    # Metric Table Headers
    pdf.set_fill_color(241, 245, 249)
    pdf.set_font(font, "B", 9)
    pdf.cell(60, 6, "Metric / Subject", border=1, fill=True)
    pdf.cell(40, 6, "Student Value", border=1, fill=True, align="C")
    pdf.cell(40, 6, "Cohort Benchmark", border=1, fill=True, align="C")
    pdf.cell(40, 6, "Status", border=1, fill=True, align="C", ln=True)

    metrics = [
        (
            "Attendance",
            f"{float(student_data.get('Attendance_Percent', 0)):.1f}%",
            "75.0%",
            float(student_data.get("Attendance_Percent", 0)) < 60,
        ),
        (
            "Mathematics Grade",
            f"{float(student_data.get('Grade_Math', 0)):.1f}",
            "55.0",
            float(student_data.get("Grade_Math", 0)) < 50,
        ),
        (
            "Science Grade",
            f"{float(student_data.get('Grade_Science', 0)):.1f}",
            "55.0",
            float(student_data.get("Grade_Science", 0)) < 50,
        ),
        (
            "English Grade",
            f"{float(student_data.get('Grade_English', 0)):.1f}",
            "55.0",
            float(student_data.get("Grade_English", 0)) < 50,
        ),
        (
            "Daily Study Hours",
            f"{float(student_data.get('Study_Hours', 0)):.1f} hrs",
            "2.5 hrs",
            float(student_data.get("Study_Hours", 0)) < 2.0,
        ),
    ]

    pdf.set_font(font, "", 9)
    for m_label, s_val, c_val, is_concern in metrics:
        pdf.cell(60, 6, m_label, border=1)
        pdf.cell(40, 6, s_val, border=1, align="C")
        pdf.cell(40, 6, c_val, border=1, align="C")
        if is_concern:
            pdf.set_text_color(220, 38, 38)
            pdf.cell(40, 6, "Needs Support", border=1, align="C", ln=True)
            pdf.set_text_color(51, 65, 85)
        else:
            pdf.set_text_color(22, 101, 52)
            pdf.cell(40, 6, "On Track", border=1, align="C", ln=True)
            pdf.set_text_color(51, 65, 85)
    pdf.ln(4)

    # 4. Primary Contributing Factors
    pdf.set_font(font, "B", 11)
    pdf.cell(0, 7, "4. Primary Model Contributing Factors", ln=True)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    factors = student_data.get("top_factors", [])
    if isinstance(factors, str):
        try:
            import json

            factors = json.loads(factors)
        except Exception:
            factors = [factors]

    pdf.set_font(font, "", 9)
    if factors:
        for idx, f in enumerate(factors[:3], start=1):
            pdf.cell(8, 6, f"{idx}.")
            pdf.multi_cell(172, 6, str(f))
    else:
        pdf.cell(0, 6, "No acute risk factors detected; ongoing periodic monitoring recommended.", ln=True)
    pdf.ln(4)

    # 5. Recommended Action Checklist
    pdf.set_font(font, "B", 11)
    pdf.cell(0, 7, "5. Recommended Intervention Checklist", ln=True)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(3)

    pdf.set_font(font, "", 9)
    checklist = [
        "[  ] Schedule 1-on-1 counseling session with faculty mentor within 7 days.",
        "[  ] Review attendance record and set up weekly monitoring.",
        "[  ] Enroll in department tutorial / peer-assisted learning sessions.",
        "[  ] Follow up with parents/guardians if persistence reaches Level 2 (High Risk).",
    ]
    for item in checklist:
        pdf.cell(0, 5.5, item, ln=True)

    # Footer note
    pdf.ln(6)
    pdf.set_font(font, "", 8)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(
        0,
        5,
        "Confidential Academic Document • Intended solely for academic counselors and designated mentors.",
        align="C",
    )

    # Return PDF bytes using modern fpdf2 API
    return bytes(pdf.output())


def build_bulk_reports_zip(
    reports_data: list[tuple[str, str, bytes]],
) -> bytes:
    """Builds an in-memory ZIP archive from a list of (student_id, filename, pdf_bytes)."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sid, fname, pdf_bytes in reports_data:
            clean_name = sanitize_filename(fname)
            if not clean_name.endswith(".pdf"):
                clean_name += ".pdf"
            zf.writestr(clean_name, pdf_bytes)

    zip_buffer.seek(0)
    return zip_buffer.getvalue()
