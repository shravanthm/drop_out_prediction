"""Tests for email rendering, privacy filters, and dry-run dispatch."""

from pathlib import Path

from src.config import SMTPConfig
from src.emailer import dispatch_batch_notifications, prepare_notification_payloads, render_email_content
from src.history import init_db


def test_email_template_rendering():
    context = {
        "student_name": "Aarav Sharma",
        "student_id": "1001",
        "internal_name": "Internal 1",
        "mentor_name": "Prof. Manjunath",
        "mentor_email": "manjunath@example.com",
        "top_factors": ["Low attendance (52%)", "Mathematics score below benchmark"],
    }

    txt_body, html_body = render_email_content("student", context)
    assert "Aarav Sharma" in txt_body
    assert "Aarav Sharma" in html_body
    assert "Low attendance (52%)" in html_body
    assert "non-cooperation" not in html_body.lower()
    assert "unacceptable responses" not in html_body.lower()


def test_parent_email_privacy():
    """Verify that parent email does NOT contain raw risk score or full table."""
    student_record = {
        "Student_ID": "1001",
        "Student_Name": "Devika Nair",
        "Email": "devika@example.com",
        "Mentor_Name": "Prof. Manjunath",
        "Mentor_Email": "manjunath@example.com",
        "Parent_Email": "parent.devika@example.com",
        "risk_probability": 0.88,
        "risk_score": -32.5,
        "Risk_Tier": "HIGH RISK",
        "top_factors": ["Low attendance (48%)"],
    }

    payloads = prepare_notification_payloads(student_record, "Internal 2")
    parent_payload = next(p for p in payloads if p["recipient_type"] == "parent")

    # Parent email MUST NOT contain raw score or model probability
    assert "-32.5" not in parent_payload["html_body"]
    assert "0.88" not in parent_payload["html_body"]
    assert "Devika Nair" in parent_payload["html_body"]
    assert "Prof. Manjunath" in parent_payload["html_body"]


def test_emailer_dry_run_dispatch(tmp_path: Path):
    db_file = tmp_path / "test_email_audit.db"
    init_db(db_file)

    dry_cfg = SMTPConfig(
        host="smtp.gmail.com",
        port=587,
        sender_email="test@example.com",
        app_password="",
        dry_run=True,
    )

    sample_payload = {
        "student_id": "1001",
        "recipient_type": "student",
        "recipient_email": "student@example.com",
        "recipient_name": "Student",
        "subject": "Test Subject",
        "text_body": "Test Body",
        "html_body": "<p>Test Body</p>",
    }

    summary = dispatch_batch_notifications([sample_payload], dry_cfg, "Internal 1", db_path=db_file)
    assert summary["success_count"] == 1
    assert summary["failure_count"] == 0
    assert summary["dry_run"] is True
