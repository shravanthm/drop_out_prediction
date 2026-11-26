"""Email notification dispatcher.

Provides Jinja2 templating, multipart MIME rendering (UTF-8), direct Reply-To
routing to mentors, safe dry-run previewing (default ON), rate limiting,
exponential backoff retries, and SQLite audit logging.
"""

from __future__ import annotations

import logging
import smtplib
import time
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.config import TEMPLATES_DIR, SMTPConfig
from src.history import log_notification

logger = logging.getLogger(__name__)

# Initialize Jinja2 environment
jinja_env = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)


def render_email_content(
    template_prefix: str,
    context: dict[str, Any],
) -> tuple[str, str]:
    """Renders both HTML and plain-text templates for a notification."""
    html_tmpl = jinja_env.get_template(f"{template_prefix}_email.html")
    txt_tmpl = jinja_env.get_template(f"{template_prefix}_email.txt")

    html_body = html_tmpl.render(**context)
    txt_body = txt_tmpl.render(**context)
    return txt_body, html_body


def prepare_notification_payloads(
    student_record: dict[str, Any],
    internal_name: str,
    follow_up_days: int = 7,
) -> list[dict[str, Any]]:
    """Builds email payloads for student, mentor, and parent according to privacy guidelines."""
    sname = student_record.get("Student_Name", "Student")
    sid = str(student_record.get("Student_ID", ""))
    semail = student_record.get("Email")
    mname = student_record.get("Mentor_Name", "Faculty Mentor")
    memail = student_record.get("Mentor_Email")
    pemail = student_record.get("Parent_Email")

    top_factors = student_record.get("top_factors", [])
    if isinstance(top_factors, str):
        try:
            import json

            top_factors = json.loads(top_factors)
        except Exception:
            top_factors = [top_factors]

    follow_up_date = (datetime.now() + timedelta(days=follow_up_days)).strftime("%d %b %Y")

    payloads = []

    # 1. Mentor Email (Actionable briefing with key metrics)
    if memail:
        mentor_ctx = {
            "mentor_name": mname,
            "student_name": sname,
            "student_id": sid,
            "student_email": semail,
            "internal_name": internal_name,
            "risk_tier": student_record.get("Risk_Tier", student_record.get("risk_band", "High")),
            "persistence_count": student_record.get("Persistence_Count", 1),
            "trend": student_record.get("Trend", "Baseline"),
            "delta_prob": student_record.get("Delta_Probability"),
            "attendance": student_record.get("Attendance_Percent", student_record.get("attendance", 0)),
            "math": student_record.get("Grade_Math", student_record.get("math", 0)),
            "english": student_record.get("Grade_English", student_record.get("english", 0)),
            "science": student_record.get("Grade_Science", student_record.get("science", 0)),
            "top_factors": top_factors,
            "follow_up_date": follow_up_date,
        }
        txt_body, html_body = render_email_content("mentor", mentor_ctx)
        payloads.append(
            {
                "recipient_type": "mentor",
                "recipient_email": memail,
                "recipient_name": mname,
                "subject": f"Academic Mentorship Advisory: {sname} ({sid})",
                "text_body": txt_body,
                "html_body": html_body,
                "reply_to": None,
                "student_id": sid,
            }
        )

    # 2. Student Email (Supportive, sets Reply-To to mentor)
    if semail:
        student_ctx = {
            "student_name": sname,
            "student_id": sid,
            "internal_name": internal_name,
            "mentor_name": mname,
            "mentor_email": memail,
            "top_factors": top_factors,
        }
        txt_body, html_body = render_email_content("student", student_ctx)
        payloads.append(
            {
                "recipient_type": "student",
                "recipient_email": semail,
                "recipient_name": sname,
                "subject": f"Academic Support & Mentorship Check-In - {internal_name}",
                "text_body": txt_body,
                "html_body": html_body,
                "reply_to": memail,  # Reply goes directly to mentor!
                "student_id": sid,
            }
        )

    # 3. Parent Email (Minimal, empathetic, contact only - NO raw scores / full records)
    if pemail and str(pemail).strip():
        parent_ctx = {
            "student_name": sname,
            "internal_name": internal_name,
            "mentor_name": mname,
            "mentor_email": memail,
            "top_factors": top_factors,
        }
        txt_body, html_body = render_email_content("parent", parent_ctx)
        payloads.append(
            {
                "recipient_type": "parent",
                "recipient_email": pemail,
                "recipient_name": f"Parent of {sname}",
                "subject": f"Student Academic Progress Advisory: {sname}",
                "text_body": txt_body,
                "html_body": html_body,
                "reply_to": memail,
                "student_id": sid,
            }
        )

    return payloads


def send_email_with_backoff(
    payload: dict[str, Any],
    smtp_config: SMTPConfig,
    internal_name: str,
    max_retries: int = 3,
    db_path: Any = None,
) -> tuple[bool, str]:
    """Dispatches a single multipart email with retry/backoff and dry-run safety."""
    sid = payload["student_id"]
    rtype = payload["recipient_type"]
    to_addr = payload["recipient_email"]
    subject = payload["subject"]
    from src.config import DEFAULT_DB_PATH

    actual_db_path = db_path if db_path is not None else DEFAULT_DB_PATH

    # DRY-RUN MODE: Simulate send without opening SMTP connection
    if smtp_config.dry_run:
        log_notification(
            student_id=sid,
            internal_name=internal_name,
            recipient_type=rtype,
            recipient_email=to_addr,
            subject=subject,
            status="dry_run",
            error_message="Simulated dispatch in dry-run mode",
            db_path=actual_db_path,
        )
        return True, "Dry-run dispatch successful (no actual email sent)"

    if not smtp_config.app_password:
        err = "SMTP_APP_PASSWORD is not configured. Enable dry-run or set credentials."
        log_notification(
            student_id=sid,
            internal_name=internal_name,
            recipient_type=rtype,
            recipient_email=to_addr,
            subject=subject,
            status="failed",
            error_message=err,
            db_path=actual_db_path,
        )
        return False, err

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = smtp_config.sender_email
    msg["To"] = to_addr
    if payload.get("reply_to"):
        msg["Reply-To"] = payload["reply_to"]

    part_text = MIMEText(payload["text_body"], "plain", "utf-8")
    part_html = MIMEText(payload["html_body"], "html", "utf-8")
    msg.attach(part_text)
    msg.attach(part_html)

    # Exponential backoff retry loop
    delay = 1.0
    last_error = ""

    for attempt in range(1, max_retries + 1):
        try:
            with smtplib.SMTP(smtp_config.host, smtp_config.port, timeout=15) as server:
                server.starttls()
                server.login(smtp_config.sender_email, smtp_config.app_password)
                server.send_message(msg)

            log_notification(
                student_id=sid,
                internal_name=internal_name,
                recipient_type=rtype,
                recipient_email=to_addr,
                subject=subject,
                status="sent",
                db_path=actual_db_path,
            )
            return True, "Sent successfully"
        except Exception as e:
            last_error = str(e)
            logger.warning(f"SMTP dispatch attempt {attempt} failed for {to_addr}: {e}")
            if attempt < max_retries:
                time.sleep(delay)
                delay *= 2.0

    log_notification(
        student_id=sid,
        internal_name=internal_name,
        recipient_type=rtype,
        recipient_email=to_addr,
        subject=subject,
        status="failed",
        error_message=last_error,
        db_path=actual_db_path,
    )
    return False, f"Failed after {max_retries} attempts: {last_error}"


def dispatch_batch_notifications(
    payloads: list[dict[str, Any]],
    smtp_config: SMTPConfig,
    internal_name: str,
    rate_limit_delay: float = 0.2,
    db_path: Any = None,
) -> dict[str, Any]:
    """Dispatches a list of email payloads with rate limiting and returns summary."""
    success_count = 0
    failure_count = 0
    results = []

    for payload in payloads:
        ok, msg = send_email_with_backoff(payload, smtp_config, internal_name, db_path=db_path)
        if ok:
            success_count += 1
        else:
            failure_count += 1

        results.append(
            {
                "student_id": payload["student_id"],
                "recipient_type": payload["recipient_type"],
                "recipient_email": payload["recipient_email"],
                "success": ok,
                "message": msg,
            }
        )

        if not smtp_config.dry_run and rate_limit_delay > 0:
            time.sleep(rate_limit_delay)

    return {
        "total": len(payloads),
        "success_count": success_count,
        "failure_count": failure_count,
        "dry_run": smtp_config.dry_run,
        "results": results,
    }
