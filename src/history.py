"""SQLite-backed persistence layer for student risk tracking, history, and audits.

Implements idempotent assessment storage, trend tracking across Internals 1-3,
multi-stakeholder notification logging, intervention outcomes, and automated CSV migration.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import DEFAULT_DB_PATH, compute_risk_tier


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Initialize database tables with appropriate constraints and indices."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                name TEXT NOT NULL,
                role TEXT NOT NULL, -- admin, mentor
                email TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                student_name TEXT NOT NULL,
                email TEXT NOT NULL,
                mentor_name TEXT,
                mentor_email TEXT,
                parent_email TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                internal_name TEXT NOT NULL,
                math REAL,
                english REAL,
                science REAL,
                attendance REAL,
                study_hours REAL,
                risk_probability REAL NOT NULL,
                risk_score REAL NOT NULL,
                risk_flag INTEGER NOT NULL,
                risk_band TEXT NOT NULL,
                top_factors TEXT,
                assessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(student_id, internal_name),
                FOREIGN KEY(student_id) REFERENCES students(student_id)
            );

            CREATE TABLE IF NOT EXISTS risk_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                internal_name TEXT NOT NULL,
                risk_tier TEXT NOT NULL,
                persistence_count INTEGER NOT NULL,
                previous_probability REAL,
                delta_probability REAL,
                trend TEXT NOT NULL,
                flagged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(student_id, internal_name),
                FOREIGN KEY(student_id) REFERENCES students(student_id)
            );

            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                internal_name TEXT NOT NULL,
                recipient_type TEXT NOT NULL, -- mentor, student, parent
                recipient_email TEXT NOT NULL,
                subject TEXT NOT NULL,
                status TEXT NOT NULL, -- sent, dry_run, failed
                error_message TEXT,
                sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(student_id) REFERENCES students(student_id)
            );

            CREATE TABLE IF NOT EXISTS interventions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                mentor_name TEXT NOT NULL,
                intervention_type TEXT NOT NULL, -- counseling, remedial_class, parent_call
                notes TEXT,
                outcome TEXT, -- improved, unchanged, ongoing
                recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(student_id) REFERENCES students(student_id)
            );

            CREATE INDEX IF NOT EXISTS idx_assessments_student ON assessments(student_id);
            CREATE INDEX IF NOT EXISTS idx_risk_events_student ON risk_events(student_id);
            """
        )
        conn.commit()


def migrate_legacy_csv_if_needed(csv_path: Path, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Migrates historical student counts from legacy risk_history.csv into SQLite."""
    if not csv_path.exists():
        return 0

    init_db(db_path)
    migrated_count = 0

    try:
        df = pd.read_csv(csv_path, dtype={"Student_ID": str})
        if "Student_ID" not in df.columns:
            return 0

        with get_connection(db_path) as conn:
            cursor = conn.cursor()
            for _, row in df.iterrows():
                sid = str(row["Student_ID"]).strip()
                sname = str(row.get("Student_Name", "")).strip()
                count = int(row.get("Risk_Count", 1))
                last_level = str(row.get("Last_Risk_Level", "RISKY"))
                last_date = str(row.get("Last_Detected_Date", datetime.now().strftime("%Y-%m-%d")))

                # Upsert student
                cursor.execute(
                    """
                    INSERT INTO students (student_id, student_name, email)
                    VALUES (?, ?, ?)
                    ON CONFLICT(student_id) DO UPDATE SET student_name=excluded.student_name;
                    """,
                    (sid, sname, f"{sid.lower()}@student.example.com"),
                )

                # Insert legacy risk event mapped to Internal 1
                cursor.execute(
                    """
                    INSERT INTO risk_events (student_id, internal_name, risk_tier, persistence_count, trend, flagged_at)
                    VALUES (?, 'Internal 1 (Legacy)', ?, ?, 'Baseline', ?)
                    ON CONFLICT(student_id, internal_name) DO NOTHING;
                    """,
                    (sid, last_level, count, last_date),
                )
                migrated_count += 1
            conn.commit()
    except Exception as e:
        print(f"Warning during legacy CSV migration: {e}")

    return migrated_count


def save_student_batch(df: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Inserts or updates student demographic and contact information."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        for _, row in df.iterrows():
            cursor.execute(
                """
                INSERT INTO students (student_id, student_name, email, mentor_name, mentor_email, parent_email)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    student_name=excluded.student_name,
                    email=excluded.email,
                    mentor_name=excluded.mentor_name,
                    mentor_email=excluded.mentor_email,
                    parent_email=coalesce(excluded.parent_email, students.parent_email);
                """,
                (
                    str(row["Student_ID"]).strip(),
                    str(row["Student_Name"]).strip(),
                    str(row["Email"]).strip(),
                    str(row.get("Mentor_Name", "")).strip(),
                    str(row.get("Mentor_Email", "")).strip(),
                    str(row.get("Parent_Email", "")).strip() if pd.notna(row.get("Parent_Email")) else None,
                ),
            )
        conn.commit()


def record_assessment_run(
    df_predicted: pd.DataFrame,
    internal_name: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Idempotently records assessment predictions and updates longitudinal risk state.

    Guarantees:
    - Re-submitting the same batch does not inflate persistence counts or duplicate events.
    - Accurately tracks progression/trend against prior exam cycles.
    """
    init_db(db_path)
    save_student_batch(df_predicted, db_path)

    results = []

    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        for _, row in df_predicted.iterrows():
            sid = str(row["Student_ID"]).strip()
            prob = float(row["risk_probability"])
            score = float(row["risk_score"])
            flag = int(row["risk_flag"])
            band = str(row["risk_band"])
            factors = row.get("top_factors", [])
            factors_str = json.dumps(factors) if isinstance(factors, list) else str(factors)

            # 1. Upsert assessment record
            cursor.execute(
                """
                INSERT INTO assessments (
                    student_id, internal_name, math, english, science, attendance, study_hours,
                    risk_probability, risk_score, risk_flag, risk_band, top_factors
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id, internal_name) DO UPDATE SET
                    math=excluded.math,
                    english=excluded.english,
                    science=excluded.science,
                    attendance=excluded.attendance,
                    study_hours=excluded.study_hours,
                    risk_probability=excluded.risk_probability,
                    risk_score=excluded.risk_score,
                    risk_flag=excluded.risk_flag,
                    risk_band=excluded.risk_band,
                    top_factors=excluded.top_factors,
                    assessed_at=CURRENT_TIMESTAMP;
                """,
                (
                    sid,
                    internal_name,
                    float(row.get("Grade_Math", 0)),
                    float(row.get("Grade_English", 0)),
                    float(row.get("Grade_Science", 0)),
                    float(row.get("Attendance_Percent", 0)),
                    float(row.get("Study_Hours", 0)),
                    prob,
                    score,
                    flag,
                    band,
                    factors_str,
                ),
            )

            # 2. Compute longitudinal persistence: how many distinct assessments has student flagged?
            cursor.execute(
                """
                SELECT COUNT(DISTINCT internal_name) as flag_count
                FROM assessments
                WHERE student_id = ? AND risk_flag = 1;
                """,
                (sid,),
            )
            count_res = cursor.fetchone()
            persistence_count = int(count_res["flag_count"]) if count_res else flag

            # 3. Retrieve prior assessment to calculate trend
            cursor.execute(
                """
                SELECT risk_probability, internal_name
                FROM assessments
                WHERE student_id = ? AND internal_name != ?
                ORDER BY assessed_at DESC LIMIT 1;
                """,
                (sid, internal_name),
            )
            prev_assessment = cursor.fetchone()

            if prev_assessment:
                prev_prob = float(prev_assessment["risk_probability"])
                delta = prob - prev_prob
                if delta > 0.05:
                    trend = "Worsening"
                elif delta < -0.05:
                    trend = "Improving"
                else:
                    trend = "Stable"
            else:
                prev_prob = None
                delta = 0.0
                trend = "Baseline"

            risk_tier = compute_risk_tier(prob, persistence_count)

            # 4. Upsert risk event
            cursor.execute(
                """
                INSERT INTO risk_events (
                    student_id, internal_name, risk_tier, persistence_count,
                    previous_probability, delta_probability, trend
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id, internal_name) DO UPDATE SET
                    risk_tier=excluded.risk_tier,
                    persistence_count=excluded.persistence_count,
                    previous_probability=excluded.previous_probability,
                    delta_probability=excluded.delta_probability,
                    trend=excluded.trend,
                    flagged_at=CURRENT_TIMESTAMP;
                """,
                (sid, internal_name, risk_tier, persistence_count, prev_prob, delta, trend),
            )

            results.append(
                {
                    "Student_ID": sid,
                    "Persistence_Count": persistence_count,
                    "Risk_Tier": risk_tier,
                    "Trend": trend,
                    "Delta_Probability": round(delta, 4),
                }
            )

        conn.commit()

    res_df = pd.DataFrame(results)
    return df_predicted.merge(res_df, on="Student_ID", how="left")


def log_notification(
    student_id: str,
    internal_name: str,
    recipient_type: str,
    recipient_email: str,
    subject: str,
    status: str,
    error_message: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Audit log for all dispatched email notifications."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO notifications (
                student_id, internal_name, recipient_type, recipient_email, subject, status, error_message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (student_id, internal_name, recipient_type, recipient_email, subject, status, error_message),
        )
        conn.commit()


def record_intervention(
    student_id: str,
    mentor_name: str,
    intervention_type: str,
    notes: str,
    outcome: str = "ongoing",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Record a mentor intervention / counseling follow-up."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO interventions (student_id, mentor_name, intervention_type, notes, outcome)
            VALUES (?, ?, ?, ?, ?);
            """,
            (student_id, mentor_name, intervention_type, notes, outcome),
        )
        conn.commit()


def get_student_trend_history(student_id: str, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Fetches chronological exam history for a student."""
    with get_connection(db_path) as conn:
        query = """
            SELECT a.internal_name, a.risk_probability, a.risk_score, a.risk_flag,
                   r.risk_tier, r.trend, a.attendance, a.math, a.english, a.science, a.assessed_at
            FROM assessments a
            LEFT JOIN risk_events r ON a.student_id = r.student_id AND a.internal_name = r.internal_name
            WHERE a.student_id = ?
            ORDER BY a.assessed_at ASC;
        """
        return pd.read_sql_query(query, conn, params=(student_id,))


def get_all_interventions(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Fetches all mentor intervention records."""
    with get_connection(db_path) as conn:
        query = """
            SELECT i.id, i.student_id, s.student_name, i.mentor_name,
                   i.intervention_type, i.notes, i.outcome, i.recorded_at
            FROM interventions i
            LEFT JOIN students s ON i.student_id = s.student_id
            ORDER BY i.recorded_at DESC;
        """
        return pd.read_sql_query(query, conn)


def get_notification_audit_log(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Fetches notification dispatch audit history."""
    with get_connection(db_path) as conn:
        query = """
            SELECT n.id, n.student_id, s.student_name, n.internal_name,
                   n.recipient_type, n.recipient_email, n.subject, n.status, n.error_message, n.sent_at
            FROM notifications n
            LEFT JOIN students s ON n.student_id = s.student_id
            ORDER BY n.sent_at DESC;
        """
        return pd.read_sql_query(query, conn)


def hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000).hex()


def create_user(
    username: str,
    password: str,
    name: str,
    role: str = "mentor",
    email: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[bool, str]:
    """Registers a new user in the database with hashed password."""
    init_db(db_path)
    clean_user = username.strip().lower()
    if not clean_user or not password:
        return False, "Username and password cannot be empty."

    salt = secrets.token_hex(16)
    pw_hash = hash_password(password, salt)

    try:
        with get_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO users (username, password_hash, salt, name, role, email)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (clean_user, pw_hash, salt, name.strip(), role.lower(), email.strip()),
            )
            conn.commit()
            return True, "User registered successfully."
    except sqlite3.IntegrityError:
        return False, f"Username '{clean_user}' is already taken."
    except Exception as e:
        return False, f"Registration error: {e}"


def verify_user(
    username: str,
    password: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, str] | None:
    """Verifies credentials against stored password hash."""
    init_db(db_path)
    clean_user = username.strip().lower()
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT username, password_hash, salt, name, role, email FROM users WHERE username = ?;",
            (clean_user,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        computed_hash = hash_password(password, row["salt"])
        if secrets.compare_digest(computed_hash, row["password_hash"]):
            return {
                "username": row["username"],
                "name": row["name"],
                "role": row["role"],
                "email": row["email"] or "",
            }
        return None


def get_user_count(db_path: Path = DEFAULT_DB_PATH) -> int:
    """Returns the total number of registered users."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as cnt FROM users;")
        res = cursor.fetchone()
        return int(res["cnt"]) if res else 0
