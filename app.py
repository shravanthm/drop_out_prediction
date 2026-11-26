"""Student Dropout Risk Prediction & Academic Early-Warning Dashboard.

Primary Streamlit application featuring role-based access control, strict schema
validation, calibrated ML inference, human-in-the-loop review, dry-run email
dispatch, longitudinal SQLite history, interactive 'What-If' simulation, and analytics.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DECISION_THRESHOLD_DEFAULT,
    EXAM_OPTIONS,
    SMTPConfig,
    get_smtp_config,
)
from src.data import validate_student_dataset
from src.emailer import dispatch_batch_notifications, prepare_notification_payloads
from src.history import (
    create_user,
    get_all_interventions,
    get_notification_audit_log,
    get_user_count,
    init_db,
    migrate_legacy_csv_if_needed,
    record_assessment_run,
    record_intervention,
    verify_user,
)
from src.model import load_model, predict_risk
from src.reports import build_bulk_reports_zip, generate_student_risk_pdf

# Page configuration
st.set_page_config(
    page_title="Student Dropout Risk & Academic Early-Warning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize database and migrate legacy CSV if present
init_db()
legacy_csv = Path("risk_history.csv")
if legacy_csv.exists():
    migrate_legacy_csv_if_needed(legacy_csv)


# ==============================================================================
# 1. AUTHENTICATION & SESSION MANAGEMENT
# ==============================================================================
def check_authentication() -> dict[str, str] | None:
    """User authentication and registration layer backed by SQLite."""
    if "user" not in st.session_state:
        st.session_state["user"] = None

    if st.session_state["user"] is not None:
        return st.session_state["user"]

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.title("🎓 Academic Early-Warning System")
        user_count = get_user_count()

        if user_count == 0:
            st.info("👋 **Welcome!** No user accounts found. Create your administrator account to get started.")
            with st.form("first_time_register_form"):
                st.subheader("Create Initial Account")
                new_username = st.text_input("Username (e.g. rahul)").strip()
                new_name = st.text_input("Full Name (e.g. Rahul Poojary)").strip()
                new_email = st.text_input("Email (optional)").strip()
                new_role = st.selectbox("Role", ["admin", "mentor"], index=0)
                new_password = st.text_input("Password", type="password")
                confirm_password = st.text_input("Confirm Password", type="password")
                submit = st.form_submit_button("Create Account & Sign In", type="primary", use_container_width=True)

                if submit:
                    if not new_username or not new_password:
                        st.error("Username and password are required.")
                    elif new_password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = create_user(
                            new_username,
                            new_password,
                            new_name or new_username,
                            new_role,
                            new_email,
                        )
                        if ok:
                            st.session_state["user"] = {
                                "username": new_username.lower(),
                                "name": new_name or new_username,
                                "role": new_role.lower(),
                                "email": new_email,
                            }
                            st.success("Account created successfully!")
                            st.rerun()
                        else:
                            st.error(msg)
            return None

        # When accounts exist: provide Sign In and Register tabs
        tab_login, tab_register = st.tabs(["🔑 Sign In", "➕ Create New Account"])

        with tab_login:
            st.markdown("### Sign In to Dashboard")
            username = st.text_input("Username", key="login_user").strip()
            password = st.text_input("Password", type="password", key="login_pass")
            if st.button("Sign In", use_container_width=True, type="primary"):
                user_info = verify_user(username, password)
                if user_info:
                    st.session_state["user"] = user_info
                    st.success(f"Welcome back, {user_info['name']}!")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        with tab_register:
            st.markdown("### Register New Account")
            with st.form("register_form"):
                reg_username = st.text_input("Choose Username").strip()
                reg_name = st.text_input("Full Name").strip()
                reg_email = st.text_input("Email (optional)").strip()
                reg_role = st.selectbox("Account Role", ["mentor", "admin"], index=0)
                reg_password = st.text_input("Password", type="password")
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_submit = st.form_submit_button("Register Account", use_container_width=True)

                if reg_submit:
                    if not reg_username or not reg_password:
                        st.error("Username and password are required.")
                    elif reg_password != reg_confirm:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = create_user(
                            reg_username,
                            reg_password,
                            reg_name or reg_username,
                            reg_role,
                            reg_email,
                        )
                        if ok:
                            st.success(f"Account '{reg_username}' registered successfully! You can now switch to the 'Sign In' tab.")
                        else:
                            st.error(msg)
        return None


# ==============================================================================
# 2. MAIN APPLICATION WORKFLOW
# ==============================================================================
def main() -> None:
    user = check_authentication()
    if user is None:
        return

    # Sidebar: User profile & global controls
    with st.sidebar:
        st.markdown(f"### 👤 {user['name']}")
        st.caption(f"Role: **{user['role'].upper()}** | {user.get('email', '')}")
        if st.button("🚪 Sign Out", use_container_width=True):
            st.session_state["user"] = None
            st.rerun()

        st.markdown("---")
        st.markdown("#### ⚙️ Assessment Configuration")
        selected_internal = st.selectbox("Select Evaluation Cycle", EXAM_OPTIONS, index=0)
        decision_threshold = st.slider(
            "Classification Decision Threshold",
            min_value=0.20,
            max_value=0.80,
            value=DECISION_THRESHOLD_DEFAULT,
            step=0.05,
            help="Lower threshold increases Recall (prioritizes catching all at-risk students).",
        )

        st.markdown("---")
        st.markdown("#### ✉️ SMTP Dispatch Settings")
        smtp_cfg = get_smtp_config()
        dry_run_toggle = st.toggle("Dry-Run Mode (Safe Preview)", value=smtp_cfg.dry_run)
        active_smtp_config = SMTPConfig(
            host=smtp_cfg.host,
            port=smtp_cfg.port,
            sender_email=smtp_cfg.sender_email,
            app_password=smtp_cfg.app_password,
            dry_run=dry_run_toggle,
        )

        if dry_run_toggle:
            st.info("🟢 **Dry-Run Mode is Active**\nEmails will be safely logged and previewed without sending.")
        else:
            st.warning("⚠️ **Live Dispatch Active**\nEmails will be sent to real recipients via SMTP.")

    # Navigation Tabs
    tab_assessment, tab_whatif, tab_analytics, tab_interventions, tab_audit = st.tabs(
        [
            "📋 Assessment & Interventions",
            "🔮 What-If Simulator",
            "📊 Analytics Dashboard",
            "🤝 Mentor Follow-Ups",
            "📜 Notification Audit Log",
        ]
    )

    # Load machine learning model
    try:
        model_wrapper = load_model()
    except Exception as e:
        st.error(f"Failed to load ML model artifact: {e}")
        st.stop()

    # --------------------------------------------------------------------------
    # TAB 1: ASSESSMENT & INTERVENTION WORKFLOW
    # --------------------------------------------------------------------------
    with tab_assessment:
        st.title(f"🎓 Assessment Workflow: {selected_internal}")
        st.markdown(
            "Upload an internal examination CSV batch to run calibrated dropout predictions, "
            "review contributing factors, approve interventions, and dispatch supportive notifications."
        )

        # File upload
        uploaded_file = st.file_uploader(
            "Upload Examination Batch CSV",
            type=["csv"],
            help="File must contain Student_ID, Student_Name, Email, Mentor_Name, Mentor_Email, and the 10 academic features.",
        )

        # Allow loading sample data directly
        col_demo1, col_demo2, _ = st.columns([1, 1, 3])
        with col_demo1:
            use_sample_1 = st.button("📂 Load Sample Internal 1")
        with col_demo2:
            use_sample_2 = st.button("📂 Load Sample Internal 2")

        raw_df = None
        if uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file, dtype={"Student_ID": str})
        elif use_sample_1:
            raw_df = pd.read_csv("data/internal_1.csv", dtype={"Student_ID": str})
            st.info("Loaded sample dataset `data/internal_1.csv`")
        elif use_sample_2:
            raw_df = pd.read_csv("data/internal_2.csv", dtype={"Student_ID": str})
            st.info("Loaded sample dataset `data/internal_2.csv`")

        if raw_df is None:
            st.info("👆 Please upload a student dataset CSV or click one of the sample buttons above to begin.")
            return

        # STAGE 1: DATA VALIDATION
        valid_df, val_report = validate_student_dataset(raw_df)

        if not val_report.is_valid:
            if val_report.missing_required_columns:
                st.error(f"❌ Uploaded file is missing required columns: {val_report.missing_required_columns}")
                st.stop()
            else:
                st.warning(
                    f"⚠️ Found {val_report.invalid_rows_count} row(s) with validation errors out of {val_report.total_rows} total rows."
                )
                with st.expander("🔍 View Row-Level Validation Errors"):
                    st.dataframe(val_report.row_errors, use_container_width=True)
                st.info(f"Proceeding with {val_report.valid_rows_count} valid rows. (Invalid rows were not imputed).")
        else:
            st.success(f"✅ Data validated successfully: {val_report.total_rows} student records verified.")

        if valid_df.empty:
            st.error("No valid records found to evaluate.")
            st.stop()

        # Mentor filtering (Role-Based Access Control)
        if user["role"] == "mentor":
            mentor_keyword = user["name"].lower().replace("prof.", "").strip()
            mentor_filter = valid_df["Mentor_Name"].str.lower().str.contains(mentor_keyword, na=False)
            filtered_df = valid_df[mentor_filter].copy()
            st.info(f"Filtered for mentor **{user['name']}**: Showing {len(filtered_df)} mentee(s).")
        else:
            filtered_df = valid_df.copy()

        # STAGE 2: PREDICTION & LONGITUDINAL RECORDING
        predicted_df = predict_risk(filtered_df, model_wrapper, threshold=decision_threshold)
        tracked_df = record_assessment_run(predicted_df, selected_internal)

        # Overview KPI Metrics
        total_students = len(tracked_df)
        flagged_students = tracked_df[tracked_df["risk_flag"] == 1]
        high_risk_count = len(tracked_df[tracked_df["Risk_Tier"].isin(["HIGH RISK", "DROPOUT RISK"])])

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Evaluated Students", total_students)
        col_m2.metric(
            "Flagged for Support", len(flagged_students), f"{(len(flagged_students) / total_students) * 100:.1f}%"
        )
        col_m3.metric("Critical / High Risk", high_risk_count)
        col_m4.metric("Avg Cohort Attendance", f"{tracked_df['Attendance_Percent'].mean():.1f}%")

        # STAGE 3: HUMAN-IN-THE-LOOP APPROVAL
        st.markdown("---")
        st.subheader("👥 Step 1: Review & Approve Flagged Students")
        st.caption(
            "Human-in-the-loop: An admin or mentor must verify flagged students before reports or emails are issued."
        )

        if flagged_students.empty:
            st.info("🎉 No students were flagged for dropout risk in this assessment batch.")
            st.stop()

        display_cols = [
            "Student_ID",
            "Student_Name",
            "Risk_Tier",
            "Persistence_Count",
            "Trend",
            "risk_probability",
            "Attendance_Percent",
            "Grade_Math",
            "Grade_Science",
            "Grade_English",
            "top_factors",
        ]

        # Use st.data_editor with approval checkboxes
        approval_view = flagged_students.copy()
        approval_view["Approved_For_Intervention"] = True

        edited_df = st.data_editor(
            approval_view[
                [
                    "Approved_For_Intervention",
                    "Student_ID",
                    "Student_Name",
                    "Risk_Tier",
                    "Persistence_Count",
                    "Trend",
                    "risk_probability",
                    "Attendance_Percent",
                    "top_factors",
                ]
            ],
            disabled=[
                "Student_ID",
                "Student_Name",
                "Risk_Tier",
                "Persistence_Count",
                "Trend",
                "risk_probability",
                "Attendance_Percent",
                "top_factors",
            ],
            use_container_width=True,
            key="approval_editor",
        )

        approved_sids = edited_df[edited_df["Approved_For_Intervention"]]["Student_ID"].tolist()
        approved_records = flagged_students[flagged_students["Student_ID"].isin(approved_sids)].copy()

        st.markdown(f"**Approved Students**: {len(approved_records)} of {len(flagged_students)} flagged students.")

        # STAGE 4: GENERATE REPORTS (PDF & ZIP)
        st.markdown("---")
        st.subheader("📄 Step 2: Generate PDF Reports & In-Memory ZIP")

        col_rep1, col_rep2 = st.columns([2, 1])
        with col_rep1:
            st.markdown(
                "Generate confidential, Unicode-compliant individual PDF advisories for each approved student "
                "and bundle them into a single in-memory ZIP package."
            )

        if st.button("📦 Build PDF Reports & ZIP Bundle", type="secondary"):
            with st.spinner("Generating Unicode PDF advisories..."):
                reports_list = []
                for _, s_row in approved_records.iterrows():
                    pdf_bytes = generate_student_risk_pdf(s_row.to_dict(), selected_internal)
                    clean_name = f"{s_row['Student_ID']}_{s_row['Student_Name']}_Report.pdf"
                    reports_list.append((str(s_row["Student_ID"]), clean_name, pdf_bytes))

                zip_bytes = build_bulk_reports_zip(reports_list)
                st.session_state["current_zip_bytes"] = zip_bytes
                st.session_state["reports_count"] = len(reports_list)
                st.success(f"Generated {len(reports_list)} PDF report(s) bundled in ZIP.")

        if "current_zip_bytes" in st.session_state:
            st.download_button(
                label=f"⬇️ Download All {st.session_state['reports_count']} Reports (ZIP)",
                data=st.session_state["current_zip_bytes"],
                file_name=f"student_risk_reports_{selected_internal.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.zip",
                mime="application/zip",
                use_container_width=True,
            )

        # STAGE 5: PREVIEW NOTIFICATIONS
        st.markdown("---")
        st.subheader("✉️ Step 3: Multi-Party Notification Previews")
        st.caption("Review the exact content that will be dispatched to students, mentors, and parents.")

        # Select a student to preview
        preview_student_id = st.selectbox(
            "Select Student to Preview Emails",
            options=approved_records["Student_ID"].tolist(),
            format_func=lambda sid: (
                f"{sid} - {approved_records[approved_records['Student_ID'] == sid]['Student_Name'].values[0]}"
            ),
        )

        if preview_student_id:
            sample_student = approved_records[approved_records["Student_ID"] == preview_student_id].iloc[0].to_dict()
            sample_payloads = prepare_notification_payloads(sample_student, selected_internal)

            tab_p_stu, tab_p_men, tab_p_par = st.tabs(["Student Preview", "Mentor Preview", "Parent Preview"])

            for payload in sample_payloads:
                if payload["recipient_type"] == "student":
                    with tab_p_stu:
                        st.markdown(f"**To:** `{payload['recipient_email']}` | **Subject:** `{payload['subject']}`")
                        st.markdown(f"**Reply-To Header:** `{payload['reply_to']}` *(Direct to Mentor)*")
                        st.markdown("---")
                        st.components.v1.html(payload["html_body"], height=400, scrolling=True)
                elif payload["recipient_type"] == "mentor":
                    with tab_p_men:
                        st.markdown(f"**To:** `{payload['recipient_email']}` | **Subject:** `{payload['subject']}`")
                        st.markdown("---")
                        st.components.v1.html(payload["html_body"], height=450, scrolling=True)
                elif payload["recipient_type"] == "parent":
                    with tab_p_par:
                        st.markdown(f"**To:** `{payload['recipient_email']}` | **Subject:** `{payload['subject']}`")
                        st.caption("🔒 Notice: Contains no raw model scores or full academic records.")
                        st.markdown("---")
                        st.components.v1.html(payload["html_body"], height=400, scrolling=True)

        # STAGE 6: DISPATCH NOTIFICATIONS
        st.markdown("---")
        st.subheader("🚀 Step 4: Dispatch Notifications")

        total_pending_emails = len(approved_records) * 3  # student + mentor + parent
        st.markdown(
            f"Ready to dispatch notifications for **{len(approved_records)} approved students** "
            f"(up to **{total_pending_emails} emails** across mentors, students, and parents)."
        )

        if active_smtp_config.dry_run:
            st.info("ℹ️ Notifications will run in **Dry-Run Mode** (recorded to audit log without hitting SMTP).")
        else:
            st.warning("⚠️ **Live Email Mode**: Emails will be transmitted over SMTP.")

        if st.button("📤 Send / Simulate Batch Notifications", type="primary"):
            all_payloads = []
            for _, s_row in approved_records.iterrows():
                payloads = prepare_notification_payloads(s_row.to_dict(), selected_internal)
                all_payloads.extend(payloads)

            with st.spinner(f"Processing {len(all_payloads)} notifications..."):
                dispatch_summary = dispatch_batch_notifications(all_payloads, active_smtp_config, selected_internal)

            if dispatch_summary["success_count"] > 0:
                mode_str = "simulated" if active_smtp_config.dry_run else "dispatched"
                st.success(
                    f"Successfully {mode_str} {dispatch_summary['success_count']} of {dispatch_summary['total']} notifications."
                )
            if dispatch_summary["failure_count"] > 0:
                st.error(f"Encountered {dispatch_summary['failure_count']} dispatch failures. Check audit log.")

    # --------------------------------------------------------------------------
    # TAB 2: WHAT-IF PREDICTION SIMULATOR
    # --------------------------------------------------------------------------
    with tab_whatif:
        st.header("🔮 Interactive 'What-If' Scenario Simulator")
        st.markdown(
            "Simulate how improving attendance, study hours, or subject scores impacts a student's risk probability."
        )

        col_w1, col_w2 = st.columns([1, 1])
        with col_w1:
            st.subheader("Academic Scores")
            sim_math = st.slider("Mathematics Grade", 0, 100, 45)
            sim_sci = st.slider("Science Grade", 0, 100, 48)
            sim_eng = st.slider("English Grade", 0, 100, 52)
            sim_att = st.slider("Attendance Percentage", 0, 100, 58)

        with col_w2:
            st.subheader("Engagement & Resources")
            sim_hours = st.slider("Daily Study Hours", 0.0, 12.0, 1.5, 0.5)
            sim_courses = st.number_input("Extra Courses Completed", 0, 10, 1)
            sim_certs = st.number_input("Certifications Earned", 0, 10, 0)
            sim_sports = st.selectbox("Sports Participation", [0, 1], index=0)
            sim_extra = st.selectbox("Extracurricular Activities", [0, 1], index=0)
            sim_net = st.selectbox("Home Internet Access", [1, 0], index=0)

        # Assemble simulated record
        sim_df = pd.DataFrame(
            [
                {
                    "Student_ID": "SIM-01",
                    "Student_Name": "Simulation Profile",
                    "Email": "sim@student.example.com",
                    "Mentor_Name": "Prof. Simulation",
                    "Mentor_Email": "mentor@example.com",
                    "Grade_Math": sim_math,
                    "Grade_English": sim_eng,
                    "Grade_Science": sim_sci,
                    "Attendance_Percent": sim_att,
                    "Study_Hours": sim_hours,
                    "Extra_Courses": sim_courses,
                    "Certificates": sim_certs,
                    "Sports": sim_sports,
                    "Extra_Curriculum": sim_extra,
                    "Internet_Access": sim_net,
                }
            ]
        )

        sim_result = predict_risk(sim_df, model_wrapper, threshold=decision_threshold)
        sim_prob = float(sim_result["risk_probability"].iloc[0])
        sim_score = float(sim_result["risk_score"].iloc[0])
        sim_band = str(sim_result["risk_band"].iloc[0])
        sim_factors = sim_result["top_factors"].iloc[0]

        st.markdown("---")
        st.subheader("Simulation Results")
        col_res1, col_res2, col_res3 = st.columns(3)
        col_res1.metric("Predicted Dropout Probability", f"{sim_prob * 100:.1f}%")
        col_res2.metric("Risk Severity Band", sim_band)
        col_res3.metric("Continuous Risk Score", f"{sim_score:.1f}")

        # Gauge chart using Plotly
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=sim_prob * 100,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Dropout Risk Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#ef4444" if sim_prob >= 0.4 else "#22c55e"},
                    "steps": [
                        {"range": [0, 30], "color": "#dcfce7"},
                        {"range": [30, 65], "color": "#fef3c7"},
                        {"range": [65, 100], "color": "#fee2e2"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": decision_threshold * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("#### Primary Model Contributing Factors for Simulated Profile:")
        for factor in sim_factors:
            st.markdown(f"- {factor}")

    # --------------------------------------------------------------------------
    # TAB 3: ANALYTICS DASHBOARD
    # --------------------------------------------------------------------------
    with tab_analytics:
        st.header("📊 Longitudinal Cohort Analytics")

        if "tracked_df" in locals() and not tracked_df.empty:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Risk Tier Distribution")
                tier_counts = tracked_df["Risk_Tier"].value_counts().reset_index()
                tier_counts.columns = ["Risk Tier", "Count"]
                fig_pie = px.pie(
                    tier_counts,
                    names="Risk Tier",
                    values="Count",
                    color="Risk Tier",
                    color_discrete_map={
                        "LOW RISK": "#22c55e",
                        "RISKY": "#f59e0b",
                        "HIGH RISK": "#f97316",
                        "DROPOUT RISK": "#ef4444",
                    },
                    hole=0.4,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with c2:
                st.subheader("Attendance vs. Dropout Probability")
                fig_scatter = px.scatter(
                    tracked_df,
                    x="Attendance_Percent",
                    y="risk_probability",
                    color="Risk_Tier",
                    hover_data=["Student_ID", "Student_Name", "Grade_Math"],
                    labels={"Attendance_Percent": "Attendance (%)", "risk_probability": "Risk Probability"},
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

            st.subheader("Flagged Students by Mentor")
            mentor_counts = tracked_df[tracked_df["risk_flag"] == 1]["Mentor_Name"].value_counts().reset_index()
            mentor_counts.columns = ["Mentor Name", "At-Risk Mentee Count"]
            fig_bar = px.bar(mentor_counts, x="Mentor Name", y="At-Risk Mentee Count", color="At-Risk Mentee Count")
            st.plotly_chart(fig_bar, use_container_width=True)

            # Filtered CSV Downloads
            st.markdown("---")
            st.subheader("📥 Export Filtered Student Lists")
            col_d1, col_d2, col_d3 = st.columns(3)

            risky_list = tracked_df[tracked_df["Risk_Tier"] == "RISKY"]
            high_risk_list = tracked_df[tracked_df["Risk_Tier"] == "HIGH RISK"]
            dropout_list = tracked_df[tracked_df["Risk_Tier"] == "DROPOUT RISK"]

            with col_d1:
                st.download_button(
                    f"⬇️ Risky Students ({len(risky_list)})",
                    data=risky_list.to_csv(index=False),
                    file_name="risky_students.csv",
                    mime="text/csv",
                )
            with col_d2:
                st.download_button(
                    f"⬇️ High Risk Students ({len(high_risk_list)})",
                    data=high_risk_list.to_csv(index=False),
                    file_name="high_risk_students.csv",
                    mime="text/csv",
                )
            with col_d3:
                st.download_button(
                    f"⬇️ Dropout Risk Students ({len(dropout_list)})",
                    data=dropout_list.to_csv(index=False),
                    file_name="dropout_risk_students.csv",
                    mime="text/csv",
                )
        else:
            st.info("Run an assessment in the first tab to view live cohort analytics.")

    # --------------------------------------------------------------------------
    # TAB 4: MENTOR INTERVENTION LOG
    # --------------------------------------------------------------------------
    with tab_interventions:
        st.header("🤝 Mentor Counseling & Intervention Log")
        st.markdown("Record and track 1-on-1 counseling meetings, remedial assignments, and outcomes.")

        with st.form("new_intervention_form", clear_on_submit=True):
            col_i1, col_i2 = st.columns(2)
            with col_i1:
                int_sid = st.text_input("Student ID", placeholder="e.g. 1001")
                int_type = st.selectbox(
                    "Intervention Category",
                    ["1-on-1 Mentorship Meeting", "Academic Remedial Class", "Parent Phone Call", "Counseling Session"],
                )
            with col_i2:
                int_outcome = st.selectbox("Current Outcome", ["Ongoing Support", "Improved", "No Progress"])
                int_notes = st.text_area("Counseling Notes / Action Items", placeholder="Discussed math tutoring...")

            submitted = st.form_submit_button("Record Intervention", type="primary")
            if submitted:
                if int_sid and int_notes:
                    record_intervention(
                        student_id=int_sid.strip(),
                        mentor_name=user["name"],
                        intervention_type=int_type,
                        notes=int_notes.strip(),
                        outcome=int_outcome,
                    )
                    st.success(f"Intervention recorded for Student ID {int_sid}!")
                    st.rerun()
                else:
                    st.error("Please provide both Student ID and Counseling Notes.")

        st.subheader("Historical Intervention Log")
        interventions_df = get_all_interventions()
        if not interventions_df.empty:
            st.dataframe(interventions_df, use_container_width=True)
        else:
            st.info("No mentor interventions recorded yet.")

    # --------------------------------------------------------------------------
    # TAB 5: NOTIFICATION AUDIT LOG
    # --------------------------------------------------------------------------
    with tab_audit:
        st.header("📜 Notification Dispatch Audit History")
        st.markdown("Complete chronological audit trail of all emails dispatched or simulated in dry-run mode.")

        audit_df = get_notification_audit_log()
        if not audit_df.empty:
            st.dataframe(audit_df, use_container_width=True)
        else:
            st.info("No notifications have been recorded yet.")


if __name__ == "__main__":
    main()
