# Academic Project Report Outline: Student Dropout Risk Prediction & Intervention System

*Use this structured outline to adapt your college mini-project / capstone report and presentation.*

---

## 1. Title Page & Abstract
- **Project Title**: An Interpretable Multi-Cycle Early-Warning System for Student Dropout Risk Prediction and Collaborative Intervention
- **Abstract**:
  - Background on academic retention challenges in higher education.
  - Proposal of an interpretable machine learning system combining calibrated classification, longitudinal persistence tracking across internal examinations, explainable AI (SHAP), and human-in-the-loop multi-stakeholder communication.
  - Summary of key results: High-recall detection (93.9% recall on holdout evaluations) and automated non-punitive intervention workflow.

---

## 2. Introduction & Problem Statement
- **2.1 Context**: Timely detection of academic distress in semester cycles.
- **2.2 Problem Statement**: Conventional institutional monitoring identifies failing or dropping-out students post-mortem, after semester finals, when corrective intervention is too late. Furthermore, automated alerts often lack explanatory clarity or overwhelm students with punitive phrasing.
- **2.3 Project Objectives**:
  1. Develop an early-warning ML model prioritizing recall to minimize false negatives (missed at-risk students).
  2. Implement a longitudinal tracking engine that differentiates transient slips from persistent academic failure across Internal Exams 1, 2, and 3.
  3. Formulate transparent explanations (top 3 contributing factors via SHAP/feature deviation).
  4. Build a secure, role-based dashboard with human-in-the-loop verification before dispatches.
  5. Provide multi-party communications tailored to mentors, students, and parents under data protection frameworks.

---

## 3. Literature Survey & Related Work
- Overview of educational data mining (EDM) and learning analytics.
- Review of regression vs. classification models in student retention.
- Analysis of ethical considerations: Avoiding deficit-mindset labeling, preserving privacy, and preventing algorithmic bias.

---

## 4. Methodology & Architecture
- **4.1 System Architecture**:
  - Data ingestion & schema validation layer.
  - Machine learning inference engine (Calibrated Random Forest Classifier + Random Forest Regressor).
  - Explanation module (SHAP TreeExplainer & feature benchmark comparison).
  - Persistence & Longitudinal state (SQLite database with idempotent upserts).
  - Multi-stakeholder reporting & dispatch subsystem (Jinja2, fpdf2, SMTP).
- **4.2 Data Processing & Feature Engineering**:
  - Academic scores: Math, English, Science.
  - Engagement & behavioral features: Attendance, Daily Study Hours, Extra Courses, Certificates, Sports, Extracurriculars, Internet Access.
- **4.3 Model Training & Validation Strategy**:
  - Stratified 5-Fold Cross Validation.
  - Class imbalance handling via balanced class weighting.
  - Calibrated probability estimation using Sigmoid Platt scaling.
  - Decision threshold optimization ($Threshold = 0.40$) to maximize recall.

---

## 5. Results & Discussion
- **5.1 Classification Metrics**:
  - Recall: ~93.9% (Prioritizing early detection over strict precision).
  - Precision: ~96.8%.
  - F1-Score: ~95.4%.
  - ROC-AUC: ~0.998 and PR-AUC: ~0.995.
- **5.2 Comparison with Baseline**:
  - Comparison of Calibrated Random Forest against Logistic Regression baseline.
- **5.3 Feature Importance & Impact Analysis**:
  - Identification of Attendance, Math performance, and Study Hours as dominant drivers of student vulnerability.

---

## 6. System Implementation Details
- **6.1 User Interface**: Streamlit modular application with role-based authentication (Admin vs. Mentor).
- **6.2 Workflow & Human Verification**: Staged verification preventing accidental mass emailing.
- **6.3 Reporting Engine**: Modern `fpdf2` Unicode report generation with UTF-8 typography and in-memory ZIP streaming.

---

## 7. Limitations & Ethical Considerations
- **7.1 Synthetic Dataset Nature**: Acknowledgment that institutional training data was generated via rule-based linear functions, meaning real-world deployments require retraining on organic university SIS data.
- **7.2 False Positives vs. False Negatives Trade-Off**: Choosing high recall accepts occasional false alarms; non-punitive messaging ensures false positives cause no emotional harm.
- **7.3 Compliance with India's DPDP Act 2023**: Purpose limitation, parental privacy restrictions, and absence of public ranking.

---

## 8. Conclusion & Future Scope
- **8.1 Summary**: Successful demonstration of an end-to-end, interpretable academic retention platform.
- **8.2 Future Scope**:
  - LMS integration via LTI standards (Canvas, Moodle).
  - Real-time continuous clickstream activity tracking.
  - Automated scheduling integration with Google Calendar / Microsoft Teams for mentoring slots.

---

## 9. References
- Scikit-learn, Streamlit, and SHAP technical references.
- Key EDM papers on student attrition modeling.
