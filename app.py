import csv
import html
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "models" / "artifacts"
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FEEDBACK_FILE = BASE_DIR / "feedback_log.csv"

st.set_page_config(
    page_title="Churn Prediction Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================== MODERN CSS STYLING ==================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    * {
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
    }

    .block-container {
        max-width: 1500px;
        padding: 1.5rem 2rem;
    }

    /* ===== STICKY TOP BAR ===== */
    .topbar {
        position: sticky;
        top: 0;
        z-index: 100;
        background: rgba(15, 23, 42, 0.94);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        padding: 12px 24px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: white;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 2rem;
        border-radius: 0 0 14px 14px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }

    .topbar-logo {
        font-weight: 700;
        font-size: 1.05rem;
        letter-spacing: -0.01em;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .topbar-logo::before {
        content: '';
        display: inline-block;
        width: 8px;
        height: 8px;
        background: #10b981;
        border-radius: 50%;
        box-shadow: 0 0 8px rgba(16, 185, 129, 0.6);
    }

    .topbar-metrics {
        display: flex;
        align-items: center;
        gap: 22px;
    }

    .topbar-metric {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 1px;
    }

    .topbar-metric-label {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: rgba(255, 255, 255, 0.55);
    }

    .topbar-metric-value {
        font-size: 0.95rem;
        font-weight: 700;
        color: rgba(255, 255, 255, 0.95);
        font-family: 'JetBrains Mono', monospace;
    }

    .topbar-divider {
        width: 1px;
        height: 28px;
        background: rgba(255, 255, 255, 0.12);
    }

    .topbar-status {
        font-size: 0.82rem;
        font-weight: 500;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 4px 10px;
        border-radius: 20px;
        color: #6ee7b7;
    }

    /* ===== HERO SECTION ===== */
    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 2.8rem 3rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 20px 60px rgba(15, 23, 42, 0.15);
    }

    .hero-content {
        position: relative;
        z-index: 1;
        color: white;
    }

    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.75rem 0;
        line-height: 1.1;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        font-weight: 300;
        color: rgba(255, 255, 255, 0.85);
        line-height: 1.6;
        max-width: 750px;
        margin: 0;
    }

    /* ===== SECTION HEADING ===== */
    .section-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0f172a;
        margin: 2rem 0 1.2rem 0;
        letter-spacing: -0.01em;
    }

    /* ===== CARDS ===== */
    .info-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.8rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }

    .metric-display {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }

    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.6rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1;
        font-family: 'JetBrains Mono', monospace;
    }

    .metric-unit {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-left: 0.2rem;
    }

    /* ===== STATUS BADGES ===== */
    .status-good, .status-risk {
        border-radius: 12px;
        padding: 1.5rem 1.8rem;
        position: relative;
        overflow: hidden;
    }

    .status-good {
        background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%);
        border: 1px solid #10b981;
        border-left: 5px solid #10b981;
    }

    .status-risk {
        background: linear-gradient(135deg, #fef2f2 0%, #fff5f5 100%);
        border: 1px solid #ef4444;
        border-left: 5px solid #ef4444;
    }

    .status-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .status-good .status-title { color: #065f46; }
    .status-risk .status-title { color: #7f1d1d; }

    .status-description {
        font-size: 0.98rem;
        color: #475569;
        line-height: 1.5;
    }

    /* ===== SUMMARY GRID ===== */
    .summary-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 1.2rem;
    }

    .summary-item {
        font-size: 0.92rem;
        line-height: 1.6;
        color: #475569;
    }

    .summary-item strong {
        color: #0f172a;
        font-weight: 600;
    }

    .probability-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #3b82f6;
        text-align: center;
        font-family: 'JetBrains Mono', monospace;
        margin-top: 0.5rem;
    }

    .driver-pill {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 12px;
        border-radius: 8px;
        margin-bottom: 6px;
        font-size: 0.88rem;
    }

    .driver-risk {
        background: #fef2f2;
        border: 1px solid #fecaca;
        color: #991b1b;
    }

    .driver-safe {
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        color: #065f46;
    }

    .insights-box {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        border-left: 4px solid #0284c7;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        font-size: 0.95rem;
        color: #0c4a6e;
        line-height: 1.8;
    }

    .feedback-history-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
        margin-top: 0.5rem;
    }

    .feedback-history-table th {
        background: #f8fafc;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-size: 0.78rem;
        padding: 10px 14px;
        border-bottom: 1px solid #e2e8f0;
        text-align: left;
    }

    .feedback-history-table td {
        padding: 10px 14px;
        border-bottom: 1px solid #f1f5f9;
        color: #334155;
        vertical-align: top;
    }

    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .badge-accurate { background: #ecfdf5; color: #065f46; }
    .badge-inaccurate { background: #fef2f2; color: #7f1d1d; }
    .badge-unsure { background: #fffbeb; color: #78350f; }
    .badge-churn { background: #fef2f2; color: #991b1b; }
    .badge-stay { background: #ecfdf5; color: #065f46; }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 0.85rem;
        padding: 2rem 0;
        margin-top: 3rem;
        border-top: 1px solid #e2e8f0;
    }

    @media (max-width: 768px) {
        .hero-title { font-size: 1.9rem; }
        .summary-grid { grid-template-columns: 1fr; }
        .topbar-divider { display: none; }
    }
</style>
""", unsafe_allow_html=True)


# ================== LOAD ARTIFACTS & DATA ==================
@st.cache_resource
def load_artifacts():
    """Load the unified sklearn churn pipeline and evaluation metadata."""
    pipeline_path = ARTIFACTS_DIR / "churn_pipeline.joblib"
    metadata_path = ARTIFACTS_DIR / "model_metadata.joblib"
    if not pipeline_path.exists() or not metadata_path.exists():
        st.error(
            "Model artifacts not found in `models/artifacts/`. "
            "Please run `notebooks/preprocessing_and_training.ipynb` first."
        )
        st.stop()
    pipeline = joblib.load(pipeline_path)
    metadata = joblib.load(metadata_path)
    return pipeline, metadata


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load and lightly clean the Telco dataset for EDA visualizations."""
    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`.")
        st.stop()
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


pipeline, metadata = load_artifacts()
original_df = load_data()

metrics = metadata["metrics"]
acc_pct = metrics["accuracy"] * 100
roc_pct = metrics["roc_auc"] * 100
recall_pct = metrics["recall"] * 100
n_features = metadata["n_transformed_features"]
model_name = metadata["model_name"]


# ================== STICKY HEADER BAR ==================
st.markdown(f"""
<div class="topbar">
    <div class="topbar-logo">Churn Prediction Platform</div>
    <div class="topbar-metrics">
        <div class="topbar-metric">
            <span class="topbar-metric-label">ROC-AUC</span>
            <span class="topbar-metric-value">{roc_pct:.2f}%</span>
        </div>
        <div class="topbar-divider"></div>
        <div class="topbar-metric">
            <span class="topbar-metric-label">Recall</span>
            <span class="topbar-metric-value">{recall_pct:.2f}%</span>
        </div>
        <div class="topbar-divider"></div>
        <div class="topbar-metric">
            <span class="topbar-metric-label">Accuracy</span>
            <span class="topbar-metric-value">{acc_pct:.2f}%</span>
        </div>
        <div class="topbar-divider"></div>
        <div class="topbar-metric">
            <span class="topbar-metric-label">Features</span>
            <span class="topbar-metric-value">{n_features}</span>
        </div>
        <div class="topbar-divider"></div>
        <span class="topbar-status">{html.escape(model_name)}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ================== HERO SECTION ==================
st.markdown("""
<div class="hero-container">
    <div class="hero-content">
        <h1 class="hero-title">Telco Customer Churn Prediction</h1>
        <p class="hero-subtitle">
            End-to-end machine learning pipeline for identifying at-risk telecom customers,
            explaining individual churn drivers, and recommending targeted retention actions.
        </p>
    </div>
</div>
""", unsafe_allow_html=True)

# ================== MODEL PERFORMANCE CARDS ==================
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="metric-display">
        <div class="metric-label">ROC-AUC Score</div>
        <div class="metric-value">{roc_pct:.2f}<span class="metric-unit">%</span></div>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-display">
        <div class="metric-label">Churn Recall</div>
        <div class="metric-value">{recall_pct:.2f}<span class="metric-unit">%</span></div>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="metric-display">
        <div class="metric-label">Test Accuracy</div>
        <div class="metric-value">{acc_pct:.2f}<span class="metric-unit">%</span></div>
    </div>
    """, unsafe_allow_html=True)
with col4:
    st.markdown(f"""
    <div class="metric-display">
        <div class="metric-label">Pipeline Features</div>
        <div class="metric-value">{n_features}<span class="metric-unit"></span></div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ================== SIDEBAR FORM ==================
st.sidebar.markdown("### Customer Profile")
st.sidebar.caption("Configure customer attributes to estimate churn risk.")

st.sidebar.markdown("#### Demographics")
senior_citizen = st.sidebar.radio("Senior Citizen", ["No", "Yes"], horizontal=True)
partner = st.sidebar.radio("Has Partner", ["No", "Yes"], horizontal=True)
dependents = st.sidebar.radio("Has Dependents", ["No", "Yes"], horizontal=True)

st.sidebar.markdown("#### Connectivity & Add-Ons")
internet_service = st.sidebar.selectbox("Internet Service Type", ["DSL", "Fiber optic", "No"])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

if internet_service == "No":
    st.sidebar.info("Internet add-ons are automatically set to 'No internet service'.")
    online_security = "No internet service"
    online_backup = "No internet service"
    device_protection = "No internet service"
    tech_support = "No internet service"
    streaming_tv = "No internet service"
    streaming_movies = "No internet service"
else:
    online_security = st.sidebar.selectbox("Online Security", ["No", "Yes"])
    online_backup = st.sidebar.selectbox("Online Backup", ["No", "Yes"])
    device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes"])
    tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes"])
    streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes"])
    streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes"])

st.sidebar.markdown("#### Contract & Billing")
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.sidebar.radio("Paperless Billing", ["Yes", "No"], horizontal=True)
payment_method = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)

st.sidebar.markdown("#### Usage & Charges")
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
suggested_total = round(tenure * monthly_charges, 2)
total_charges = st.sidebar.number_input(
    "Total Charges ($)",
    min_value=0.0,
    max_value=10000.0,
    value=float(suggested_total),
    step=25.0,
    help="Defaults to Tenure × Monthly Charges; adjust if the customer's plan changed over time.",
)

# ================== PREPARE INPUT & PREDICT ==================
user_input = {
    "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}

input_df = pd.DataFrame([user_input])
pred_class = int(pipeline.predict(input_df)[0])
pred_prob = float(pipeline.predict_proba(input_df)[0][1])

prediction = "Likely to Churn" if pred_class == 1 else "Likely to Stay"
churn_risk = "High Risk" if pred_prob >= 0.60 else ("Moderate Risk" if pred_prob >= 0.40 else "Low Risk")


def get_customer_drivers(pipe, row_df: pd.DataFrame, ref_df: pd.DataFrame, top_k: int = 4):
    """Estimate directional per-feature churn probability impact via baseline ablation."""
    base_prob = float(pipe.predict_proba(row_df)[0][1])
    impacts = []
    perturbed_rows = []
    labels = []

    for col in row_df.columns:
        if col not in ref_df.columns or col == "TotalCharges":
            continue
        ref_val = ref_df[col].median() if pd.api.types.is_numeric_dtype(ref_df[col]) else ref_df[col].mode()[0]
        if row_df.iloc[0][col] == ref_val:
            continue
        mod = row_df.iloc[0].copy()
        mod[col] = ref_val
        if col == "tenure":
            mod["TotalCharges"] = float(mod["tenure"]) * float(mod["MonthlyCharges"])
        perturbed_rows.append(mod)
        labels.append(f"{col}={row_df.iloc[0][col]}")

    if perturbed_rows:
        batch_df = pd.DataFrame(perturbed_rows)
        probs = pipe.predict_proba(batch_df)[:, 1]
        for lbl, p in zip(labels, probs):
            diff_pct = (base_prob - float(p)) * 100.0
            impacts.append((lbl, diff_pct))

    impacts.sort(key=lambda x: x[1], reverse=True)
    risk_drivers = [(f, v) for f, v in impacts if v > 0.5][:top_k]
    protective_drivers = [(f, v) for f, v in reversed(impacts) if v < -0.5][:top_k]
    return risk_drivers, protective_drivers


def get_retention_actions(data: dict) -> list[str]:
    """Generate tailored retention recommendations based on customer profile."""
    actions = []
    if data["Contract"] == "Month-to-month":
        actions.append("Offer a 1-year or 2-year contract upgrade with a loyalty bill credit.")
    if data["InternetService"] == "Fiber optic" and (
        data["TechSupport"] == "No" or data["OnlineSecurity"] == "No"
    ):
        actions.append("Bundle complimentary Tech Support or Online Security to increase stickiness.")
    if data["PaymentMethod"] == "Electronic check":
        actions.append("Incentivize switching to automatic bank transfer or credit card autopay.")
    if data["tenure"] <= 12:
        actions.append("Enroll customer in early-tenure onboarding check-ins (first 12 months).")
    if not actions:
        actions.append("Maintain current engagement and monitor quarterly satisfaction.")
    return actions


# ================== PREDICTION DISPLAY ==================
left_col, right_col = st.columns([1, 1.35], gap="large")

with left_col:
    st.markdown('<h2 class="section-title">Customer Profile</h2>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-card">
        <div class="summary-grid">
            <div class="summary-item"><strong>Senior Citizen</strong><br>{senior_citizen}</div>
            <div class="summary-item"><strong>Partner / Dependents</strong><br>{partner} / {dependents}</div>
            <div class="summary-item"><strong>Internet Service</strong><br>{internet_service}</div>
            <div class="summary-item"><strong>Contract Type</strong><br>{contract}</div>
            <div class="summary-item"><strong>Tech Support</strong><br>{tech_support}</div>
            <div class="summary-item"><strong>Online Security</strong><br>{online_security}</div>
            <div class="summary-item"><strong>Monthly Charge</strong><br>${monthly_charges:.2f}</div>
            <div class="summary-item"><strong>Total Charges</strong><br>${total_charges:,.2f}</div>
            <div class="summary-item"><strong>Tenure</strong><br>{tenure} months</div>
            <div class="summary-item"><strong>Payment Method</strong><br>{payment_method}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<h2 class="section-title">Recommended Actions</h2>', unsafe_allow_html=True)
    actions_html = "".join(f"<li>{html.escape(a)}</li>" for a in get_retention_actions(user_input))
    st.markdown(f"""
    <div class="insights-box">
        <strong>Retention Strategy</strong>
        <ul style="margin: 0.5rem 0 0 1.2rem; padding: 0;">{actions_html}</ul>
    </div>
    """, unsafe_allow_html=True)

with right_col:
    st.markdown('<h2 class="section-title">Live Churn Assessment</h2>', unsafe_allow_html=True)

    if pred_class == 1:
        st.markdown(f"""
        <div class="status-risk">
            <div class="status-title">Churn Risk Detected — {churn_risk}</div>
            <div class="status-description">
                The model predicts this customer is <strong>Likely to Churn</strong>
                (probability {pred_prob:.1%}). Proactive retention outreach is recommended.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="status-good">
            <div class="status-title">Retention Strong — {churn_risk}</div>
            <div class="status-description">
                The model predicts this customer is <strong>Likely to Stay</strong>
                (churn probability {pred_prob:.1%}). Focus on maintaining satisfaction.
            </div>
        </div>
        """, unsafe_allow_html=True)

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pred_prob * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        number={"suffix": "%", "font": {"size": 30, "family": "JetBrains Mono"}},
        title={"text": "Churn Probability", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 2},
            "bar": {"color": "#ef4444" if pred_prob >= 0.5 else "#10b981", "thickness": 0.4},
            "steps": [
                {"range": [0, 40], "color": "rgba(16, 185, 129, 0.15)"},
                {"range": [40, 60], "color": "rgba(245, 158, 11, 0.15)"},
                {"range": [60, 100], "color": "rgba(239, 68, 68, 0.15)"},
            ],
            "threshold": {
                "line": {"color": "#0f172a", "width": 3},
                "thickness": 0.75,
                "value": 50,
            },
        },
    ))
    fig_gauge.update_layout(
        height=250,
        font={"family": "Outfit"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=45, b=10),
    )
    st.plotly_chart(fig_gauge, width="stretch")

    risk_drivers, safe_drivers = get_customer_drivers(pipeline, input_df, original_df)
    drv_c1, drv_c2 = st.columns(2)
    with drv_c1:
        st.markdown("**Top Risk Drivers (+)**")
        if risk_drivers:
            for feat, val in risk_drivers:
                st.markdown(
                    f'<div class="driver-pill driver-risk"><span>{html.escape(feat)}</span>'
                    f'<span style="font-family:JetBrains Mono">+{val:.1f}%</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No major positive risk drivers.")
    with drv_c2:
        st.markdown("**Top Protective Drivers (-)**")
        if safe_drivers:
            for feat, val in safe_drivers:
                st.markdown(
                    f'<div class="driver-pill driver-safe"><span>{html.escape(feat)}</span>'
                    f'<span style="font-family:JetBrains Mono">{val:.1f}%</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No major protective drivers.")

# ================== MODEL BENCHMARK ==================
with st.expander("Model Benchmark & Selection Details", expanded=False):
    comp_df = pd.DataFrame(metadata.get("model_comparison", []))
    if not comp_df.empty:
        fmt_cols = {c: "{:.2%}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"] if c in comp_df.columns}
        st.dataframe(comp_df.style.format(fmt_cols), width="stretch", hide_index=True)
        st.caption(
            f"Active production model: {model_name} "
            f"(trained on {metadata.get('n_train', 0):,} rows, evaluated on {metadata.get('n_test', 0):,} held-out test rows)."
        )

# ================== EDA SECTION ==================
st.markdown('<h2 class="section-title">Market Analytics Dashboard</h2>', unsafe_allow_html=True)

_plotly_common = dict(
    font={"family": "Outfit"},
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=350,
)

col1, col2 = st.columns(2, gap="large")
with col1:
    churn_dist = original_df["Churn"].value_counts()
    fig1 = px.pie(
        values=churn_dist.values,
        names=churn_dist.index,
        title="Customer Churn Distribution",
        color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
    )
    fig1.update_traces(textposition="inside", textinfo="percent+label")
    fig1.update_layout(**_plotly_common, showlegend=True)
    st.plotly_chart(fig1, width="stretch")

with col2:
    contract_churn = original_df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
    fig2 = px.bar(
        contract_churn,
        x="Contract",
        y="Count",
        color="Churn",
        barmode="group",
        title="Churn by Contract Type",
        color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
    )
    fig2.update_layout(**_plotly_common, xaxis_title="", yaxis_title="Customer Count")
    st.plotly_chart(fig2, width="stretch")

col3, col4 = st.columns(2, gap="large")
with col3:
    internet_churn = original_df.groupby(["InternetService", "Churn"]).size().reset_index(name="Count")
    fig3 = px.bar(
        internet_churn,
        x="InternetService",
        y="Count",
        color="Churn",
        barmode="group",
        title="Churn by Internet Service",
        color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
    )
    fig3.update_layout(**_plotly_common, xaxis_title="", yaxis_title="Customer Count")
    st.plotly_chart(fig3, width="stretch")

with col4:
    fig4 = px.box(
        original_df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        title="Monthly Charges Distribution",
        color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
    )
    fig4.update_layout(**_plotly_common, xaxis_title="Churn Status", yaxis_title="Monthly Charges ($)")
    st.plotly_chart(fig4, width="stretch")

col5, col6 = st.columns(2, gap="large")
with col5:
    fig5 = px.histogram(
        original_df,
        x="tenure",
        color="Churn",
        nbins=25,
        barmode="overlay",
        title="Customer Tenure Distribution",
        color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
    )
    fig5.update_layout(**_plotly_common, xaxis_title="Tenure (months)", yaxis_title="Count")
    st.plotly_chart(fig5, width="stretch")

with col6:
    tech_support_churn = original_df.groupby(["TechSupport", "Churn"]).size().reset_index(name="Count")
    fig6 = px.bar(
        tech_support_churn,
        x="TechSupport",
        y="Count",
        color="Churn",
        barmode="group",
        title="Churn by Tech Support Subscription",
        color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
    )
    fig6.update_layout(**_plotly_common, xaxis_title="", yaxis_title="Customer Count")
    st.plotly_chart(fig6, width="stretch")

# ================== KEY INSIGHTS (DATA-DRIVEN) ==================
st.markdown('<h2 class="section-title">Key Dataset Insights</h2>', unsafe_allow_html=True)

def _rate(col, val):
    sub = original_df[original_df[col] == val]
    return (sub["Churn"] == "Yes").mean() * 100

mtm_rate = _rate("Contract", "Month-to-month")
two_yr_rate = _rate("Contract", "Two year")
fiber_rate = _rate("InternetService", "Fiber optic")
dsl_rate = _rate("InternetService", "DSL")
no_tech_rate = _rate("TechSupport", "No")
yes_tech_rate = _rate("TechSupport", "Yes")
echeck_rate = _rate("PaymentMethod", "Electronic check")
early_rate = (original_df[original_df["tenure"] <= 12]["Churn"] == "Yes").mean() * 100
late_rate = (original_df[original_df["tenure"] > 12]["Churn"] == "Yes").mean() * 100

st.markdown(f"""
<div class="insights-box">
    <ul style="margin: 0; padding-left: 1.2rem;">
        <li><strong>Contract Type:</strong> Month-to-month contracts churn at <strong>{mtm_rate:.1f}%</strong> vs. <strong>{two_yr_rate:.1f}%</strong> for two-year contracts.</li>
        <li><strong>Internet Service:</strong> Fiber optic users churn at <strong>{fiber_rate:.1f}%</strong> vs. <strong>{dsl_rate:.1f}%</strong> for DSL users.</li>
        <li><strong>Tech Support:</strong> Customers without Tech Support churn at <strong>{no_tech_rate:.1f}%</strong> vs. <strong>{yes_tech_rate:.1f}%</strong> with Tech Support.</li>
        <li><strong>Early Tenure Risk:</strong> Customers in their first 12 months churn at <strong>{early_rate:.1f}%</strong> vs. <strong>{late_rate:.1f}%</strong> after 12 months.</li>
        <li><strong>Payment Method:</strong> Electronic check users exhibit a <strong>{echeck_rate:.1f}%</strong> churn rate.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ================== FEEDBACK HELPERS ==================
FEEDBACK_COLUMNS = [
    "timestamp", "prediction", "churn_probability", "contract",
    "internet_service", "tenure", "monthly_charges", "accuracy_rating", "comment",
]


def init_feedback_file():
    if not FEEDBACK_FILE.exists():
        with open(FEEDBACK_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS).writeheader()


def save_feedback(record: dict):
    init_feedback_file()
    with open(FEEDBACK_FILE, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS).writerow(record)


def load_feedback() -> pd.DataFrame:
    init_feedback_file()
    try:
        df = pd.read_csv(FEEDBACK_FILE)
        return df if not df.empty else pd.DataFrame(columns=FEEDBACK_COLUMNS)
    except Exception:
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)


# ================== USER FEEDBACK ==================
st.markdown('<h2 class="section-title">Prediction Feedback</h2>', unsafe_allow_html=True)
fb_col1, fb_col2 = st.columns([1, 1], gap="large")

with fb_col1:
    st.markdown("**How accurate was the prediction?**")
    accuracy_rating = st.radio(
        "Accuracy",
        options=["Accurate", "Inaccurate", "Unsure"],
        label_visibility="collapsed",
        key="accuracy_rating",
    )
    st.markdown("**Any additional comments?**")
    comment = st.text_area(
        "Comment",
        placeholder="e.g. Customer recently upgraded to an annual plan...",
        height=100,
        label_visibility="collapsed",
        key="feedback_comment",
    )
    if st.button("Submit Feedback", key="submit_feedback_btn", width="stretch"):
        save_feedback({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prediction": prediction,
            "churn_probability": f"{pred_prob:.3f}",
            "contract": contract,
            "internet_service": internet_service,
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "accuracy_rating": accuracy_rating,
            "comment": comment.strip() if comment.strip() else "—",
        })
        st.success("Thank you! Your feedback has been recorded.")

with fb_col2:
    st.markdown("**Recent Feedback Log**")
    fb_df = load_feedback()
    if fb_df.empty:
        st.info("No feedback submitted yet.")
    else:
        recent = fb_df.tail(8).iloc[::-1].reset_index(drop=True)

        def rating_badge(r: str) -> str:
            r = str(r)
            if r == "Accurate":
                return '<span class="badge badge-accurate">Accurate</span>'
            if r == "Inaccurate":
                return '<span class="badge badge-inaccurate">Inaccurate</span>'
            return '<span class="badge badge-unsure">Unsure</span>'

        def pred_badge(p: str) -> str:
            if "Churn" in str(p):
                return '<span class="badge badge-churn">Churn</span>'
            return '<span class="badge badge-stay">Stay</span>'

        rows_html = ""
        for _, row in recent.iterrows():
            ts = html.escape(str(row.get("timestamp", ""))[:16])
            prob = html.escape(str(row.get("churn_probability", "")))
            cmt = html.escape(str(row.get("comment", "")))
            rows_html += f"""
            <tr>
                <td>{ts}</td>
                <td>{pred_badge(row.get("prediction", ""))}</td>
                <td style="font-family:'JetBrains Mono',monospace">{prob}</td>
                <td>{rating_badge(row.get("accuracy_rating", ""))}</td>
                <td style="max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="{cmt}">{cmt}</td>
            </tr>"""

        st.markdown(f"""
        <div style="overflow-x:auto">
        <table class="feedback-history-table">
            <thead>
                <tr>
                    <th>Time</th>
                    <th>Prediction</th>
                    <th>Prob.</th>
                    <th>Rating</th>
                    <th>Comment</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        </div>
        """, unsafe_allow_html=True)

        total = len(fb_df)
        accurate_pct = round((fb_df["accuracy_rating"] == "Accurate").sum() / total * 100)
        st.caption(f"{total} total responses · {accurate_pct}% marked accurate")

# ================== FOOTER ==================
st.markdown(f"""
<div class="footer">
Churn Prediction Platform | {html.escape(model_name)} | {n_features} Features | {roc_pct:.2f}% ROC-AUC | {acc_pct:.2f}% Accuracy
</div>
""", unsafe_allow_html=True)
