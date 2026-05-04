"""utils.py – shared helpers loaded by every page."""

import os
import joblib
import numpy as np
import streamlit as st

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(os.path.join(MODEL_DIR, "churn_model.pkl"))

@st.cache_resource(show_spinner=False)
def load_features():
    return joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))

@st.cache_resource(show_spinner=False)
def load_metrics():
    return joblib.load(os.path.join(MODEL_DIR, "metrics.pkl"))


def risk_badge(prob: float) -> str:
    """Return HTML badge string for a churn probability."""
    if prob >= 0.70:
        return f'<span style="background:#fee2e2;color:#991b1b;padding:3px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;">🔴 High Risk  {prob*100:.0f}%</span>'
    elif prob >= 0.40:
        return f'<span style="background:#fef3c7;color:#92400e;padding:3px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;">🟡 Medium Risk  {prob*100:.0f}%</span>'
    else:
        return f'<span style="background:#dcfce7;color:#166534;padding:3px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;">🟢 Low Risk  {prob*100:.0f}%</span>'


def section(title: str):
    st.markdown(f"""
    <div style='font-size:0.68rem;font-family:IBM Plex Mono,monospace;color:#aaa;
                text-transform:uppercase;letter-spacing:0.1em;
                border-bottom:1px solid #e5e4e0;padding-bottom:6px;margin-bottom:14px;'>
      {title}
    </div>""", unsafe_allow_html=True)


def page_header(title: str, subtitle: str):
    st.markdown(f"""
    <div style='margin-bottom:1.5rem;'>
      <h1 style='font-family:Plus Jakarta Sans,sans-serif;font-weight:700;font-size:1.6rem;
                  color:#1a1a2e;margin:0 0 4px;'>{title}</h1>
      <p style='font-family:IBM Plex Mono,monospace;font-size:0.8rem;color:#999;margin:0;'>{subtitle}</p>
    </div>""", unsafe_allow_html=True)


FEATURE_LABELS = {
    "tenure":          "Tenure (months)",
    "monthly_charge":  "Monthly Charge (₹)",
    "num_products":    "Number of Products",
    "support_calls":   "Support Calls (last 6mo)",
    "last_login_days": "Days Since Last Login",
    "contract_type":   "Contract Type",
    "payment_method":  "Payment Method",
    "paperless":       "Paperless Billing",
    "gender":          "Gender",
    "senior_citizen":  "Senior Citizen",
    "has_partner":     "Has Partner",
    "has_dependents":  "Has Dependents",
    "internet_svc":    "Internet Service",
    "online_security": "Online Security",
    "tech_support":    "Tech Support",
}
