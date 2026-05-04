"""Page 3 – Batch churn prediction via CSV upload."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
from utils import load_model, load_features, risk_badge, section, page_header

model = load_model()
feats = load_features()

page_header("Batch Predict", "Upload a CSV of customers and score all of them at once")

# ── Instructions ──────────────────────────────────────────────────────────────
with st.expander("📋 Required CSV columns", expanded=False):
    st.markdown("""
    Your CSV must contain these columns (exact names, case-sensitive):

    | Column | Type | Description |
    |---|---|---|
    | `tenure` | int | Months as customer (1–72) |
    | `monthly_charge` | float | Monthly bill amount |
    | `num_products` | int | Number of products subscribed (1–5) |
    | `support_calls` | int | Support calls in last 6 months |
    | `last_login_days` | int | Days since last login |
    | `contract_type` | int | 0=Month-to-Month, 1=One Year, 2=Two Year |
    | `payment_method` | int | 0–3 (Electronic Check, Mailed Check, Bank Transfer, Credit Card) |
    | `paperless` | int | 1=Yes, 0=No |
    | `gender` | int | 1=Male, 0=Female |
    | `senior_citizen` | int | 1=Yes, 0=No |
    | `has_partner` | int | 1=Yes, 0=No |
    | `has_dependents` | int | 1=Yes, 0=No |
    | `internet_svc` | int | 0=None, 1=DSL, 2=Fiber |
    | `online_security` | int | 1=Yes, 0=No |
    | `tech_support` | int | 1=Yes, 0=No |
    """)

section("Upload customer data")

sample_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample_customers.csv")
with open(sample_path, "rb") as f:
    st.download_button(
        "⬇️ Download sample CSV (50 customers)",
        data=f,
        file_name="sample_customers.csv",
        mime="text/csv",
    )

uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded is None:
    # Auto-load sample for demo
    st.info("No file uploaded — showing predictions on the built-in sample dataset.")
    df_raw = pd.read_csv(sample_path)
    using_sample = True
else:
    df_raw = pd.read_csv(uploaded)
    using_sample = False

# ── Validate & predict ────────────────────────────────────────────────────────
missing = [c for c in feats if c not in df_raw.columns]
if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

df = df_raw.copy()
X  = df[feats].fillna(df[feats].median())
probs = model.predict_proba(X)[:, 1]

df["churn_probability"] = (probs * 100).round(1)
df["risk_segment"] = pd.cut(
    probs,
    bins=[-0.001, 0.40, 0.70, 1.0],
    labels=["Low", "Medium", "High"]
)

# ── Summary cards ─────────────────────────────────────────────────────────────
st.divider()
section("Batch summary")

total  = len(df)
high   = int((probs >= 0.70).sum())
medium = int(((probs >= 0.40) & (probs < 0.70)).sum())
low    = int((probs < 0.40).sum())
avg_p  = probs.mean() * 100

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Customers", f"{total:,}")
c2.metric("High Risk 🔴", f"{high:,}", delta=f"{high/total*100:.0f}%")
c3.metric("Medium Risk 🟡", f"{medium:,}", delta=f"{medium/total*100:.0f}%")
c4.metric("Low Risk 🟢", f"{low:,}", delta=f"{low/total*100:.0f}%")
c5.metric("Avg Churn Prob", f"{avg_p:.1f}%")

# ── Results table ─────────────────────────────────────────────────────────────
st.divider()
section("Scored customers — sorted by churn risk")

# Display columns
display_cols = ["churn_probability", "risk_segment"] + feats
df_display = df[display_cols].sort_values("churn_probability", ascending=False).reset_index(drop=True)
df_display.index = df_display.index + 1

# Color-code the risk segment column
def highlight_risk(val):
    if val == "High":   return "background-color: #fee2e2; color: #991b1b; font-weight:600"
    if val == "Medium": return "background-color: #fef3c7; color: #92400e; font-weight:600"
    return "background-color: #dcfce7; color: #166534; font-weight:600"

def highlight_prob(val):
    try:
        v = float(val)
        if v >= 70:   return "color: #ef4444; font-weight:700"
        if v >= 40:   return "color: #f59e0b; font-weight:700"
        return "color: #22c55e; font-weight:600"
    except: return ""

styled = (
    df_display.style
    .applymap(highlight_risk, subset=["risk_segment"])
    .applymap(highlight_prob, subset=["churn_probability"])
    .format({"churn_probability": "{:.1f}%"})
)

st.dataframe(styled, use_container_width=True, height=420)

# ── Download results ──────────────────────────────────────────────────────────
st.divider()
section("Export results")

csv_out = df_display.to_csv(index=True).encode("utf-8")
st.download_button(
    "⬇️ Download scored results CSV",
    data=csv_out,
    file_name="churn_predictions.csv",
    mime="text/csv",
    use_container_width=True,
)

# ── High-risk segment detail ──────────────────────────────────────────────────
if high > 0:
    st.divider()
    section(f"High-risk customer details ({high} customers)")
    df_high = df_display[df_display["risk_segment"] == "High"][
        ["churn_probability", "tenure", "monthly_charge", "support_calls", "contract_type", "internet_svc"]
    ]
    st.dataframe(df_high.style.format({"churn_probability": "{:.1f}%"}), use_container_width=True)

    avg_tenure_hr = df[df["risk_segment"] == "High"]["tenure"].mean()
    avg_charge_hr = df[df["risk_segment"] == "High"]["monthly_charge"].mean()

    st.markdown(f"""
    <div style='background:#fff7ed;border:1px solid #fed7aa;border-radius:10px;
                 padding:0.9rem 1.1rem;font-size:0.85rem;color:#7c2d12;margin-top:0.5rem;'>
      <b>High-risk profile:</b> Average tenure {avg_tenure_hr:.0f} months ·
      Average monthly charge ₹{avg_charge_hr:.0f} ·
      Recommend immediate outreach for all {high} customers in this segment.
    </div>""", unsafe_allow_html=True)
