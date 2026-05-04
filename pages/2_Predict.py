"""Page 2 – Predict churn for a single customer."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from utils import load_model, load_features, risk_badge, section, page_header, FEATURE_LABELS

model  = load_model()
feats  = load_features()

page_header("Predict Single Customer", "Enter customer attributes to get an instant churn probability")

st.markdown("<br>", unsafe_allow_html=True)

with st.form("predict_form"):
    section("Customer profile")

    c1, c2, c3 = st.columns(3)

    with c1:
        tenure          = st.slider("Tenure (months)", 1, 72, 12)
        monthly_charge  = st.number_input("Monthly Charge (₹)", 20.0, 120.0, 65.0, step=5.0)
        num_products    = st.selectbox("Number of Products", [1, 2, 3, 4, 5], index=1)
        support_calls   = st.slider("Support Calls (last 6 months)", 0, 10, 2)
        last_login_days = st.slider("Days Since Last Login", 1, 180, 30)

    with c2:
        contract_type  = st.selectbox("Contract Type", ["Month-to-Month", "One Year", "Two Year"])
        payment_method = st.selectbox("Payment Method", ["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"])
        internet_svc   = st.selectbox("Internet Service", ["No Service", "DSL", "Fiber Optic"])
        online_security= st.selectbox("Online Security", ["No", "Yes"])
        tech_support   = st.selectbox("Tech Support", ["No", "Yes"])

    with c3:
        gender         = st.radio("Gender", ["Male", "Female"])
        senior_citizen = st.radio("Senior Citizen", ["No", "Yes"])
        has_partner    = st.radio("Has Partner", ["No", "Yes"])
        has_dependents = st.radio("Has Dependents", ["No", "Yes"])
        paperless      = st.radio("Paperless Billing", ["No", "Yes"])

    submitted = st.form_submit_button("⚡ Predict Churn Risk", use_container_width=True)

if submitted:
    # Encode inputs
    contract_map  = {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}
    payment_map   = {"Electronic Check": 0, "Mailed Check": 1, "Bank Transfer": 2, "Credit Card": 3}
    internet_map  = {"No Service": 0, "DSL": 1, "Fiber Optic": 2}

    input_dict = {
        "tenure":          tenure,
        "monthly_charge":  monthly_charge,
        "num_products":    num_products,
        "support_calls":   support_calls,
        "last_login_days": last_login_days,
        "contract_type":   contract_map[contract_type],
        "payment_method":  payment_map[payment_method],
        "paperless":       1 if paperless == "Yes" else 0,
        "gender":          1 if gender == "Male" else 0,
        "senior_citizen":  1 if senior_citizen == "Yes" else 0,
        "has_partner":     1 if has_partner == "Yes" else 0,
        "has_dependents":  1 if has_dependents == "Yes" else 0,
        "internet_svc":    internet_map[internet_svc],
        "online_security": 1 if online_security == "Yes" else 0,
        "tech_support":    1 if tech_support == "Yes" else 0,
    }

    X = pd.DataFrame([input_dict])[feats]
    prob = float(model.predict_proba(X)[0, 1])

    st.divider()
    section("Prediction result")

    r1, r2, r3 = st.columns([1.2, 1, 1])

    with r1:
        st.markdown(f"""
        <div style='background:#f9f9f7;border:1px solid #e5e4e0;border-radius:12px;
                     padding:1.5rem;text-align:center;'>
          <div style='font-size:0.7rem;font-family:IBM Plex Mono,monospace;
                       color:#aaa;text-transform:uppercase;letter-spacing:0.1em;
                       margin-bottom:0.6rem;'>Churn Probability</div>
          <div style='font-size:3rem;font-weight:700;color:#1a1a2e;line-height:1;
                       margin-bottom:0.6rem;'>{prob*100:.1f}%</div>
          {risk_badge(prob)}
        </div>""", unsafe_allow_html=True)

    with r2:
        # Gauge chart
        fig, ax = plt.subplots(figsize=(3, 2.2), subplot_kw=dict(aspect="equal"))
        fig.patch.set_facecolor("#f9f9f7")
        ax.set_facecolor("#f9f9f7")

        theta_start, theta_end = np.pi, 0
        theta_val = np.pi * (1 - prob)

        # Background arc
        theta = np.linspace(np.pi, 0, 100)
        ax.plot(np.cos(theta), np.sin(theta), color="#e5e4e0", linewidth=12, solid_capstyle="round")

        # Value arc
        theta_v = np.linspace(np.pi, np.pi * (1 - prob), 100)
        arc_color = "#ef4444" if prob >= 0.70 else "#f59e0b" if prob >= 0.40 else "#22c55e"
        ax.plot(np.cos(theta_v), np.sin(theta_v), color=arc_color, linewidth=12, solid_capstyle="round")

        # Needle
        ax.annotate("", xy=(0.62 * np.cos(theta_val), 0.62 * np.sin(theta_val)),
                    xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#1a1a2e", lw=2))
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.3, 1.2)
        ax.axis("off")
        fig.tight_layout(pad=0)
        st.pyplot(fig, use_container_width=True)

    with r3:
        # Risk factors summary
        risk_factors = []
        if tenure < 12:         risk_factors.append("⚠️ Short tenure (<12mo)")
        if support_calls >= 4:  risk_factors.append("⚠️ High support calls")
        if contract_type == "Month-to-Month": risk_factors.append("⚠️ M2M contract")
        if internet_svc == "Fiber Optic":     risk_factors.append("⚠️ Fiber optic service")
        if last_login_days > 60:risk_factors.append("⚠️ Low engagement")
        if monthly_charge > 90: risk_factors.append("⚠️ High monthly charge")
        if online_security == "No": risk_factors.append("ℹ️ No security add-on")
        if tech_support == "No":    risk_factors.append("ℹ️ No tech support")

        protect_factors = []
        if tenure >= 24:         protect_factors.append("✅ Long tenure")
        if contract_type in ["One Year","Two Year"]: protect_factors.append("✅ Committed contract")
        if online_security=="Yes":protect_factors.append("✅ Has security add-on")
        if tech_support == "Yes": protect_factors.append("✅ Has tech support")
        if support_calls <= 1:    protect_factors.append("✅ Low support calls")

        st.markdown("**Risk factors**")
        if risk_factors:
            for r in risk_factors[:5]:
                st.markdown(f"<div style='font-size:0.82rem;margin-bottom:2px;'>{r}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='font-size:0.82rem;color:#22c55e;'>None detected</div>", unsafe_allow_html=True)

        if protect_factors:
            st.markdown("**Protective factors**")
            for p in protect_factors[:4]:
                st.markdown(f"<div style='font-size:0.82rem;margin-bottom:2px;'>{p}</div>", unsafe_allow_html=True)

    # Recommendation
    st.markdown("<br>", unsafe_allow_html=True)
    section("Recommended action")

    if prob >= 0.70:
        msg = "🔴 <b>Immediate intervention required.</b> Assign this customer to a retention specialist. Consider a personalised discount offer, contract upgrade incentive, or proactive outreach within 48 hours."
        bg, border = "#fee2e2", "#fca5a5"
    elif prob >= 0.40:
        msg = "🟡 <b>Monitor closely.</b> Enrol this customer in an automated re-engagement campaign. Offer a loyalty reward or feature upgrade on next contact. Review in 2 weeks."
        bg, border = "#fef3c7", "#fcd34d"
    else:
        msg = "🟢 <b>Low risk.</b> No immediate action needed. Continue standard engagement. Consider upsell opportunities given the stable relationship."
        bg, border = "#dcfce7", "#86efac"

    st.markdown(f"""
    <div style='background:{bg};border:1px solid {border};border-radius:10px;
                 padding:1rem 1.2rem;font-size:0.88rem;color:#1a1a2e;'>
      {msg}
    </div>""", unsafe_allow_html=True)
