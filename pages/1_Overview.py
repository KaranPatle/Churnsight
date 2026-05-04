"""Page 1 – Overview KPI dashboard."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from utils import load_model, load_features, load_metrics, section, page_header

model   = load_model()
metrics = load_metrics()
feats   = load_features()

page_header("Customer Churn Overview", "Aggregate risk summary across your customer base")

# ── KPI row ───────────────────────────────────────────────────────────────────
churn_rate = metrics["churn_rate"]
n_test     = metrics["n_test"]
auc        = metrics["auc"]
cv_mean    = metrics["cv_mean"]

at_risk_pct  = sum(1 for p in metrics["y_prob"] if p >= 0.40) / len(metrics["y_prob"])
high_risk_pct= sum(1 for p in metrics["y_prob"] if p >= 0.70) / len(metrics["y_prob"])

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Overall Churn Rate", f"{churn_rate*100:.1f}%", delta=None)
    st.caption("Across training population")
with c2:
    st.metric("At-Risk Customers", f"{at_risk_pct*100:.1f}%", delta=None)
    st.caption("Predicted prob >= 40%")
with c3:
    st.metric("High-Risk Customers", f"{high_risk_pct*100:.1f}%", delta=None)
    st.caption("Predicted prob >= 70%")
with c4:
    st.metric("Model ROC-AUC", f"{auc:.3f}", delta=None)
    st.caption(f"CV: {cv_mean:.3f} ± {metrics['cv_std']:.3f}")

st.divider()

# ── Charts row ────────────────────────────────────────────────────────────────
col_a, col_b = st.columns(2)

# Churn probability distribution
with col_a:
    section("Predicted churn probability distribution")
    probs = np.array(metrics["y_prob"])
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafaf8")

    bins = np.linspace(0, 1, 26)
    colors = []
    for left, right in zip(bins[:-1], bins[1:]):
        mid = (left + right) / 2
        if mid >= 0.70:   colors.append("#ef4444")
        elif mid >= 0.40: colors.append("#f59e0b")
        else:             colors.append("#22c55e")

    n_vals, _, patches = ax.hist(probs, bins=bins, edgecolor="white", linewidth=0.5)
    for patch, col in zip(patches, colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)

    ax.axvline(0.40, color="#f59e0b", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.axvline(0.70, color="#ef4444", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.set_xlabel("Churn probability", fontsize=9, color="#666")
    ax.set_ylabel("Count", fontsize=9, color="#666")
    ax.tick_params(colors="#aaa", labelsize=8)
    for spine in ax.spines.values(): spine.set_edgecolor("#e5e4e0")

    legend_patches = [
        mpatches.Patch(color="#22c55e", alpha=0.85, label="Low (<40%)"),
        mpatches.Patch(color="#f59e0b", alpha=0.85, label="Medium (40-70%)"),
        mpatches.Patch(color="#ef4444", alpha=0.85, label="High (>=70%)"),
    ]
    ax.legend(handles=legend_patches, fontsize=7.5, framealpha=0.6)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

# Risk segment donut
with col_b:
    section("Risk segment breakdown")
    low    = sum(1 for p in metrics["y_prob"] if p < 0.40)
    medium = sum(1 for p in metrics["y_prob"] if 0.40 <= p < 0.70)
    high   = sum(1 for p in metrics["y_prob"] if p >= 0.70)
    total  = low + medium + high

    fig2, ax2 = plt.subplots(figsize=(4, 3))
    fig2.patch.set_facecolor("#ffffff")
    ax2.set_facecolor("#ffffff")

    sizes  = [low, medium, high]
    colors = ["#22c55e", "#f59e0b", "#ef4444"]
    labels = [f"Low\n{low/total*100:.0f}%", f"Medium\n{medium/total*100:.0f}%", f"High\n{high/total*100:.0f}%"]
    wedges, texts = ax2.pie(sizes, colors=colors, startangle=90,
                             wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2))
    ax2.legend(wedges, [f"Low ({low:,})", f"Medium ({medium:,})", f"High ({high:,})"],
               loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8, framealpha=0)
    ax2.set_title("", pad=0)
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)

st.divider()

# ── Feature importance summary ────────────────────────────────────────────────
section("Top churn drivers (feature importance)")

importances = metrics["importances"]
imp_series  = pd.Series(importances).sort_values(ascending=True).tail(10)

LABELS = {
    "tenure": "Tenure", "monthly_charge": "Monthly Charge",
    "num_products": "Num Products", "support_calls": "Support Calls",
    "last_login_days": "Days Since Login", "contract_type": "Contract Type",
    "payment_method": "Payment Method", "paperless": "Paperless Billing",
    "gender": "Gender", "senior_citizen": "Senior Citizen",
    "has_partner": "Has Partner", "has_dependents": "Has Dependents",
    "internet_svc": "Internet Service", "online_security": "Online Security",
    "tech_support": "Tech Support",
}
imp_series.index = [LABELS.get(i, i) for i in imp_series.index]

fig3, ax3 = plt.subplots(figsize=(7, 3.5))
fig3.patch.set_facecolor("#ffffff")
ax3.set_facecolor("#fafaf8")

bars = ax3.barh(imp_series.index, imp_series.values, color="#1a1a2e", alpha=0.80, height=0.6)
ax3.set_xlabel("Importance score", fontsize=9, color="#666")
ax3.tick_params(axis="y", labelsize=8.5, colors="#444")
ax3.tick_params(axis="x", labelsize=8, colors="#aaa")
for spine in ["top", "right", "bottom"]: ax3.spines[spine].set_visible(False)
ax3.spines["left"].set_edgecolor("#e5e4e0")
ax3.grid(axis="x", alpha=0.3, linewidth=0.5)

for bar in bars:
    ax3.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
             f"{bar.get_width():.3f}", va="center", fontsize=7.5, color="#888")

fig3.tight_layout()
st.pyplot(fig3, use_container_width=True)

st.markdown("""
<div style='background:#f0f9ff;border-left:3px solid #0284c7;border-radius:0 8px 8px 0;
             padding:0.8rem 1rem;font-size:0.85rem;color:#0c4a6e;margin-top:0.5rem;'>
  <b>Key insight:</b> Tenure, Support Calls, and Monthly Charge are the strongest churn drivers.
  Customers on month-to-month contracts with high support calls and &lt;12 months tenure
  are 3x more likely to churn. Consider targeted retention offers for this segment.
</div>
""", unsafe_allow_html=True)
