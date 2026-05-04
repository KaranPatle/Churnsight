"""Page 5 – Business Impact Calculator: translate model accuracy into ₹ saved."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from utils import load_metrics, section, page_header

metrics = load_metrics()

page_header("Business Impact Calculator",
            "Translate model predictions into revenue saved and ROI for your company")

st.markdown("""
<div style='background:#f0f9ff;border-left:3px solid #0284c7;border-radius:0 8px 8px 0;
             padding:0.9rem 1.1rem;font-size:0.86rem;color:#0c4a6e;margin-bottom:1.5rem;'>
  <b>How this works:</b> Enter your company's real numbers below.
  The calculator uses the model's recall and precision to estimate how many churners
  would be identified and saved, then converts that into annual revenue impact.
</div>
""", unsafe_allow_html=True)

# ── Inputs ────────────────────────────────────────────────────────────────────
section("Your company parameters")

c1, c2 = st.columns(2)
with c1:
    total_customers = st.number_input(
        "Total active customers", min_value=100, max_value=10_000_000,
        value=10_000, step=500
    )
    arpu = st.number_input(
        "Average revenue per user per month (₹)", min_value=100, max_value=50_000,
        value=800, step=100
    )
    churn_rate_pct = st.slider(
        "Your current monthly churn rate (%)", min_value=1.0, max_value=30.0,
        value=5.0, step=0.5
    )

with c2:
    retention_cost = st.number_input(
        "Cost per retention attempt (₹)", min_value=0, max_value=10_000,
        value=200, step=50,
        help="Discount, gift, call centre cost etc. per customer you try to retain"
    )
    retention_success_pct = st.slider(
        "Retention success rate (%)", min_value=5, max_value=80, value=35,
        help="What % of at-risk customers you successfully retain after outreach"
    )
    threshold = st.slider(
        "Model decision threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05,
        help="Lower = catch more churners (higher recall), but more false positives"
    )

# ── Compute at chosen threshold ───────────────────────────────────────────────
y_test = np.array(metrics["y_test"])
y_prob = np.array(metrics["y_prob"])
y_pred = (y_prob >= threshold).astype(int)

from sklearn.metrics import confusion_matrix
tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
recall    = tp / (tp + fn) if (tp + fn) else 0
precision = tp / (tp + fp) if (tp + fp) else 0

# Scale to company size
monthly_churners       = total_customers * (churn_rate_pct / 100)
annual_churners        = monthly_churners * 12

churners_identified    = annual_churners * recall
false_positives_annual = (total_customers - annual_churners) * (fp / (fp + tn) if (fp + tn) else 0)
total_contacted        = churners_identified + false_positives_annual

revenue_per_customer   = arpu * 12   # annual
revenue_at_risk        = annual_churners * revenue_per_customer

churners_saved         = churners_identified * (retention_success_pct / 100)
revenue_saved          = churners_saved * revenue_per_customer

total_retention_cost   = total_contacted * retention_cost
net_revenue_saved      = revenue_saved - total_retention_cost
roi_pct                = (net_revenue_saved / total_retention_cost * 100) if total_retention_cost else 0

# ── KPI cards ─────────────────────────────────────────────────────────────────
st.divider()
section("Annual business impact")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Annual Revenue at Risk",  f"₹{revenue_at_risk/1e5:.1f}L")
    st.caption(f"{annual_churners:,.0f} churners × ₹{revenue_per_customer:,}/yr")
with col2:
    st.metric("Revenue Saved by Model",  f"₹{revenue_saved/1e5:.1f}L",
              delta=f"Net ₹{net_revenue_saved/1e5:.1f}L after costs")
    st.caption(f"{churners_saved:,.0f} customers retained")
with col3:
    st.metric("ROI on Retention Spend",  f"{roi_pct:.0f}%",
              delta="positive" if roi_pct > 0 else "negative")
    st.caption(f"Total spend: ₹{total_retention_cost/1e5:.1f}L")

st.markdown("<br>", unsafe_allow_html=True)

col4, col5, col6 = st.columns(3)
with col4:
    st.metric("Churners Identified",  f"{churners_identified:,.0f}",
              delta=f"Recall: {recall*100:.1f}%")
with col5:
    st.metric("False Positives / yr", f"{false_positives_annual:,.0f}",
              delta=f"Precision: {precision*100:.1f}%")
with col6:
    st.metric("Customers Contacted",  f"{total_contacted:,.0f}")

# ── Sensitivity: Revenue saved vs threshold ───────────────────────────────────
st.divider()
section("Revenue saved across decision thresholds")

ts = np.linspace(0.10, 0.90, 40)
rev_saved_list, net_saved_list = [], []

for t in ts:
    yp = (y_prob >= t).astype(int)
    _tn, _fp, _fn, _tp = confusion_matrix(y_test, yp, labels=[0, 1]).ravel()
    _recall = _tp / (_tp + _fn) if (_tp + _fn) else 0
    _fp_r   = _fp / (_fp + _tn) if (_fp + _tn) else 0
    _ci     = annual_churners * _recall
    _fpi    = (total_customers - annual_churners) * _fp_r
    _rs     = _ci * (retention_success_pct / 100) * revenue_per_customer
    _cost   = (_ci + _fpi) * retention_cost
    rev_saved_list.append(_rs / 1e5)
    net_saved_list.append((_rs - _cost) / 1e5)

fig, ax = plt.subplots(figsize=(8, 3.5))
fig.patch.set_facecolor("#ffffff")
ax.set_facecolor("#fafaf8")

ax.fill_between(ts, net_saved_list, alpha=0.10, color="#16a34a")
ax.plot(ts, rev_saved_list, color="#1a1a2e",  linewidth=2, label="Gross revenue saved (₹L)")
ax.plot(ts, net_saved_list, color="#16a34a", linewidth=2, label="Net revenue saved after costs (₹L)")
ax.axvline(threshold, color="#f59e0b", linewidth=1.5, linestyle="--",
           label=f"Current threshold ({threshold:.2f})")
ax.axhline(0, color="#e5e4e0", linewidth=0.8)

ax.set_xlabel("Decision Threshold", fontsize=9, color="#666")
ax.set_ylabel("₹ Lakhs", fontsize=9, color="#666")
ax.legend(fontsize=8.5, framealpha=0.6)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('₹%.0fL'))
ax.tick_params(colors="#aaa", labelsize=8)
for spine in ax.spines.values(): spine.set_edgecolor("#e5e4e0")
ax.grid(alpha=0.3, linewidth=0.5)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)

# ── With vs Without model comparison ─────────────────────────────────────────
st.divider()
section("With model vs without model (random outreach)")

random_recall   = churn_rate_pct / 100
random_rs       = annual_churners * random_recall * (retention_success_pct/100) * revenue_per_customer
random_cost     = total_customers * (churn_rate_pct/100) * retention_cost
random_net      = random_rs - random_cost

comparison = {
    "Strategy":        ["No Outreach", "Random Outreach (no model)", "With ChurnSight Model"],
    "Revenue Saved (₹L)": [0, round(random_rs/1e5, 1), round(revenue_saved/1e5, 1)],
    "Cost (₹L)":       [0, round(random_cost/1e5, 1), round(total_retention_cost/1e5, 1)],
    "Net Benefit (₹L)":[0, round(random_net/1e5, 1), round(net_revenue_saved/1e5, 1)],
    "ROI":             ["–", f"{(random_net/random_cost*100):.0f}%" if random_cost else "–",
                        f"{roi_pct:.0f}%"],
}

import pandas as pd
df_comp = pd.DataFrame(comparison)

def highlight_row(row):
    if row["Strategy"] == "With ChurnSight Model":
        return ["background-color:#dcfce7;font-weight:600"] * len(row)
    return [""] * len(row)

st.dataframe(df_comp.style.apply(highlight_row, axis=1), use_container_width=True, hide_index=True)

# Summary callout
lift_vs_random = (net_revenue_saved - random_net) / 1e5 if net_revenue_saved > random_net else 0
st.markdown(f"""
<div style='background:#f0fdf4;border:1px solid #86efac;border-radius:10px;
             padding:1rem 1.2rem;font-size:0.88rem;color:#14532d;margin-top:0.5rem;'>
  <b>Bottom line:</b> Using ChurnSight saves an estimated
  <b>₹{net_revenue_saved/1e5:.1f}L net per year</b> for a {total_customers:,}-customer base
  at your current parameters — <b>₹{lift_vs_random:.1f}L more</b> than random outreach.
  Adjust the sliders above to model your exact scenario.
</div>""", unsafe_allow_html=True)
