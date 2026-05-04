"""Page 4 – Model performance: ROC, confusion matrix, calibration."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import confusion_matrix
from utils import load_metrics, section, page_header

metrics = load_metrics()

page_header("Model Performance", "Evaluation metrics for the Gradient Boosting churn classifier")

# ── Top metrics ───────────────────────────────────────────────────────────────
auc = metrics["auc"]
ap  = metrics["avg_precision"]
cv  = metrics["cv_mean"]
cvs = metrics["cv_std"]

y_test = np.array(metrics["y_test"])
y_prob = np.array(metrics["y_prob"])
y_pred = (y_prob >= 0.50).astype(int)

tn, fp, fn, tp = np.array(metrics["cm"]).ravel()
precision = tp / (tp + fp) if (tp + fp) else 0
recall    = tp / (tp + fn) if (tp + fn) else 0
f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
accuracy  = (tp + tn) / (tp + tn + fp + fn)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("ROC-AUC",   f"{auc:.4f}")
c2.metric("Avg Precision", f"{ap:.4f}")
c3.metric("F1-Score",  f"{f1:.4f}")
c4.metric("Recall",    f"{recall:.4f}")
c5.metric("5-fold CV", f"{cv:.4f} ±{cvs:.4f}")

st.divider()

# ── ROC curve + Confusion matrix ──────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    section("ROC curve")
    fpr = np.array(metrics["fpr"])
    tpr = np.array(metrics["tpr"])

    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafaf8")

    ax.plot(fpr, tpr, color="#1a1a2e", linewidth=2, label=f"GBM (AUC = {auc:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#1a1a2e")
    ax.plot([0, 1], [0, 1], "--", color="#ccc", linewidth=1, label="Random classifier")
    ax.set_xlabel("False Positive Rate", fontsize=9, color="#666")
    ax.set_ylabel("True Positive Rate", fontsize=9, color="#666")
    ax.legend(fontsize=8.5, framealpha=0.6)
    ax.tick_params(colors="#aaa", labelsize=8)
    for spine in ax.spines.values(): spine.set_edgecolor("#e5e4e0")
    ax.grid(alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

with col2:
    section("Confusion matrix (threshold = 0.50)")
    cm_vals = np.array([[tn, fp], [fn, tp]])

    fig2, ax2 = plt.subplots(figsize=(4, 3.4))
    fig2.patch.set_facecolor("#ffffff")
    ax2.set_facecolor("#ffffff")

    im = ax2.imshow(cm_vals, cmap="Blues", aspect="auto")

    labels_r = ["Actual: Stay", "Actual: Churn"]
    labels_c = ["Pred: Stay", "Pred: Churn"]
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(labels_c, fontsize=9)
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(labels_r, fontsize=9)

    cell_labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            v = cm_vals[i, j]
            ax2.text(j, i, f"{cell_labels[i][j]}\n{v:,}",
                     ha="center", va="center", fontsize=11, fontweight="600",
                     color="white" if v > cm_vals.max() * 0.5 else "#333")

    plt.colorbar(im, ax=ax2, shrink=0.8)
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)

st.divider()

# ── Precision-Recall at different thresholds ──────────────────────────────────
section("Precision, Recall & F1 across decision thresholds")

thresholds = np.linspace(0.10, 0.90, 50)
precisions, recalls, f1s = [], [], []
for t in thresholds:
    yp = (y_prob >= t).astype(int)
    _tn, _fp, _fn, _tp = confusion_matrix(y_test, yp, labels=[0,1]).ravel()
    p = _tp / (_tp + _fp) if (_tp + _fp) else 0
    r = _tp / (_tp + _fn) if (_tp + _fn) else 0
    f = 2 * p * r / (p + r) if (p + r) else 0
    precisions.append(p); recalls.append(r); f1s.append(f)

fig3, ax3 = plt.subplots(figsize=(8, 3.2))
fig3.patch.set_facecolor("#ffffff")
ax3.set_facecolor("#fafaf8")

ax3.plot(thresholds, precisions, color="#1a1a2e",  linewidth=2, label="Precision")
ax3.plot(thresholds, recalls,    color="#0284c7",  linewidth=2, label="Recall")
ax3.plot(thresholds, f1s,        color="#16a34a",  linewidth=2, label="F1-Score")
ax3.axvline(0.50, color="#e5e4e0", linewidth=1.5, linestyle="--", label="Default threshold (0.50)")

best_f1_idx = int(np.argmax(f1s))
ax3.axvline(thresholds[best_f1_idx], color="#f59e0b", linewidth=1.2, linestyle=":",
            label=f"Best F1 threshold ({thresholds[best_f1_idx]:.2f})")

ax3.set_xlabel("Decision Threshold", fontsize=9, color="#666")
ax3.set_ylabel("Score", fontsize=9, color="#666")
ax3.legend(fontsize=8.5, framealpha=0.6, ncol=3)
ax3.set_xlim(0.10, 0.90); ax3.set_ylim(0, 1)
ax3.tick_params(colors="#aaa", labelsize=8)
for spine in ax3.spines.values(): spine.set_edgecolor("#e5e4e0")
ax3.grid(alpha=0.3, linewidth=0.5)
fig3.tight_layout()
st.pyplot(fig3, use_container_width=True)

# Insight
best_t = thresholds[best_f1_idx]
st.markdown(f"""
<div style='background:#f0fdf4;border-left:3px solid #16a34a;border-radius:0 8px 8px 0;
             padding:0.8rem 1rem;font-size:0.85rem;color:#14532d;margin-top:0.5rem;'>
  <b>Threshold tip:</b> The default threshold of 0.50 maximises precision.
  If your goal is to <i>catch as many churners as possible</i> (higher recall),
  lower the threshold to ~{best_t:.2f} where F1-score peaks.
  This is especially valuable when the cost of missing a churner exceeds the cost of a false alarm.
</div>""", unsafe_allow_html=True)

st.divider()

# ── Feature importance bar chart ──────────────────────────────────────────────
section("Feature importance (GBM)")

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

imp = {LABELS.get(k, k): v for k, v in metrics["importances"].items()}
imp_series = pd.Series(imp).sort_values()

fig4, ax4 = plt.subplots(figsize=(8, 4.5))
fig4.patch.set_facecolor("#ffffff")
ax4.set_facecolor("#fafaf8")

palette = ["#1a1a2e" if v >= imp_series.quantile(0.66)
           else "#6668a0" if v >= imp_series.quantile(0.33)
           else "#c8c8d8"
           for v in imp_series.values]

bars = ax4.barh(imp_series.index, imp_series.values, color=palette, height=0.65)
ax4.set_xlabel("Importance", fontsize=9, color="#666")
ax4.tick_params(axis="y", labelsize=9, colors="#444")
ax4.tick_params(axis="x", labelsize=8, colors="#aaa")
for spine in ["top", "right", "bottom"]: ax4.spines[spine].set_visible(False)
ax4.spines["left"].set_edgecolor("#e5e4e0")
ax4.grid(axis="x", alpha=0.3, linewidth=0.5)
for bar in bars:
    ax4.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height() / 2,
             f"{bar.get_width():.4f}", va="center", fontsize=8, color="#999")
fig4.tight_layout()
st.pyplot(fig4, use_container_width=True)
