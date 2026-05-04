"""
train.py  –  Train churn model and save artefacts to model/
Run once:  python model/train.py
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    roc_curve, average_precision_score
)
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import warnings
warnings.filterwarnings("ignore")

SEED = 42
MODEL_DIR = os.path.join(os.path.dirname(__file__))


# ── 1. Generate realistic synthetic dataset ───────────────────────────────────

def generate_dataset(n=5000, seed=SEED):
    rng = np.random.default_rng(seed)

    tenure         = rng.integers(1, 73, n)                           # months 1-72
    monthly_charge = rng.uniform(20, 120, n)
    num_products   = rng.integers(1, 6, n)
    support_calls  = rng.integers(0, 10, n)
    last_login_days= rng.integers(1, 180, n)
    contract_type  = rng.choice([0, 1, 2], n, p=[0.5, 0.3, 0.2])     # 0=M2M, 1=1yr, 2=2yr
    payment_method = rng.choice([0, 1, 2, 3], n)                      # 4 methods
    paperless      = rng.choice([0, 1], n, p=[0.4, 0.6])
    gender         = rng.choice([0, 1], n)
    senior_citizen = rng.choice([0, 1], n, p=[0.84, 0.16])
    has_partner    = rng.choice([0, 1], n, p=[0.52, 0.48])
    has_dependents = rng.choice([0, 1], n, p=[0.70, 0.30])
    internet_svc   = rng.choice([0, 1, 2], n, p=[0.21, 0.44, 0.35])  # 0=no,1=DSL,2=Fiber
    online_security= rng.choice([0, 1], n, p=[0.50, 0.50])
    tech_support   = rng.choice([0, 1], n, p=[0.50, 0.50])

    # Logistic churn probability with realistic drivers
    logit = (
        - 0.06 * tenure
        + 0.015 * monthly_charge
        + 0.25  * support_calls
        + 0.008 * last_login_days
        - 0.80  * contract_type          # longer contract → less churn
        + 0.40  * (internet_svc == 2)    # fiber → higher churn
        - 0.30  * online_security
        - 0.25  * tech_support
        + 0.20  * paperless
        + 0.15  * senior_citizen
        - 0.10  * has_partner
        - 1.50                            # intercept → ~20% base rate
        + rng.normal(0, 0.3, n)          # noise
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (rng.uniform(0, 1, n) < prob).astype(int)

    df = pd.DataFrame({
        "tenure":          tenure,
        "monthly_charge":  monthly_charge.round(2),
        "num_products":    num_products,
        "support_calls":   support_calls,
        "last_login_days": last_login_days,
        "contract_type":   contract_type,
        "payment_method":  payment_method,
        "paperless":       paperless,
        "gender":          gender,
        "senior_citizen":  senior_citizen,
        "has_partner":     has_partner,
        "has_dependents":  has_dependents,
        "internet_svc":    internet_svc,
        "online_security": online_security,
        "tech_support":    tech_support,
        "churn":           churn,
    })
    return df


# ── 2. Train ──────────────────────────────────────────────────────────────────

def train():
    print("Generating dataset …")
    df = generate_dataset(6000)

    # Save sample CSV for the batch-upload demo
    sample_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_customers.csv")
    df.drop(columns=["churn"]).sample(50, random_state=SEED).to_csv(sample_path, index=False)
    print(f"  Sample CSV saved → {sample_path}")

    FEATURES = [c for c in df.columns if c != "churn"]
    X = df[FEATURES]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}  |  Churn rate: {y.mean()*100:.1f}%")

    # Pipeline: scaler + GBM
    base = GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=20, random_state=SEED
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    CalibratedClassifierCV(base, cv=3, method="isotonic"))
    ])

    print("Training …")
    model.fit(X_train, y_train)

    # Metrics
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)
    auc    = roc_auc_score(y_test, y_prob)
    ap     = average_precision_score(y_test, y_prob)
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"\n  ROC-AUC : {auc:.4f}")
    print(f"  Avg Prec: {ap:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))

    # Feature importances (average across calibrated folds)
    calibrated_clf = model.named_steps["clf"]
    imp_array = np.mean([
        est.estimator.feature_importances_
        for est in calibrated_clf.calibrated_classifiers_
    ], axis=0)
    importances = pd.Series(imp_array, index=FEATURES).sort_values(ascending=False)

    # Cross-val
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"\n  5-fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Save artefacts
    joblib.dump(model,        os.path.join(MODEL_DIR, "churn_model.pkl"))
    joblib.dump(FEATURES,     os.path.join(MODEL_DIR, "feature_names.pkl"))
    joblib.dump({
        "auc":          auc,
        "avg_precision":ap,
        "fpr":          fpr.tolist(),
        "tpr":          tpr.tolist(),
        "thresholds":   thresholds.tolist(),
        "cm":           cm.tolist(),
        "cv_mean":      float(cv_scores.mean()),
        "cv_std":       float(cv_scores.std()),
        "importances":  importances.to_dict(),
        "n_train":      len(X_train),
        "n_test":       len(X_test),
        "churn_rate":   float(y.mean()),
        "y_test":       y_test.tolist(),
        "y_prob":       y_prob.tolist(),
    }, os.path.join(MODEL_DIR, "metrics.pkl"))

    print("\n✓ Artefacts saved to model/")
    return model


if __name__ == "__main__":
    train()
