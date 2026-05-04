# 📉 ChurnSight — Customer Churn Prediction App

A production-grade churn prediction web app built with Streamlit, Scikit-learn, and Matplotlib.

## Features

| Page | What it does |
|---|---|
| 🏠 Overview | KPI cards, probability distribution, feature importance |
| 🔍 Predict Customer | Form → instant churn probability + gauge + recommendations |
| 📂 Batch Predict | Upload CSV → scored results table → download |
| 📊 Model Performance | ROC curve, confusion matrix, precision-recall thresholds |
| 💰 Business Impact | Calculator: your customers + ARPU → ₹ saved annually |

**Model:** Gradient Boosting + Isotonic Calibration · ROC-AUC 0.84 · 5-fold CV 0.82

---

## Setup (Local)

```bash
# 1. Clone/download this folder
cd churn_app

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (one-time, takes ~30 seconds)
python model/train.py

# 5. Run the app
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## Project Structure

```
churn_app/
├── app.py                    ← Main entry point + navigation
├── utils.py                  ← Shared helpers (load model, badges, headers)
├── requirements.txt
├── README.md
│
├── model/
│   ├── train.py              ← Generate data, train model, save artefacts
│   ├── churn_model.pkl       ← Trained pipeline (created by train.py)
│   ├── feature_names.pkl     ← Feature list (created by train.py)
│   └── metrics.pkl           ← Eval metrics + ROC data (created by train.py)
│
├── pages/
│   ├── 1_Overview.py         ← Dashboard KPIs + charts
│   ├── 2_Predict.py          ← Single customer prediction form
│   ├── 3_Batch.py            ← CSV upload + batch scoring
│   ├── 4_Model.py            ← Model evaluation charts
│   └── 5_Impact.py           ← Business impact calculator
│
└── data/
    └── sample_customers.csv  ← 50-row sample for batch demo (created by train.py)
```

---

## Deploy Free on Streamlit Community Cloud

1. Push this entire folder to a **GitHub repo**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select repo → set **Main file: `app.py`**
4. Click **Deploy**

> **Important:** The model artefacts (`*.pkl`) must be committed to GitHub too.
> Run `python model/train.py` locally first, then commit all `.pkl` files before deploying.

Your live URL: `https://<username>-churnsight-app-<hash>.streamlit.app`

---

## Using Your Own Data

Replace the synthetic dataset by editing `model/train.py`:

```python
# Instead of generate_dataset(), load your real data:
df = pd.read_csv("your_data.csv")

# Make sure it has a 'churn' column (1=churned, 0=stayed)
# and the same feature columns listed in FEATURES
```

Then retrain: `python model/train.py`

---

## Tech Stack

- **Frontend:** Streamlit
- **ML:** Scikit-learn (Gradient Boosting + Calibration)
- **Data:** Pandas, NumPy
- **Visualisation:** Matplotlib
- **Serialisation:** Joblib
