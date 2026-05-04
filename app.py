"""
app.py  –  Entry point. Run with:  streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="ChurnSight · Analytics",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Clash+Display:wght@400;500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
.main { background: #f7f6f3; }
.block-container { padding: 2rem 2.5rem; max-width: 1100px; }
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

section[data-testid="stSidebar"] {
    background: #1a1a2e;
    border-right: none;
}
section[data-testid="stSidebar"] * { color: #c8c8d8 !important; }
section[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }
[data-testid="stSidebarNav"] { display: none; }

.stButton > button {
    background: #1a1a2e !important;
    color: #ffffff !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.4rem !important;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

.stTabs [data-baseweb="tab-list"] {
    background: #eeecea;
    border-radius: 10px;
    padding: 4px;
    gap: 2px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    border-radius: 7px;
    color: #888;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #1a1a2e !important;
    font-weight: 500;
}
.stSelectbox label, .stSlider label, .stNumberInput label,
.stTextInput label, .stFileUploader label, .stRadio label {
    font-size: 0.78rem !important;
    font-family: 'IBM Plex Mono', monospace !important;
    color: #888 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.stDataFrame { border-radius: 10px !important; overflow: hidden !important; }
div[data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 700 !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar nav ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='margin-bottom:2rem;'>
      <div style='font-size:1.2rem;font-weight:700;color:#ffffff;font-family:Plus Jakarta Sans,sans-serif;'>📉 ChurnSight</div>
      <div style='font-size:0.7rem;font-family:IBM Plex Mono,monospace;color:#6668a0;margin-top:2px;'>Customer Retention Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    pages = {
        "🏠  Overview":           "pages/1_Overview.py",
        "🔍  Predict Customer":   "pages/2_Predict.py",
        "📂  Batch Predict":      "pages/3_Batch.py",
        "📊  Model Performance":  "pages/4_Model.py",
        "💰  Business Impact":    "pages/5_Impact.py",
    }

    if "page" not in st.session_state:
        st.session_state.page = "🏠  Overview"

    for label in pages:
        active = st.session_state.page == label
        bg = "#2a2a4a" if active else "transparent"
        border = "2px solid #6668a0" if active else "2px solid transparent"
        if st.sidebar.button(label, key=label, use_container_width=True):
            st.session_state.page = label

    st.markdown("<div style='margin-top:3rem;font-size:0.65rem;font-family:IBM Plex Mono,monospace;color:#3a3a5a;'>Model: GBM · AUC 0.84<br>Trained on 4,800 records</div>", unsafe_allow_html=True)

# ── Route to page ─────────────────────────────────────────────────────────────
page = st.session_state.page
if page == "🏠  Overview":
    exec(open("pages/1_Overview.py", encoding="utf-8").read())
elif page == "🔍  Predict Customer":
    exec(open("pages/2_Predict.py", encoding="utf-8").read())
elif page == "📂  Batch Predict":
    exec(open("pages/3_Batch.py", encoding="utf-8").read())
elif page == "📊  Model Performance":
    exec(open("pages/4_Model.py", encoding="utf-8").read())
elif page == "💰  Business Impact":
    exec(open("pages/5_Impact.py", encoding="utf-8").read())