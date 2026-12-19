"""Streamlit demo: score card transactions with the trained fraud model and explore the alert threshold."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import streamlit as st

st.set_page_config(page_title="Card fraud screening", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
    .stApp { background: radial-gradient(1200px 600px at 80% -10%, #12315a 0%, #0a1830 55%); }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 2.2rem; max-width: 1180px; }

    /* hero */
    .hero-title { font-size: clamp(2.4rem, 5vw, 3.8rem); font-weight: 700; line-height: 1.04;
                  letter-spacing: -0.03em; color: #F4F8FD; margin: 0.4rem 0 0.9rem 0; }
    .hero-sub { color: #9FB0C8; font-size: 1.02rem; max-width: 640px; line-height: 1.55; margin-bottom: 1.1rem; }
    .chip { display: inline-block; padding: 0.38rem 0.95rem; margin: 0 0.5rem 0.4rem 0; border-radius: 999px;
            font-size: 0.82rem; font-weight: 500; color: #EAF0F8; background: #1B6F85; border: 1px solid #2B8CA8; }
    .chip.ghost { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.12); color: #C9D6E8; }

    /* headings */
    h2, h3 { font-weight: 600 !important; letter-spacing: -0.02em; color: #F4F8FD; }

    /* glass cards for metrics */
    [data-testid="stMetric"] { background: linear-gradient(160deg, rgba(255,255,255,0.055), rgba(255,255,255,0.015));
        border: 1px solid rgba(255,255,255,0.09); border-radius: 18px; padding: 1.05rem 1.2rem;
        box-shadow: 0 8px 28px rgba(2, 8, 20, 0.35); }
    [data-testid="stMetricLabel"] p { color: #9FB0C8; font-size: 0.85rem; font-weight: 500; }
    [data-testid="stMetricValue"] { color: #F4F8FD; font-weight: 700; letter-spacing: -0.02em; }

    /* sidebar */
    section[data-testid="stSidebar"] { background: rgba(10, 24, 48, 0.92); border-right: 1px solid rgba(255,255,255,0.07); }
    section[data-testid="stSidebar"] h2 { font-size: 1.05rem; }

    /* inputs, expanders, tables */
    div[data-testid="stExpander"] { border: 1px solid rgba(255,255,255,0.09); border-radius: 16px;
        background: rgba(255,255,255,0.03); }
    div[data-testid="stDataFrame"] { border: 1px solid rgba(255,255,255,0.09); border-radius: 16px; overflow: hidden; }
    .stButton button, [data-testid="stBaseButton-secondary"] { border-radius: 999px; }
    div[data-testid="stAlert"] { border-radius: 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)

CONFIG = json.load(open("model/config.json"))
FEATURES = CONFIG["features"]
REQUIRED = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


@st.cache_resource
def load_model():
    return lgb.Booster(model_file="model/lgbm_model.txt")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as the notebook."""
    out = df.copy()
    hour = (out["Time"] // 3600) % 24
    out["log_amount"] = np.log1p(out["Amount"])
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


@st.cache_data
def score(df: pd.DataFrame) -> pd.DataFrame:
    out = add_features(df)
    out["fraud_score"] = load_model().predict(out[FEATURES])
    return out


st.markdown(
    """
    <div class="hero-title">Catch card fraud<br>before it costs you</div>
    <div class="hero-sub">Score card transactions, then move the alert threshold to see how many frauds are caught
    and how many genuine customers are flagged.</div>
    <span class="chip">LightGBM model</span><span class="chip ghost">Time-based test</span><span class="chip ghost">Cost-aware threshold</span>
    """,
    unsafe_allow_html=True,
)
st.write("")

with st.sidebar:
    st.header("Transactions")
    source = st.radio("Data", ["Demo sample", "Upload a CSV"], label_visibility="collapsed")
    uploaded = None
    if source == "Upload a CSV":
        uploaded = st.file_uploader("CSV with Time, V1 to V28 and Amount", type="csv")
        st.caption("A Class column (1 = fraud) is optional. If present, accuracy measures are shown.")
    st.header("Alert settings")
    threshold = st.slider("Alert threshold", 0.01, 0.99, float(CONFIG["threshold"]), 0.01,
                          help="A transaction is flagged when its fraud score is at or above this value.")
    review_cost = st.number_input("Cost of reviewing one alert", min_value=0.0, value=float(CONFIG["review_cost"]), step=1.0,
                                  help="Assumption: money or staff time spent checking one flagged transaction.")

if source == "Upload a CSV":
    if uploaded is None:
        st.info("Upload a CSV in the sidebar to score it, or switch to the demo sample.")
        st.stop()
    data = pd.read_csv(uploaded)
else:
    data = pd.read_csv("data/demo_transactions.csv")
    st.caption("Demo sample: 2,999 transactions from the unseen test period. It holds all 74 frauds but only about 5% of the "
               "genuine transactions, so the fraud rate is far higher than in real life and false alarms are understated. "
               "Lower the threshold to see false alarms appear.")

missing = [c for c in REQUIRED if c not in data.columns]
if missing:
    st.error(f"These columns are missing from the file: {', '.join(missing)}.")
    st.stop()

TEST_START = float(CONFIG["test_start_time"])
in_training_period = data["Time"] < TEST_START
if source == "Upload a CSV" and in_training_period.any():
    st.warning(
        f"{in_training_period.mean():.0%} of these rows are from the period the model was trained on "
        f"(Time below {TEST_START:,.0f} seconds). Scores on those rows look better than the model really is. "
        "This check is meant for the public creditcard.csv file; for your own data it simply compares the Time values."
    )
    if st.checkbox("Score only the unseen test period", value=True):
        data = data[~in_training_period]
        if data.empty:
            st.error("No rows are left after removing the training period.")
            st.stop()

scored = score(data)
scored["flagged"] = scored["fraud_score"] >= threshold

c1, c2, c3 = st.columns(3)
c1.metric("Transactions scored", f"{len(scored):,}")
c2.metric("Alerts raised", f"{int(scored.flagged.sum()):,}")
c3.metric("Alert rate", f"{scored.flagged.mean():.2%}")

if "Class" in scored.columns:
    y = scored["Class"].astype(int)
    tp = int((scored.flagged & (y == 1)).sum())
    fn = int((~scored.flagged & (y == 1)).sum())
    fp = int((scored.flagged & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    missed_loss = float(scored.loc[~scored.flagged & (y == 1), "Amount"].sum())
    cost = missed_loss + review_cost * fp
    no_model = float(scored.loc[y == 1, "Amount"].sum())

    st.subheader("How the alerts perform")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Frauds caught", f"{tp} of {tp + fn}")
    m2.metric("Frauds missed", f"{fn}")
    m3.metric("False alarms", f"{fp}")
    m4.metric("Precision / recall", f"{precision:.0%} / {recall:.0%}")
    n1, n2 = st.columns(2)
    n1.metric("Total cost with the model", f"{cost:,.0f}", help="Value of missed frauds plus review cost of every false alarm.")
    n2.metric("Total cost with no model", f"{no_model:,.0f}", delta=f"{(cost - no_model) / max(no_model, 1):.0%}", delta_color="inverse")

    grid = np.round(np.linspace(0.01, 0.99, 99), 2)
    rows = []
    for t in grid:
        f = scored["fraud_score"] >= t
        rows.append({"threshold": t,
                     "precision": ((f & (y == 1)).sum() / max(f.sum(), 1)),
                     "recall": ((f & (y == 1)).sum() / max((y == 1).sum(), 1))})
    st.subheader("Precision and recall by threshold")
    st.line_chart(pd.DataFrame(rows).set_index("threshold"), color=["#4FD1E8", "#8B7CF6"])
else:
    st.info("This file has no Class column, so only alert counts are shown.")

if "Class" in scored.columns:
    with st.expander("How sensitive is the saving to the review cost?"):
        sens_rows = []
        for rc in [1, 5, 20, 50]:
            c = missed_loss + rc * fp
            sens_rows.append({"Review cost per alert": rc, "Total cost with model": round(c), "Saving vs no model": f"{1 - c / max(no_model, 1):.0%}"})
        st.dataframe(pd.DataFrame(sens_rows), hide_index=True, width="stretch")
        st.caption("Uses the alerts at the threshold selected in the sidebar.")

st.subheader("Flagged transactions")
cols = ["Time", "Amount", "fraud_score"] + (["Class"] if "Class" in scored.columns else [])
flagged = scored.loc[scored.flagged, cols].sort_values("fraud_score", ascending=False)
st.dataframe(flagged, width="stretch", hide_index=True,
             column_config={"fraud_score": st.column_config.ProgressColumn("Fraud score", min_value=0.0, max_value=1.0, format="%.2f")})

with st.expander("Reported results on the unseen test period"):
    ci = json.load(open("results/metrics.json")).get("bootstrap_ci_95", {})
    if ci:
        st.dataframe(pd.DataFrame(ci).T.rename(columns={"estimate": "Estimate", "95% CI low": "95% low", "95% CI high": "95% high"}),
                     width="stretch")
        st.caption("Measured on 74 frauds at threshold 0.795, with 95% bootstrap intervals. The wide ranges reflect how few frauds the test period holds.")

with st.expander("About this model and its limits"):
    st.write(
        "A LightGBM model trained on the first 60% of the transactions by time in the public ULB credit card dataset "
        "(September 2013, two days, European cardholders). Features V1 to V28 are anonymised, so individual decisions "
        "cannot be explained in business terms. The data is old and small, so this is a learning project and not a "
        "system to use on real payments."
    )
