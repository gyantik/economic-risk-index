"""Streamlit app: streamlit run app.py"""
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from src.anomaly import flag_anomalies
from src.data import load_data
from src.explain import build_facts, explain
from src.forecast import forecast_country
from src.indicators import build_index
from src.quality import clean, profile_with_duckdb, validate
from src.sql_guard import run_readonly
from src.tune import stability_report

st.set_page_config(page_title="Economic Risk Index", layout="wide")
st.title("Economic Indicator Risk Index")

demo = st.sidebar.checkbox("Use SYNTHETIC demo data (offline test only)", value=False)
refresh = st.sidebar.button("Re-download World Bank data")


@st.cache_data(show_spinner="Loading data...")
def get_data(demo, refresh_token):
    raw = load_data(refresh=bool(refresh_token), demo=demo)
    rep = validate(raw)
    df = flag_anomalies(build_index(clean(raw)))
    return raw, rep, df


try:
    raw, rep, df = get_data(demo, refresh)
except Exception as e:
    st.error(f"Could not load data: {e}. Tick the demo box to test offline.")
    st.stop()

if demo:
    st.warning("Showing SYNTHETIC data. Do not draw conclusions from it.")
country = st.sidebar.selectbox("Country", sorted(df["country"].unique()))

tabs = st.tabs(["Overview", "Data quality", "Anomalies", "Forecast", "Model stability", "Ask the data (SQL)"])

with tabs[0]:
    fig, ax = plt.subplots(figsize=(9, 4)); sns.lineplot(data=df, x="year", y="risk_index", hue="country", ax=ax)
    st.pyplot(fig)
    fc = forecast_country(df, country)
    years = df[(df.country == country) & df.anomaly]["year"].astype(int).tolist()
    text, source = explain(build_facts(df, country, fc, years))
    st.subheader(f"Summary for {country}"); st.write(text); st.caption(f"Source: {source}")

with tabs[1]:
    st.json(rep); st.dataframe(profile_with_duckdb(df))

with tabs[2]:
    st.dataframe(df[df.anomaly & (df.country == country)][["year", "risk_index", "z_flag", "iso_flag", "anomaly_strong"]])

with tabs[3]:
    st.write(f"ARIMA{fc['order']} | AIC {fc['aic']:.1f} | ADF p {fc['adf_p']:.3f} | Ljung-Box p {fc['ljung_box_p']:.3f}")
    st.dataframe(fc["forecast"].round(2))
    for n in fc["notes"]:
        st.warning(n)

with tabs[4]:
    trials = st.slider("Optuna trials per seed", 5, 30, 10)
    if st.button("Run tuning across 5 seeds"):
        runs, summary = stability_report(df, n_trials=trials)
        st.dataframe(runs); st.json(summary)

with tabs[5]:
    sql = st.text_area("Read-only SQL (table: panel)", "SELECT country, ROUND(AVG(risk_index),1) AS avg_risk FROM panel GROUP BY country ORDER BY avg_risk DESC")
    if st.button("Run query"):
        try:
            st.dataframe(run_readonly(df, sql))
        except Exception as e:
            st.error(str(e))
