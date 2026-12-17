"""Run the full pipeline: load -> validate -> index -> anomalies -> forecast -> tune -> explain."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.anomaly import flag_anomalies
from src.data import load_data
from src.explain import build_facts, explain
from src.forecast import forecast_country
from src.indicators import build_index
from src.quality import clean, profile_with_duckdb, validate
from src.tune import stability_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download World Bank data")
    ap.add_argument("--demo", action="store_true", help="use SYNTHETIC data (offline test only)")
    ap.add_argument("--country", default="IND")
    ap.add_argument("--trials", type=int, default=20)
    a = ap.parse_args()
    out = Path("outputs"); out.mkdir(exist_ok=True)

    raw = load_data(a.refresh, a.demo)
    rep = validate(raw)
    print("Data quality:", rep)
    df = build_index(clean(raw))
    print(profile_with_duckdb(df).to_string(index=False))
    df = flag_anomalies(df)
    df.to_csv(out / "panel_with_index_and_flags.csv", index=False)

    country = a.country if a.country in df["country"].values else df["country"].iloc[0]
    fc = forecast_country(df, country)
    print(f"\nARIMA{fc['order']} AIC={fc['aic']:.1f} ADF p={fc['adf_p']:.3f} Ljung-Box p={fc['ljung_box_p']:.3f}")
    print(fc["forecast"].round(2).to_string(index=False)); print(fc["notes"])
    fc["forecast"].to_csv(out / f"forecast_{country}.csv", index=False)

    runs, summary = stability_report(df, n_trials=a.trials)
    runs.to_csv(out / "tuning_runs.csv", index=False)
    print("\nTuning stability:", summary)

    years = df[(df.country == country) & df.anomaly]["year"].astype(int).tolist()
    text, source = explain(build_facts(df, country, fc, years))
    print(f"\nExplanation ({source}):\n{text}")

    sns.set_theme(style="whitegrid")
    ax = sns.lineplot(data=df, x="year", y="risk_index", hue="country")
    ax.set_title("Composite macro-risk index"); plt.savefig(out / "risk_index.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
