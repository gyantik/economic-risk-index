"""Data-quality validation and cleaning, with DuckDB profiling."""
import duckdb
import pandas as pd
from src.data import INDICATORS

COLS = list(INDICATORS)


def validate(df, min_years=20):
    rep = {"rows": len(df), "countries": sorted(df["country"].unique().tolist()),
           "duplicates": int(df.duplicated(["country", "year"]).sum()),
           "missing_pct": (df[COLS].isna().mean() * 100).round(2).to_dict()}
    counts = df.groupby("country").size()
    rep["short_series"] = counts[counts < min_years].index.tolist()
    warnings = []
    if rep["duplicates"]:
        warnings.append(f"{rep['duplicates']} duplicate country-year rows (will be dropped).")
    for col, pct in rep["missing_pct"].items():
        if pct > 10:
            warnings.append(f"{col}: {pct}% missing - interpret with caution.")
    if rep["short_series"]:
        warnings.append(f"Too few years for reliable forecasting: {rep['short_series']}.")
    rep["warnings"] = warnings
    return rep


def clean(df):
    out = df.drop_duplicates(["country", "year"]).sort_values(["country", "year"]).copy()
    out[COLS] = out.groupby("country")[COLS].transform(
        lambda s: s.interpolate(limit=2, limit_direction="both"))
    return out.dropna(subset=COLS).reset_index(drop=True)


def profile_with_duckdb(df):
    con = duckdb.connect()
    con.register("panel", df)
    return con.execute("""
        SELECT country, COUNT(*) AS n_years, MIN(year) AS first_year, MAX(year) AS last_year,
               ROUND(AVG(inflation), 2) AS avg_inflation, ROUND(AVG(gdp_growth), 2) AS avg_gdp_growth
        FROM panel GROUP BY country ORDER BY country""").df()
