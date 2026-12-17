"""Load World Bank indicators for a small panel of economies."""
from pathlib import Path
import pandas as pd
import requests

INDICATORS = {
    "gdp_growth": "NY.GDP.MKTP.KD.ZG",          # GDP growth (annual %)
    "inflation": "FP.CPI.TOTL.ZG",              # Inflation, consumer prices (annual %)
    "unemployment": "SL.UEM.TOTL.ZS",           # Unemployment (% of labour force)
    "current_account": "BN.CAB.XOKA.GD.ZS",     # Current account balance (% of GDP)
    "broad_money_growth": "FM.LBL.BMNY.ZG",     # Broad money growth (annual %)
}
COUNTRIES = ["IND", "CHN", "BRA", "IDN", "ZAF"]
RAW_PATH = Path("data/raw.csv")


def fetch_indicator(code, countries, start=1996, end=2024):
    url = f"https://api.worldbank.org/v2/country/{';'.join(countries)}/indicator/{code}"
    resp = requests.get(url, params={"format": "json", "per_page": 20000,
                                     "date": f"{start}:{end}"}, timeout=120)
    resp.raise_for_status()
    payload = resp.json()
    if len(payload) < 2 or not payload[1]:
        raise ValueError(f"No data returned for {code}: {payload[0] if payload else payload}")
    rows = [{"country": d.get("countryiso3code") or d["country"]["id"],
             "year": int(d["date"]), "value": d["value"]} for d in payload[1]]
    return pd.DataFrame(rows)


def download(countries=COUNTRIES, start=1996, end=2024):
    wide = None
    for name, code in INDICATORS.items():
        part = fetch_indicator(code, countries, start, end).rename(columns={"value": name})
        wide = part if wide is None else wide.merge(part, on=["country", "year"], how="outer")
    return wide.sort_values(["country", "year"]).reset_index(drop=True)


def load_data(refresh=False, demo=False):
    """Return a wide table: one row per country-year. demo=True uses SYNTHETIC data."""
    if demo:
        from src.demo_data import make_demo
        return make_demo()
    if RAW_PATH.exists() and not refresh:
        return pd.read_csv(RAW_PATH)
    df = download()
    RAW_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    return df
