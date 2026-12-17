"""Composite macro-risk index (0 = lowest risk in the sample, 100 = highest)."""
import pandas as pd

# +1: higher value means higher risk. -1: higher value means lower risk.
RISK_SIGN = {"gdp_growth": -1, "inflation": 1, "unemployment": 1,
             "current_account": -1, "broad_money_growth": 1}


def build_index(df):
    out = df.copy()
    for col, sign in RISK_SIGN.items():
        x = out[col].clip(out[col].quantile(0.01), out[col].quantile(0.99))  # winsorise
        out[f"{col}_risk"] = sign * (x - x.mean()) / x.std(ddof=0)
    risk_cols = [f"{c}_risk" for c in RISK_SIGN]
    raw = out[risk_cols].mean(axis=1)
    out["risk_index"] = 100 * (raw - raw.min()) / (raw.max() - raw.min())
    out["risk_change"] = out.groupby("country")["risk_index"].diff()
    return out
