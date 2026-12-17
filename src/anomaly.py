"""Anomaly detection: per-country robust z-score (MAD) and pooled Isolation Forest."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from src.indicators import RISK_SIGN

COLS = list(RISK_SIGN)


def flag_anomalies(df, z_threshold=3.5, contamination=0.05, seed=42):
    out = df.copy()
    z_cols = []
    for c in COLS:
        med = out.groupby("country")[c].transform("median")
        mad = out.groupby("country")[c].transform(lambda s: (s - s.median()).abs().median())
        out[f"{c}_rz"] = 0.6745 * (out[c] - med) / mad.replace(0, np.nan)
        z_cols.append(f"{c}_rz")
    out["z_flag"] = (out[z_cols].abs() > z_threshold).any(axis=1)
    X = StandardScaler().fit_transform(out[COLS])
    out["iso_flag"] = IsolationForest(contamination=contamination, random_state=seed).fit_predict(X) == -1
    out["anomaly"] = out["z_flag"] | out["iso_flag"]
    out["anomaly_strong"] = out["z_flag"] & out["iso_flag"]
    return out
