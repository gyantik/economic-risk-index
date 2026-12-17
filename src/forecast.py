"""ARIMA forecasting of the risk index with stationarity and residual diagnostics."""
import warnings
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


def forecast_country(df, country, horizon=3, max_p=2, max_q=2):
    sub = df[df["country"] == country].sort_values("year")
    y = sub["risk_index"].to_numpy()
    last_year = int(sub["year"].max())
    adf_p = adfuller(y, result_object=False)[1]
    d = 0 if adf_p < 0.05 else 1
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    res = ARIMA(y, order=(p, d, q)).fit()
                except Exception:
                    continue
                if best is None or res.aic < best[0].aic:
                    best = (res, (p, d, q))
    res, order = best
    lb_p = float(acorr_ljungbox(res.resid, lags=[min(5, len(y) // 5)])["lb_pvalue"].iloc[0])
    fc = res.get_forecast(horizon)
    ci = np.asarray(fc.conf_int())
    table = pd.DataFrame({"year": range(last_year + 1, last_year + 1 + horizon),
                          "forecast": np.asarray(fc.predicted_mean),
                          "lower_95": ci[:, 0], "upper_95": ci[:, 1]})
    notes = []
    if len(y) < 30:
        notes.append(f"Only {len(y)} annual observations: treat forecast as indicative.")
    if lb_p < 0.05:
        notes.append("Residuals show autocorrelation (Ljung-Box p<0.05): model may be mis-specified.")
    return {"order": order, "aic": float(res.aic), "adf_p": float(adf_p),
            "ljung_box_p": lb_p, "n_obs": len(y), "forecast": table, "notes": notes}
