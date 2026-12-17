"""Optuna tuning of a next-year risk-index model, repeated over seeds to check stability."""
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from src.indicators import RISK_SIGN

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_supervised(df):
    d = df.sort_values(["country", "year"]).copy()
    g = d.groupby("country")
    feats = []
    for c in list(RISK_SIGN) + ["risk_index"]:
        d[f"{c}_lag1"] = g[c].shift(1)
        feats.append(f"{c}_lag1")
    d["risk_lag2"] = g["risk_index"].shift(2)
    feats.append("risk_lag2")
    d["target"] = g["risk_index"].shift(-1)
    d = d.dropna(subset=feats + ["target"]).sort_values("year").reset_index(drop=True)
    return d[feats], d["target"], d


def run_study(X, y, seed, n_trials=20):
    cv = TimeSeriesSplit(n_splits=4)

    def objective(trial):
        model = RandomForestRegressor(
            n_estimators=trial.suggest_int("n_estimators", 50, 300),
            max_depth=trial.suggest_int("max_depth", 2, 12),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            random_state=seed, n_jobs=-1)
        return -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error").mean()

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_value, study.best_params


def stability_report(df, seeds=(0, 1, 2, 3, 4), n_trials=20):
    X, y, _ = make_supervised(df)
    cv = TimeSeriesSplit(n_splits=4)
    naive = np.mean([np.abs(y.iloc[te] - X["risk_index_lag1"].iloc[te]).mean() for _, te in cv.split(X)])
    rows = []
    for s in seeds:
        mae, params = run_study(X, y, s, n_trials)
        rows.append({"seed": s, "cv_mae": mae, **params})
    runs = pd.DataFrame(rows)
    summary = {"n_samples": len(X), "naive_baseline_mae": float(naive),
               "mean_cv_mae": float(runs["cv_mae"].mean()), "std_cv_mae": float(runs["cv_mae"].std()),
               "beats_naive": bool(runs["cv_mae"].mean() < naive)}
    return runs, summary
