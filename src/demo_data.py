"""SYNTHETIC data for offline testing only. Do not report results from it."""
import numpy as np
import pandas as pd


def make_demo(seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for c in ["AAA", "BBB", "CCC", "DDD", "EEE"]:
        base = dict(gdp_growth=5, inflation=5, unemployment=6, current_account=-1, broad_money_growth=12)
        for y in range(1996, 2025):
            shock = -6 if y in (2009, 2020) else 0
            rows.append(dict(
                country=c, year=y,
                gdp_growth=base["gdp_growth"] + rng.normal(0, 1.2) + shock,
                inflation=max(0, base["inflation"] + rng.normal(0, 1.5) - shock / 2),
                unemployment=base["unemployment"] + rng.normal(0, 0.6) - shock / 4,
                current_account=base["current_account"] + rng.normal(0, 1.0),
                broad_money_growth=base["broad_money_growth"] + rng.normal(0, 2.0)))
    df = pd.DataFrame(rows)
    df.loc[df.sample(6, random_state=1).index, "inflation"] = np.nan  # missing values
    return df
