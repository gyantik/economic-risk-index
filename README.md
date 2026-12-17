# Economic Indicator Risk Index

Builds a composite macro-risk index for five emerging economies from World Bank indicators, flags
anomalies, forecasts the index, tunes a model with Optuna, and explains results in plain English.

## Pipeline
1. **Load** World Bank data (GDP growth, inflation, unemployment, current account, broad money growth).
2. **Validate** missing values, duplicates and series length; profile with DuckDB.
3. **Index** winsorised, standardised, sign-adjusted indicators averaged and scaled 0-100.
4. **Anomalies** per-country robust z-score (MAD) and pooled Isolation Forest.
5. **Forecast** ARIMA with ADF test, AIC order selection and Ljung-Box residual check.
6. **Tune** Optuna + RandomForest with time-series CV, repeated over 5 seeds against a naive baseline.
7. **Explain** Gemini with a controlled prompt, rule-based fallback if no key or the call fails.
8. **Ask the data** read-only DuckDB SQL box (single SELECT, blocked keywords, row limit).

## Run
```
pip install -r requirements.txt
python run_pipeline.py            # downloads World Bank data on first run
streamlit run app.py
pytest
```
Optional: copy `.env.example` to `.env` and add `GEMINI_API_KEY`. Use `--demo` for synthetic offline data.

## Limitations
- Annual data gives about 29 observations per country, so ARIMA forecasts are indicative only.
- Index scaling uses the full sample, which leaks mild look-ahead information into model evaluation.
- Index weights are equal and the sign choices are judgement calls, not estimated.
- Five countries is a small panel. Results are illustrative, not investment advice.
