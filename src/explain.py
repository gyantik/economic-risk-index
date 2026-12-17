"""Business-friendly explanations: Gemini with a controlled prompt, rule-based fallback."""
import json
import os

PROMPT = """You are a concise analyst. Using ONLY the JSON facts below, write at most 80 words
in plain business English for a non-technical reader. State the current risk level, the main
driver, any anomalies and the forecast direction. Do not invent numbers. Do not give investment
advice. Mention that the forecast is uncertain.

FACTS:
{facts}"""


def build_facts(df, country, forecast, anomalies):
    sub = df[df["country"] == country].sort_values("year")
    latest = sub.iloc[-1]
    risk_cols = [c for c in sub.columns if c.endswith("_risk")]
    driver = max(risk_cols, key=lambda c: latest[c]).replace("_risk", "")
    rank = int((df[df["year"] == latest["year"]]["risk_index"] > latest["risk_index"]).sum()) + 1
    n = df[df["year"] == latest["year"]]["country"].nunique()
    fc = forecast["forecast"]
    direction = "rise" if fc["forecast"].iloc[-1] > latest["risk_index"] + 2 else \
                "fall" if fc["forecast"].iloc[-1] < latest["risk_index"] - 2 else "stay broadly flat"
    return {"country": country, "year": int(latest["year"]),
            "risk_index": round(float(latest["risk_index"]), 1),
            "change_vs_prior_year": None if latest["risk_change"] != latest["risk_change"] else round(float(latest["risk_change"]), 1),
            "rank_among_peers": f"{rank} of {n} (1 = highest risk)",
            "main_driver": driver, "recent_anomaly_years": anomalies,
            "forecast_direction": direction, "forecast_end_year": int(fc["year"].iloc[-1]),
            "forecast_end_value": round(float(fc["forecast"].iloc[-1]), 1),
            "model_notes": forecast["notes"]}


def rule_based(f):
    anom = (f"Unusual readings were flagged in {', '.join(map(str, f['recent_anomaly_years']))}. "
            if f["recent_anomaly_years"] else "No recent unusual readings were flagged. ")
    return (f"{f['country']}'s composite risk index was {f['risk_index']} in {f['year']}, ranking "
            f"{f['rank_among_peers']}. The largest contributor is {f['main_driver'].replace('_', ' ')}. "
            f"{anom}The model expects risk to {f['forecast_direction']} by {f['forecast_end_year']} "
            f"(about {f['forecast_end_value']}), but this forecast is uncertain.")


def explain(facts):
    """Return (text, source). Falls back to rules if there is no key or the call fails."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    key = os.getenv("GEMINI_API_KEY")
    if key:
        try:
            from google import genai
            client = genai.Client(api_key=key)
            resp = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=PROMPT.format(facts=json.dumps(facts, indent=2)))
            if resp.text and resp.text.strip():
                return resp.text.strip(), "Gemini"
        except Exception:
            pass
    return rule_based(facts), "rule-based fallback"
