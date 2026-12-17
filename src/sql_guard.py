"""Read-only SQL execution on DuckDB."""
import re
import duckdb

FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|copy|pragma|install|load|"
                       r"export|call|set|replace|truncate|read_csv|read_parquet|read_json)\b", re.I)


def is_safe_select(sql):
    s = sql.strip().rstrip(";").strip()
    if not s or ";" in s:
        return False
    if not re.match(r"^(select|with)\b", s, re.I):
        return False
    return not FORBIDDEN.search(s)


def run_readonly(df, sql, max_rows=500):
    if not is_safe_select(sql):
        raise ValueError("Only a single read-only SELECT query is allowed.")
    con = duckdb.connect()
    con.register("panel", df)
    try:
        con.execute("SET enable_external_access=false")
    except Exception:
        pass
    return con.execute(f"SELECT * FROM ({sql.strip().rstrip(';')}) LIMIT {max_rows}").df()
