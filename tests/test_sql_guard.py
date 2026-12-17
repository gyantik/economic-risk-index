import pandas as pd
import pytest
from src.sql_guard import is_safe_select, run_readonly


def test_allows_select():
    assert is_safe_select("SELECT * FROM panel")
    assert is_safe_select("with a as (select 1) select * from a;")


@pytest.mark.parametrize("sql", ["DROP TABLE panel", "select 1; drop table panel",
                                 "delete from panel", "select * from read_csv('x.csv')", ""])
def test_blocks_unsafe(sql):
    assert not is_safe_select(sql)


def test_runs_and_limits():
    df = pd.DataFrame({"a": range(10)})
    assert len(run_readonly(df, "select * from panel", max_rows=3)) == 3
    with pytest.raises(ValueError):
        run_readonly(df, "drop table panel")
