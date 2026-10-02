"""HH-101 Stage 0 probe: what coverage do tw_daily.bars and tw_min.klines actually have?"""
import pandas as pd
from sqlalchemy import text
from tools.tw_xsec.common import get_engine

eng = get_engine()

def q(sql, **kw):
    return pd.read_sql(text(sql), eng, params=kw)

print("=== tw_min.klines coverage by year ===")
print(q("""
SELECT EXTRACT(YEAR FROM ts)::int AS yr,
       COUNT(*) AS n_bars,
       COUNT(DISTINCT symbol) AS n_sym,
       MIN(ts)::date AS first_ts,
       MAX(ts)::date AS last_ts
FROM tw_min.klines
GROUP BY 1 ORDER BY 1
""").to_string(index=False))

print("\n=== tw_daily.bars coverage by year ===")
print(q("""
SELECT EXTRACT(YEAR FROM date)::int AS yr,
       COUNT(*) AS n_rows,
       COUNT(DISTINCT symbol) AS n_sym,
       MIN(date) AS first_d, MAX(date) AS last_d
FROM tw_daily.bars
GROUP BY 1 ORDER BY 1
""").to_string(index=False))

print("\n=== tw_daily.bars columns ===")
print(q("""
SELECT column_name, data_type FROM information_schema.columns
WHERE table_schema='tw_daily' AND table_name='bars' ORDER BY ordinal_position
""").to_string(index=False))

print("\n=== tw_min.klines columns ===")
print(q("""
SELECT column_name, data_type FROM information_schema.columns
WHERE table_schema='tw_min' AND table_name='klines' ORDER BY ordinal_position
""").to_string(index=False))

print("\n=== all schemas/tables ===")
print(q("""
SELECT table_schema, table_name FROM information_schema.tables
WHERE table_schema NOT IN ('pg_catalog','information_schema')
ORDER BY 1,2
""").to_string(index=False))
