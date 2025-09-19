#!/usr/bin/env python3
import duckdb as ddb
con = ddb.connect('work.duckdb')
result = con.execute('SELECT * FROM parquet_scan("parquet/features_by_week/*/*/*/*.parquet") LIMIT 1').df()
print('Available columns:', list(result.columns))
con.close()
