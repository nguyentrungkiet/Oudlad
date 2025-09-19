#!/usr/bin/env python3
import duckdb

con = duckdb.connect()

# Test union_by_name syntax
try:
    result = con.execute("""
        SELECT * FROM parquet_scan('parquet/features_by_week/*/*/*/*.parquet', union_by_name=true) 
        LIMIT 1
    """).df()
    print('✅ union_by_name=true works')
    print(f'Columns: {result.columns.tolist()}')
except Exception as e:
    print(f'❌ Error with union_by_name=true: {e}')
    
    # Try without union_by_name
    try:
        result = con.execute("""
            SELECT * FROM parquet_scan('parquet/features_by_week/*/*/*/*.parquet') 
            LIMIT 1
        """).df()
        print('✅ Regular scan works')
        print(f'Columns: {result.columns.tolist()}')
    except Exception as e2:
        print(f'❌ Error with regular scan: {e2}')

con.close()
