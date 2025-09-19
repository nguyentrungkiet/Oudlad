#!/usr/bin/env python3
import duckdb as ddb

con = ddb.connect('work.duckdb')
violations = con.execute("""
    WITH ordered AS (
        SELECT code_module, code_presentation, id_student, date, week,
               LAG(week) OVER (PARTITION BY code_module, code_presentation, id_student ORDER BY date) AS prev_week
        FROM parquet_scan('parquet/week_map/**/*.parquet')
    )
    SELECT code_module, code_presentation, id_student, date, week, prev_week
    FROM ordered 
    WHERE prev_week IS NOT NULL AND week < prev_week
    ORDER BY code_module, code_presentation, id_student, date
    LIMIT 10;
""").fetchall()

print('=== Week Monotonicity Violations ===')
for v in violations:
    print(f'Student {v[2]} in {v[0]}-{v[1]}: date={v[3]}, week={v[4]}, prev_week={v[5]}')

# Check total violations
total = con.execute("""
    WITH ordered AS (
        SELECT code_module, code_presentation, id_student, date, week,
               LAG(week) OVER (PARTITION BY code_module, code_presentation, id_student ORDER BY date) AS prev_week
        FROM parquet_scan('parquet/week_map/**/*.parquet')
    )
    SELECT COUNT(*)
    FROM ordered 
    WHERE prev_week IS NOT NULL AND week < prev_week;
""").fetchone()[0]

print(f'\nTotal violations: {total}')

con.close()
