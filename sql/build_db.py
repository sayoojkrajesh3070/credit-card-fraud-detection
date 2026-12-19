"""Build a SQLite database from bi/scored_transactions.csv and run every query in sql/queries.sql.

Run from the project root:  python sql/build_db.py
"""
import re
import sqlite3
import pandas as pd

con = sqlite3.connect("sql/fraud.db")
pd.read_csv("bi/scored_transactions.csv").to_sql("transactions", con, if_exists="replace", index=False)

text = open("sql/queries.sql").read()
for block in re.split(r"-- name: ", text)[1:]:
    name, body = block.split("\n", 1)
    print(f"\n### {name.strip()}")
    print(pd.read_sql(body, con).to_string(index=False))
con.close()
