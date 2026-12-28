"""SQLite run registry; raw inputs are never exposed through the API."""
import json
import sqlite3
from contextlib import closing
import pandas as pd
SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, data_kind TEXT NOT NULL, summary TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS forecasts(run_id TEXT NOT NULL REFERENCES runs(run_id), date TEXT NOT NULL,
model TEXT NOT NULL, actual REAL NOT NULL, var REAL NOT NULL, es REAL NOT NULL,
exception INTEGER NOT NULL CHECK(exception IN (0,1)), PRIMARY KEY(run_id,date,model));
"""
def save(path, run_id, data_kind, summary, forecasts):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        conn.execute("DELETE FROM forecasts WHERE run_id=?",(run_id,))
        conn.execute("DELETE FROM runs WHERE run_id=?",(run_id,))
        conn.execute("INSERT INTO runs VALUES(?,?,?)",(run_id,data_kind,json.dumps(summary,allow_nan=False)))
        conn.executemany("INSERT INTO forecasts VALUES(?,?,?,?,?,?,?)",
                         ((run_id,*r) for r in forecasts[["date","model","actual","var","es","exception"]].itertuples(index=False,name=None)))
def read_summary(path,run_id):
    with closing(sqlite3.connect(path)) as conn:
        row=conn.execute("SELECT summary FROM runs WHERE run_id=?",(run_id,)).fetchone()
        return json.loads(row[0]) if row else None
def read_forecasts(path,run_id,model=None):
    with closing(sqlite3.connect(path)) as conn:
        q="SELECT date,model,actual,var,es,exception FROM forecasts WHERE run_id=?"
        args=[run_id]
        if model is not None: q+=" AND model=?";args.append(model)
        df=pd.read_sql_query(q+" ORDER BY date, model",conn,params=args)
        return df.to_dict("records")
