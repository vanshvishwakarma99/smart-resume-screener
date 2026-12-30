"""SQLite history of screening runs. Resume text is never stored."""
import json
import os
import sqlite3
from contextlib import closing

DEFAULT_PATH = os.getenv("SCREENER_DB", "screener.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  job_title TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS results (
  run_id INTEGER NOT NULL REFERENCES runs(id),
  rank INTEGER, candidate TEXT, score REAL, matched TEXT, missing TEXT);
"""


def _connect(path):
    connection = sqlite3.connect(path or DEFAULT_PATH)
    connection.executescript(SCHEMA)
    return connection


def save_run(job_title: str, rows: list[dict], path: str | None = None) -> int:
    with closing(_connect(path)) as con, con:
        run_id = con.execute("INSERT INTO runs (job_title) VALUES (?)", (job_title,)).lastrowid
        con.executemany(
            "INSERT INTO results VALUES (?,?,?,?,?,?)",
            [(run_id, r["rank"], r["candidate"], r["score"],
              json.dumps(r["matched_skills"]), json.dumps(r["missing_skills"])) for r in rows])
    return run_id


def history(path: str | None = None, limit: int = 100) -> list[dict]:
    with closing(_connect(path)) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(
            "SELECT runs.id AS run_id, created_at, job_title, rank, candidate, score "
            "FROM results JOIN runs ON runs.id = results.run_id "
            "ORDER BY runs.id DESC, rank LIMIT ?", (limit,))]
