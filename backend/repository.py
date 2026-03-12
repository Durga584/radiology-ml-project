from __future__ import annotations

import sqlite3
from typing import Any

from backend.config import settings


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.sqlite_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    conn.commit()

    # Lightweight migration for older DBs (add missing columns)
    cur.execute("PRAGMA table_info(predictions)")
    cols = {row["name"] for row in cur.fetchall()}
    if "confidence" not in cols:
        cur.execute("ALTER TABLE predictions ADD COLUMN confidence REAL")
    if "created_at" not in cols:
        cur.execute("ALTER TABLE predictions ADD COLUMN created_at TEXT")
        cur.execute("UPDATE predictions SET created_at = datetime('now') WHERE created_at IS NULL")
    conn.commit()
    conn.close()


def insert_prediction(filename: str, prediction: str, confidence: float | None) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO predictions (filename, prediction, confidence) VALUES (?, ?, ?)",
        (filename, prediction, confidence),
    )
    conn.commit()
    conn.close()


def list_predictions(limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, filename, prediction, confidence, created_at FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?",
        (limit, offset),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows

