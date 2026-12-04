"""Journal des prédictions (SQLite), partagé par l'API et le monitoring."""
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

DB_PATH = os.environ.get("MONITORING_DB", "data/monitoring/predictions.db")


def _connect():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY, timestamp TEXT, model_version TEXT,
            carat REAL, cut TEXT, color TEXT, clarity TEXT, volume REAL,
            predicted_price REAL, price REAL)"""
    )
    return con


def log_prediction(features: dict, predicted_price: float, model_version: str) -> str:
    row_id = uuid.uuid4().hex
    with closing(_connect()) as con, con:
        con.execute(
            "INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,NULL)",
            (row_id, datetime.now(timezone.utc).isoformat(), str(model_version),
             features["carat"], features["cut"], features["color"],
             features["clarity"], features["volume"], predicted_price),
        )
    return row_id


def set_true_price(row_id: str, price: float) -> bool:
    """Enregistre le vrai prix, connu plus tard. False si l'id n'existe pas."""
    with closing(_connect()) as con, con:
        cur = con.execute("UPDATE predictions SET price=? WHERE id=?", (price, row_id))
        return cur.rowcount == 1


def read_last(n: int) -> pd.DataFrame:
    with closing(_connect()) as con:
        df = pd.read_sql_query(
            "SELECT * FROM predictions ORDER BY timestamp DESC LIMIT ?", con, params=(n,)
        )
    df["price"] = pd.to_numeric(df["price"])
    return df