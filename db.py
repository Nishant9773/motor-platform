"""
db.py
SQLite data layer — replaces the in-memory buffer and all AWS/Timestream references.

Real sensor schema: ts, rpm, current, torque, dc_voltage, temperature, vibration
Derived at query time: power = dc_voltage * current  (labeled "derived" in UI)
motor_on derived from: rpm > 5
"""

import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "motor_data.db")

SENSOR_COLUMNS = ["ts", "rpm", "current", "torque", "dc_voltage", "temperature", "vibration"]

# ── schema ───────────────────────────────────────────────────────────────────

DDL = """
CREATE TABLE IF NOT EXISTS telemetry (
    ts          TEXT NOT NULL,
    rpm         REAL NOT NULL,
    current     REAL NOT NULL,
    torque      REAL NOT NULL,
    dc_voltage  REAL NOT NULL,
    temperature REAL NOT NULL,
    vibration   REAL NOT NULL,
    PRIMARY KEY (ts)          -- deduplication: real data had collisions
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_ts ON telemetry (ts);
"""


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript(DDL)


# ── seeding from uploaded CSV ─────────────────────────────────────────────────

def seed_from_dataframe(df: pd.DataFrame, on_conflict: str = "IGNORE") -> int:
    """
    Insert rows from a DataFrame.  Duplicate ts values are silently skipped
    (on_conflict='IGNORE') — this handles the real-data primary-key bug noted
    in Phase 6.  Pass on_conflict='REPLACE' to overwrite.
    """
    init_db()
    df = df.copy()
    # normalise column name: accept 'ts' or 'time'
    if "time" in df.columns and "ts" not in df.columns:
        df = df.rename(columns={"time": "ts"})
    df["ts"] = df["ts"].astype(str)

    rows = df[SENSOR_COLUMNS].dropna().to_records(index=False).tolist()
    with get_conn() as conn:
        conn.executemany(
            f"INSERT OR {on_conflict} INTO telemetry "
            f"(ts, rpm, current, torque, dc_voltage, temperature, vibration) "
            f"VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    return len(rows)


def seed_synthetic(n: int = 60 * 24 * 30, seed: int = 7):
    """Generate n synthetic rows if table is empty, using the real schema."""
    init_db()
    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]
    if count > 0:
        return count

    df = generate_synthetic(n=n, seed=seed)
    return seed_from_dataframe(df)


# ── queries ───────────────────────────────────────────────────────────────────

def fetch_latest(n: int = 60) -> pd.DataFrame:
    """Return the n most recent rows, ascending by ts."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM telemetry ORDER BY ts DESC LIMIT ?", (n,)
        ).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    return df.sort_values("ts").reset_index(drop=True)


def fetch_range(days: int = 7) -> pd.DataFrame:
    """Return all rows in the last `days` days, using DB-anchored cutoff."""
    latest_ts = _db_latest_ts()
    if latest_ts is None:
        return pd.DataFrame()
    cutoff = latest_ts - timedelta(days=days)

    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM telemetry WHERE ts >= ? ORDER BY ts",
            (cutoff.isoformat(),),
        ).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"])
    return df


def fetch_all_for_training() -> pd.DataFrame:
    """Return complete dataset for Isolation Forest training."""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM telemetry ORDER BY ts").fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"])
    return df


def record_count() -> int:
    with get_conn() as conn:
        return conn.execute("SELECT COUNT(*) FROM telemetry").fetchone()[0]


def _db_latest_ts() -> Optional[datetime]:
    """Latest timestamp in the database (used to anchor all time calculations)."""
    with get_conn() as conn:
        row = conn.execute("SELECT MAX(ts) FROM telemetry").fetchone()[0]
    return pd.to_datetime(row) if row else None


def db_latest_ts() -> Optional[datetime]:
    return _db_latest_ts()


# ── live tick (synthetic only) ────────────────────────────────────────────────

def append_live_tick():
    """Appends one synthetic reading after the last stored timestamp."""
    latest = _db_latest_ts()
    start = (latest + timedelta(seconds=2)) if latest else datetime.utcnow()
    row = generate_synthetic(n=1, start_time=start, seed=None)
    seed_from_dataframe(row, on_conflict="IGNORE")


# ── derived columns ───────────────────────────────────────────────────────────

def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add motor_on and power columns derived from raw sensor columns."""
    df = df.copy()
    df["motor_on"] = (df["rpm"] > 5).astype(int)
    df["power"] = (df["dc_voltage"] * df["current"]).round(3)
    return df


# ── synthetic generator ───────────────────────────────────────────────────────

def generate_synthetic(
    n: int,
    start_time: Optional[datetime] = None,
    anomaly_rate: float = 0.03,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Produces n synthetic readings matching the real sensor schema.
    Three operating regimes: idle (~0 rpm), steady (~20 rpm), ramp (20→250 rpm).
    """
    rng = np.random.default_rng(seed)
    start_time = start_time or (datetime.utcnow() - timedelta(seconds=2 * n))

    rows = []
    regime = "steady"
    rpm_target = 20.0

    for i in range(n):
        t = start_time + timedelta(seconds=2 * i)

        # regime transitions
        r = rng.random()
        if r < 0.002:
            regime = rng.choice(["idle", "steady", "ramp"])
            rpm_target = {"idle": 0.5, "steady": 20.0, "ramp": 250.0}[regime]

        # rpm
        rpm = rpm_target + rng.normal(0, max(0.5, rpm_target * 0.04))
        rpm = max(0.0, rpm)

        motor_on = rpm > 5

        # sensor values scale with rpm
        load = min(1.0, rpm / 250.0) if motor_on else 0.0
        current = (5.0 + load * 37.0) + rng.normal(0, 1.2)
        torque = (load * 120.0 * rng.choice([1, -1], p=[0.85, 0.15])) + rng.normal(0, 3)
        dc_voltage = 550.0 + rng.normal(0, 4)
        temperature = (25.0 + load * 45.0) + rng.normal(0, 1.5)
        vibration = (0.2 + load * 2.8) + rng.normal(0, 0.2)

        is_anomaly = rng.random() < anomaly_rate
        if is_anomaly:
            field = rng.choice(["current", "temperature", "vibration"])
            if field == "current":
                current += rng.uniform(15, 30) * rng.choice([-1, 1])
            elif field == "temperature":
                temperature += rng.uniform(20, 40)
            else:
                vibration += rng.uniform(3, 8)

        rows.append({
            "ts": t.isoformat(),
            "rpm": round(float(max(0, rpm)), 2),
            "current": round(float(current), 3),
            "torque": round(float(torque), 3),
            "dc_voltage": round(float(dc_voltage), 3),
            "temperature": round(float(temperature), 3),
            "vibration": round(float(max(0, vibration)), 3),
        })

    return pd.DataFrame(rows)
