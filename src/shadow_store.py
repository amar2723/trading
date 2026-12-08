from __future__ import annotations

"""
SQLite Historical Replay & Shadow Validation Store.

Persists verified closed OHLC bars and every signal decision (confirmed or
vetoed) for the 4-8 week Octa MT5 shadow phase and offline replay.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHADOW_DB = ROOT / "reports" / "xauusd_shadow.db"


class ShadowStore:
    """Thread-safe SQLite persistence for OHLC replay and shadow signal decisions."""

    def __init__(self, db_path: str | Path = DEFAULT_SHADOW_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlc_bars (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    tick_volume REAL DEFAULT 0.0,
                    data_source TEXT DEFAULT '',
                    PRIMARY KEY (symbol, timeframe, timestamp_utc)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    bar_time_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    action TEXT NOT NULL,
                    entry REAL NOT NULL,
                    sl REAL NOT NULL,
                    tp1 REAL NOT NULL,
                    tp2 REAL NOT NULL,
                    spread_usd REAL DEFAULT 0.0,
                    risk_usd REAL DEFAULT 0.0,
                    lot_size REAL DEFAULT 0.0,
                    confirmed INTEGER NOT NULL,
                    veto_code TEXT DEFAULT '',
                    gate_trace_json TEXT DEFAULT '[]',
                    data_source TEXT DEFAULT '',
                    outcome_r REAL,
                    resolved_at_utc TEXT
                )
                """
            )
            conn.commit()

    def record_bars(self, df: pd.DataFrame, symbol: str, timeframe: str) -> int:
        """Persist closed OHLC bars idempotently for historical replay."""
        if df is None or df.empty:
            return 0
        rows = []
        default_src = str(df["data_source"].iloc[-1]) if "data_source" in df.columns else ""
        for _, r in df.iterrows():
            ts = str(r["timestamp"])
            rows.append(
                (
                    symbol,
                    timeframe.upper(),
                    ts,
                    float(r["open"]),
                    float(r["high"]),
                    float(r["low"]),
                    float(r["close"]),
                    float(r.get("tick_volume", r.get("volume", 0.0)) or 0.0),
                    str(r.get("data_source", default_src)),
                )
            )
        with self._connect() as conn:
            cur = conn.executemany(
                """
                INSERT OR IGNORE INTO ohlc_bars
                (symbol, timeframe, timestamp_utc, open, high, low, close, tick_volume, data_source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def load_bars(self, symbol: str, timeframe: str, limit: int = 500) -> pd.DataFrame:
        """Load stored OHLC bars in chronological order for deterministic replay."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp_utc AS timestamp, open, high, low, close, tick_volume, data_source
                FROM ohlc_bars
                WHERE symbol = ? AND timeframe = ?
                ORDER BY timestamp_utc DESC
                LIMIT ?
                """,
                (symbol, timeframe.upper(), int(limit)),
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([dict(r) for r in reversed(rows)])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None)
        df["volume"] = df["tick_volume"]
        return df

    def record_decision(
        self,
        *,
        bar_time_utc: str,
        symbol: str,
        timeframe: str,
        strategy_name: str,
        action: str,
        entry: float,
        sl: float,
        tp1: float,
        tp2: float,
        spread_usd: float,
        risk_usd: float,
        lot_size: float,
        confirmed: bool,
        veto_code: str | None = None,
        gate_trace: list[dict[str, Any]] | None = None,
        data_source: str = "",
    ) -> int:
        """Record a single shadow signal evaluation."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO signal_decisions (
                    created_at_utc, bar_time_utc, symbol, timeframe, strategy_name,
                    action, entry, sl, tp1, tp2, spread_usd, risk_usd, lot_size,
                    confirmed, veto_code, gate_trace_json, data_source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    str(bar_time_utc),
                    symbol,
                    timeframe.upper(),
                    strategy_name,
                    action,
                    float(entry),
                    float(sl),
                    float(tp1),
                    float(tp2),
                    float(spread_usd),
                    float(risk_usd),
                    float(lot_size),
                    1 if confirmed else 0,
                    str(veto_code or ""),
                    json.dumps(gate_trace or []),
                    str(data_source),
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def get_recent_decisions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM signal_decisions ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_strategy_summary(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    strategy_name,
                    COUNT(*) AS total_evaluations,
                    SUM(CASE WHEN action != 'HOLD' THEN 1 ELSE 0 END) AS actionable_candidates,
                    SUM(CASE WHEN confirmed = 1 THEN 1 ELSE 0 END) AS confirmed_signals,
                    ROUND(AVG(CASE WHEN outcome_r IS NOT NULL THEN outcome_r END), 3) AS avg_outcome_r
                FROM signal_decisions
                GROUP BY strategy_name
                ORDER BY confirmed_signals DESC, actionable_candidates DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]
