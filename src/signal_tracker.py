from __future__ import annotations

"""
Signal Lifecycle & Follow-Up Transition Tracker (Alerts-Only v1).

Follows every confirmed signal through its lifecycle:
- CONFIRMED -> ENTRY_ACTIVE
- ENTRY_ACTIVE -> TP1_REACHED
- ENTRY_ACTIVE / TP1_REACHED -> TP2_REACHED (closes tracking)
- ENTRY_ACTIVE -> STOP_CONDITION_REACHED (closes tracking)
- CONFIRMED -> EXPIRED (if entry not activated within `expires_after_bars`)
- ENTRY_ACTIVE -> TIME_EXIT_CONDITION (if `max_hold_bars` exceeded without exit)

Persists active signals and sent transitions in SQLite and deduplicates
Telegram follow-up alerts by `(signal_id, transition)` across restarts.
"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKER_DB = ROOT / "reports" / "xauusd_shadow.db"


@dataclass(frozen=True)
class SignalTransition:
    signal_id: str
    symbol: str
    direction: str
    strategy_name: str
    transition: str
    trigger_price: float
    entry: float
    sl: float
    tp1: float
    tp2: float
    bar_time_utc: str
    telegram_text: str


class SignalTracker:
    """Tracks confirmed alert signals through entry activation and exit/expiry."""

    def __init__(self, db_path: str | Path = DEFAULT_TRACKER_DB):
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
                CREATE TABLE IF NOT EXISTS tracked_signals (
                    signal_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    entry REAL NOT NULL,
                    sl REAL NOT NULL,
                    tp1 REAL NOT NULL,
                    tp2 REAL NOT NULL,
                    state TEXT NOT NULL,
                    opened_bar_time TEXT NOT NULL,
                    last_bar_time TEXT DEFAULT '',
                    bars_elapsed INTEGER DEFAULT 0,
                    expires_after_bars INTEGER DEFAULT 3,
                    max_hold_bars INTEGER DEFAULT 48,
                    closed_at_utc TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sent_signal_transitions (
                    signal_id TEXT NOT NULL,
                    transition TEXT NOT NULL,
                    sent_at_utc TEXT NOT NULL,
                    trigger_price REAL NOT NULL,
                    bar_time_utc TEXT NOT NULL,
                    PRIMARY KEY (signal_id, transition)
                )
                """
            )
            conn.commit()

    def register_signal(
        self,
        *,
        signal_id: str,
        symbol: str,
        direction: str,
        strategy_name: str,
        entry: float,
        sl: float,
        tp1: float,
        tp2: float,
        opened_bar_time: str,
        expires_after_bars: int = 3,
        max_hold_bars: int = 48,
        initial_state: str = "CONFIRMED",
    ) -> bool:
        """Register a newly confirmed signal idempotently."""
        if not signal_id or direction not in ("BUY", "SELL"):
            return False
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO tracked_signals (
                    signal_id, symbol, direction, strategy_name,
                    entry, sl, tp1, tp2, state, opened_bar_time,
                    last_bar_time, bars_elapsed, expires_after_bars, max_hold_bars
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    str(signal_id),
                    str(symbol),
                    str(direction),
                    str(strategy_name),
                    float(entry),
                    float(sl),
                    float(tp1),
                    float(tp2),
                    str(initial_state),
                    str(opened_bar_time),
                    str(opened_bar_time),
                    int(expires_after_bars),
                    int(max_hold_bars),
                ),
            )
            conn.commit()
            return int(cur.rowcount or 0) > 0

    def _record_transition_if_new(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        transition: str,
        trigger_price: float,
        bar_time_utc: str,
    ) -> SignalTransition | None:
        now_iso = datetime.now(timezone.utc).isoformat()
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO sent_signal_transitions (
                signal_id, transition, sent_at_utc, trigger_price, bar_time_utc
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (row["signal_id"], transition, now_iso, float(trigger_price), str(bar_time_utc)),
        )
        if int(cur.rowcount or 0) == 0:
            return None

        text = self._format_transition_message(row, transition, trigger_price, bar_time_utc)
        return SignalTransition(
            signal_id=row["signal_id"],
            symbol=row["symbol"],
            direction=row["direction"],
            strategy_name=row["strategy_name"],
            transition=transition,
            trigger_price=float(trigger_price),
            entry=float(row["entry"]),
            sl=float(row["sl"]),
            tp1=float(row["tp1"]),
            tp2=float(row["tp2"]),
            bar_time_utc=str(bar_time_utc),
            telegram_text=text,
        )

    @staticmethod
    def _format_transition_message(
        row: sqlite3.Row,
        transition: str,
        trigger_price: float,
        bar_time_utc: str,
    ) -> str:
        label = transition.replace("_", " ")
        icon = {
            "ENTRY_ACTIVE": "⚡",
            "TP1_REACHED": "🎯",
            "TP2_REACHED": "🏆",
            "STOP_CONDITION_REACHED": "🛑",
            "EXPIRED": "⌛",
            "TIME_EXIT_CONDITION": "⏱️",
            "INVALIDATED": "🚫",
        }.get(transition, "📌")
        return (
            f"{icon} *{row['symbol']} | {row['direction']} | {label}*\n"
            f"• *Signal ID:* `{row['signal_id']}`\n"
            f"• *Strategy:* `{row['strategy_name']}`\n"
            f"• *Trigger Price:* `${trigger_price:.2f}` (Bar `{bar_time_utc}` UTC)\n"
            f"• *Plan:* Entry `${row['entry']:.2f}` | SL `${row['sl']:.2f}` | TP1 `${row['tp1']:.2f}` | TP2 `${row['tp2']:.2f}`\n"
            "• *Status:* `ALERT ONLY — no order placed`"
        )

    @staticmethod
    def _parse_utc_ts(ts_str: str) -> datetime | None:
        raw = str(ts_str or "").strip()
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        except ValueError:
            return None

    def invalidate_signal(
        self,
        *,
        signal_id: str,
        trigger_price: float,
        bar_time_utc: str,
        reason: str = "Structure invalidated",
    ) -> SignalTransition | None:
        """Invalidate an open signal before target/stop and return deduplicated alert."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM tracked_signals
                WHERE signal_id = ? AND state IN ('CONFIRMED', 'ENTRY_ACTIVE', 'TP1_REACHED')
                """,
                (str(signal_id),),
            ).fetchone()
            if row is None:
                return None
            tr = self._record_transition_if_new(conn, row, "INVALIDATED", trigger_price, bar_time_utc)
            conn.execute(
                """
                UPDATE tracked_signals
                SET state = 'INVALIDATED', last_bar_time = ?, closed_at_utc = ?
                WHERE signal_id = ?
                """,
                (str(bar_time_utc), now_iso, str(signal_id)),
            )
            conn.commit()
            if tr is not None:
                return SignalTransition(
                    signal_id=tr.signal_id,
                    symbol=tr.symbol,
                    direction=tr.direction,
                    strategy_name=tr.strategy_name,
                    transition=tr.transition,
                    trigger_price=tr.trigger_price,
                    entry=tr.entry,
                    sl=tr.sl,
                    tp1=tr.tp1,
                    tp2=tr.tp2,
                    bar_time_utc=tr.bar_time_utc,
                    telegram_text=f"{tr.telegram_text}\n• *Reason:* {reason}",
                )
        return None

    def evaluate_bar(
        self,
        *,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        bar_time_utc: str,
        bid: float | None = None,
        ask: float | None = None,
        spread_usd: float = 0.0,
    ) -> list[SignalTransition]:
        """
        Evaluate all open tracked signals against the latest closed bar and quote.
        Skips any historical candle at or before `opened_bar_time` / `last_bar_time`.
        Returns deduplicated `SignalTransition` alerts to send via Telegram.
        """
        transitions: list[SignalTransition] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        eff_spread = max(0.0, float(spread_usd or 0.0))
        bar_dt = self._parse_utc_ts(bar_time_utc)

        exec_long_exit = float(bid) if (bid is not None and bid > 0) else float(bar_close)
        exec_short_exit = float(ask) if (ask is not None and ask > 0) else float(bar_close) + eff_spread
        ask_low = float(bar_low) + eff_spread
        ask_high = float(bar_high) + eff_spread

        with self._connect() as conn:
            active_rows = conn.execute(
                """
                SELECT * FROM tracked_signals
                WHERE state IN ('CONFIRMED', 'ENTRY_ACTIVE', 'TP1_REACHED')
                """
            ).fetchall()

            for row in active_rows:
                if str(row["last_bar_time"]) == str(bar_time_utc):
                    continue
                opened_dt = self._parse_utc_ts(row["opened_bar_time"])
                last_dt = self._parse_utc_ts(row["last_bar_time"])
                if bar_dt is not None and opened_dt is not None and bar_dt <= opened_dt:
                    continue
                if bar_dt is not None and last_dt is not None and bar_dt <= last_dt:
                    continue
                if bar_dt is None and (
                    str(bar_time_utc) <= str(row["opened_bar_time"])
                    or str(bar_time_utc) <= str(row["last_bar_time"])
                ):
                    continue

                sid = row["signal_id"]
                direction = row["direction"]
                state = row["state"]
                entry = float(row["entry"])
                sl = float(row["sl"])
                tp1 = float(row["tp1"])
                tp2 = float(row["tp2"])
                bars_elapsed = int(row["bars_elapsed"]) + 1
                expires_after = int(row["expires_after_bars"])
                max_hold = int(row["max_hold_bars"])
                new_state = state
                closed_at = None

                if state == "CONFIRMED":
                    if direction == "BUY":
                        entry_touched = (ask_low <= entry <= ask_high) or (
                            ask is not None and ask > 0 and float(ask) <= entry
                        )
                    else:
                        entry_touched = (bar_low <= entry <= bar_high) or (
                            bid is not None and bid > 0 and float(bid) >= entry
                        )

                    if entry_touched:
                        new_state = "ENTRY_ACTIVE"
                        tr = self._record_transition_if_new(conn, row, "ENTRY_ACTIVE", entry, bar_time_utc)
                        if tr is not None:
                            transitions.append(tr)
                    elif bars_elapsed >= expires_after:
                        new_state = "EXPIRED"
                        closed_at = now_iso
                        tr = self._record_transition_if_new(conn, row, "EXPIRED", bar_close, bar_time_utc)
                        if tr is not None:
                            transitions.append(tr)

                if new_state in ("ENTRY_ACTIVE", "TP1_REACHED"):
                    stop_hit = (bar_low <= sl or exec_long_exit <= sl) if direction == "BUY" else (
                        ask_high >= sl or exec_short_exit >= sl
                    )
                    tp2_hit = (bar_high >= tp2 or exec_long_exit >= tp2) if direction == "BUY" else (
                        ask_low <= tp2 or exec_short_exit <= tp2
                    )
                    tp1_hit = (bar_high >= tp1 or exec_long_exit >= tp1) if direction == "BUY" else (
                        ask_low <= tp1 or exec_short_exit <= tp1
                    )

                    # Conservative stop-first priority if both stop and target occur inside one bar
                    if stop_hit:
                        new_state = "STOP_CONDITION_REACHED"
                        closed_at = now_iso
                        tr = self._record_transition_if_new(conn, row, "STOP_CONDITION_REACHED", sl, bar_time_utc)
                        if tr is not None:
                            transitions.append(tr)
                    elif tp2_hit:
                        new_state = "TP2_REACHED"
                        closed_at = now_iso
                        tr = self._record_transition_if_new(conn, row, "TP2_REACHED", tp2, bar_time_utc)
                        if tr is not None:
                            transitions.append(tr)
                    elif tp1_hit and new_state == "ENTRY_ACTIVE":
                        new_state = "TP1_REACHED"
                        tr = self._record_transition_if_new(conn, row, "TP1_REACHED", tp1, bar_time_utc)
                        if tr is not None:
                            transitions.append(tr)
                    elif bars_elapsed >= max_hold:
                        new_state = "TIME_EXIT_CONDITION"
                        closed_at = now_iso
                        tr = self._record_transition_if_new(conn, row, "TIME_EXIT_CONDITION", bar_close, bar_time_utc)
                        if tr is not None:
                            transitions.append(tr)

                conn.execute(
                    """
                    UPDATE tracked_signals
                    SET state = ?, last_bar_time = ?, bars_elapsed = ?, closed_at_utc = ?
                    WHERE signal_id = ?
                    """,
                    (new_state, str(bar_time_utc), bars_elapsed, closed_at, sid),
                )
            conn.commit()

        return transitions

    def get_active_signals(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tracked_signals WHERE state IN ('CONFIRMED', 'ENTRY_ACTIVE', 'TP1_REACHED')"
            ).fetchall()
        return [dict(r) for r in rows]
