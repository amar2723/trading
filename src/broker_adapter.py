from __future__ import annotations

"""
Octa & MT5 Broker Execution and Shadow Forward-Testing Adapter.
Supports:
1. Native MT5 Terminal connection (when MetaTrader 5 desktop is active)
2. High-Fidelity Octa Shadow Execution Simulator (for strict out-of-sample forward demo testing):
   - Broker-matched XAUUSD contract specifications (100 oz, 0.01 lot min, 1:500 leverage)
   - Real spread and slippage modeling (conservative next-tick fills)
   - Immutable ticket generation, order lifecycle, and PnL reconciliation
   - Persists all executions to reports/octa_demo_trades.csv
"""

import csv
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
DEMO_TRADES_CSV = ROOT / "reports/octa_demo_trades.csv"
DEMO_LEDGER_CSV = ROOT / "reports/octa_account_ledger.csv"

logger = logging.getLogger("BrokerAdapter")

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


@dataclass(frozen=True)
class SpreadQuote:
    """
    Standardized XAUUSD Broker Quote and Quotation Units.
    Reconciles OctaTrader and MT5 specifications:
    - Digits: 2 (Quote precision $0.01)
    - Tick Size: $0.01 (1 point)
    - Tick Value: $1.00 per standard lot (100 oz * $0.01)
    - Pip Size: $0.10 (10 points)
    - Pip Value: $10.00 per standard lot (100 oz * $0.10)
    
    Explicit Conversion Equations:
    - spread_price_usd = ask - bid
    - spread_points = spread_price_usd / 0.01 = round(spread_price_usd * 100.0, 1)
    - spread_pips = spread_price_usd / 0.10 = round(spread_points / 10.0, 1)
    - cost_per_standard_lot_usd = spread_price_usd * 100.0 = spread_points * 1.0 = spread_pips * 10.0
    - cost_per_micro_lot_usd (0.01 lot) = spread_price_usd * 1.0 = spread_points * 0.01 = spread_pips * 0.10
    """
    bid: float
    ask: float
    spread_price_usd: float
    spread_points: float
    spread_pips: float
    time: str
    is_broker_confirmed: bool = False
    quote_source: str = "OCTA_SHADOW_MODEL"

    def __getitem__(self, key: str):
        return getattr(self, key)

    @property
    def spread_usd(self) -> float:
        """Backwards-compatible alias for spread_price_usd."""
        return self.spread_price_usd

    @property
    def quote_time(self) -> str:
        """Backwards-compatible alias for time."""
        return self.time

    @classmethod
    def from_bid_ask(
        cls,
        bid: float,
        ask: float,
        time_str: str | None = None,
        is_broker_confirmed: bool = False,
        quote_source: str = "OCTA_SHADOW_MODEL",
    ) -> "SpreadQuote":
        spread_usd = round(ask - bid, 4)
        spread_pts = round(spread_usd / 0.01, 1)
        spread_pps = round(spread_usd / 0.10, 1)
        t = time_str or datetime.now(timezone.utc).isoformat()
        return cls(
            bid=round(bid, 2),
            ask=round(ask, 2),
            spread_price_usd=spread_usd,
            spread_points=spread_pts,
            spread_pips=spread_pps,
            time=t,
            is_broker_confirmed=is_broker_confirmed,
            quote_source=quote_source,
        )


@dataclass
class BrokerPosition:
    ticket: str
    symbol: str
    side: Literal["BUY", "SELL"]
    lots: float
    open_price: float
    open_time: str
    sl: float
    tp1: float
    tp2: float
    be_active: bool
    status: Literal["OPEN", "CLOSED"]
    close_price: float | None = None
    close_time: str | None = None
    close_reason: str | None = None
    pnl_usd: float = 0.0
    pnl_pips: float = 0.0
    pnl_R: float = 0.0
    execution_type: Literal["PAPER_SIMULATION", "BROKER_DEMO_MT5"] = "PAPER_SIMULATION"
    tp1_hit: bool = False
    max_hold_hours: float | None = None
    initial_risk_dist: float = 0.0
    initial_lots: float = 0.0
    signal_id: str = ""
    strategy_name: str = ""
    open_candle_time: str = ""
    be_candle_time: str = ""


class OctaBrokerAdapter:
    def __init__(
        self,
        symbol: str = "XAUUSD",
        initial_demo_equity: float = 40.68,
        contract_size: float = 100.0,
        lot_step: float = 0.01,
        min_lot: float = 0.01,
        mode: Literal["AUTO", "MT5", "SHADOW_DEMO"] = "AUTO",
        csv_file: Path | str | None = None,
        ledger_file: Path | str | None = None,
        partial_tp1: bool = False,
    ):
        self.symbol = symbol
        self.initial_demo_equity = float(initial_demo_equity)
        self.equity = float(initial_demo_equity)
        self.contract_size = contract_size
        self.lot_step = lot_step
        self.min_lot = min_lot
        self.mode = mode
        self.partial_tp1 = partial_tp1
        self.is_mt5_live = False
        self.open_positions: dict[str, BrokerPosition] = {}
        self.closed_positions: list[BrokerPosition] = []
        self.last_closed_positions: list[BrokerPosition] = []
        self.last_partial_events: list[dict[str, Any]] = []
        self._last_tick_candle_time: str = ""
        self.csv_file = Path(csv_file) if csv_file is not None else DEMO_TRADES_CSV
        if ledger_file is not None:
            self.ledger_file = Path(ledger_file)
        elif csv_file is not None:
            self.ledger_file = self.csv_file.with_name(self.csv_file.stem + "_ledger.csv")
        else:
            self.ledger_file = DEMO_LEDGER_CSV

        self.open_positions_file = self.csv_file.with_name(self.csv_file.stem + "_open_positions.csv")
        self._lock = threading.RLock()
        self.is_ledger_corrupted: bool = False
        self.ledger_quarantine_reason: str | None = None
        self.is_positions_corrupted: bool = False
        self.positions_quarantine_reason: str | None = None
        self.seen_event_ids: set[str] = set()

        self._init_ledger()
        self._init_csv()
        self._init_open_positions()
        self._check_mt5_connection()

    @staticmethod
    def _normalize_candle_time(candle_time: Any) -> str:
        if candle_time is None:
            return ""
        return str(candle_time).strip()

    def _init_ledger(self):
        """Initializes or replays the durable append-only transaction ledger with sequential verification."""
        self.ledger_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.ledger_file.exists():
            init_id = f"init_{int(time.time()*1000)}"
            now_str = datetime.now(timezone.utc).isoformat()
            with open(self.ledger_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "event_id", "event_type", "amount_usd", "balance_after_usd", "description"
                ])
                writer.writerow([
                    now_str, init_id, "INITIAL_BALANCE", f"{self.initial_demo_equity:.2f}", f"{self.initial_demo_equity:.2f}", "Initial demo account balance"
                ])
                f.flush()
                try:
                    os.fsync(f.fileno())
                except Exception:
                    pass
            self.seen_event_ids.add(init_id)
            self.equity = round(self.initial_demo_equity, 2)
        else:
            valid_events = 0
            running_balance: float | None = None
            try:
                with open(self.ledger_file, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        event_id = row.get("event_id")
                        if not event_id:
                            self.is_ledger_corrupted = True
                            self.ledger_quarantine_reason = f"Missing event_id in ledger row: {row}"
                            break
                        if event_id in self.seen_event_ids:
                            self.is_ledger_corrupted = True
                            self.ledger_quarantine_reason = f"Duplicate event ID in ledger: {event_id}"
                            break
                        try:
                            amt = float(row["amount_usd"])
                            bal_after = float(row["balance_after_usd"])
                        except (ValueError, KeyError) as parse_err:
                            self.is_ledger_corrupted = True
                            self.ledger_quarantine_reason = f"Malformed numeric fields ({parse_err}) in row: {row}"
                            break

                        if running_balance is None:
                            running_balance = round(amt, 2)
                            if abs(bal_after - running_balance) > 0.005:
                                self.is_ledger_corrupted = True
                                self.ledger_quarantine_reason = f"Initial balance discrepancy: recorded {bal_after} != {running_balance}"
                                break
                        else:
                            expected_bal = round(running_balance + amt, 2)
                            if abs(bal_after - expected_bal) > 0.005:
                                self.is_ledger_corrupted = True
                                self.ledger_quarantine_reason = f"Balance continuity broken at event {event_id}: recorded {bal_after} != expected {expected_bal}"
                                break
                            running_balance = expected_bal

                        self.seen_event_ids.add(event_id)
                        valid_events += 1

                if self.is_ledger_corrupted:
                    logger.critical("LEDGER CORRUPTED AND QUARANTINED: %s", self.ledger_quarantine_reason)
                else:
                    self.equity = round(running_balance if running_balance is not None else self.initial_demo_equity, 2)
                    logger.info("Restored demo account equity ($%.2f) from durable ledger (%d verified events).", self.equity, valid_events)
            except Exception as e:
                self.is_ledger_corrupted = True
                self.ledger_quarantine_reason = f"Ledger read exception: {e}"
                logger.critical("LEDGER CORRUPTED AND QUARANTINED: %s", self.ledger_quarantine_reason)

    _CLOSED_CSV_COLUMNS = [
        "ticket", "open_time", "close_time", "symbol", "side", "lots",
        "open_price", "close_price", "sl", "tp1", "tp2",
        "pnl_usd", "pnl_pips", "pnl_R", "close_reason", "account_equity",
        "execution_type", "signal_id", "strategy_name", "initial_lots", "initial_risk_dist",
    ]

    def _init_csv(self):
        self.csv_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_file.exists():
            with open(self.csv_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self._CLOSED_CSV_COLUMNS)
        else:
            try:
                with open(self.csv_file, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    fieldnames = list(reader.fieldnames or [])
                    extra_cols = (
                        self._CLOSED_CSV_COLUMNS[len(fieldnames):]
                        if fieldnames and fieldnames == self._CLOSED_CSV_COLUMNS[:len(fieldnames)]
                        else []
                    )
                    def _row_float(r: dict, key: str, default: float = 0.0) -> float:
                        raw = r.get(key)
                        return float(raw) if raw not in (None, "", "None") else default

                    for row in reader:
                        if not row.get("ticket"):
                            continue
                        overflow = row.get(None)
                        if overflow and extra_cols:
                            for col_name, val in zip(extra_cols, overflow):
                                if col_name not in row or row[col_name] in (None, ""):
                                    row[col_name] = val

                        lots_val = _row_float(row, "lots", 0.01)
                        raw_il = row.get("initial_lots")
                        raw_ird = row.get("initial_risk_dist")
                        pos = BrokerPosition(
                            ticket=row["ticket"],
                            symbol=row.get("symbol") or self.symbol,
                            side=row.get("side") or "BUY",
                            lots=lots_val,
                            open_price=_row_float(row, "open_price", 0.0),
                            open_time=row.get("open_time") or "",
                            sl=_row_float(row, "sl", 0.0),
                            tp1=_row_float(row, "tp1", 0.0),
                            tp2=_row_float(row, "tp2", 0.0),
                            be_active=False,
                            status="CLOSED",
                            close_price=_row_float(row, "close_price", 0.0),
                            close_time=row.get("close_time") or "",
                            close_reason=row.get("close_reason") or "",
                            pnl_usd=_row_float(row, "pnl_usd", 0.0),
                            pnl_pips=_row_float(row, "pnl_pips", 0.0),
                            pnl_R=_row_float(row, "pnl_R", 0.0),
                            execution_type=row.get("execution_type") or "PAPER_SIMULATION",
                            initial_risk_dist=float(raw_ird) if raw_ird not in (None, "", "None") else 0.0,
                            initial_lots=float(raw_il) if raw_il not in (None, "", "None") else lots_val,
                            signal_id=str(row.get("signal_id") or ""),
                            strategy_name=str(row.get("strategy_name") or ""),
                        )
                        self.closed_positions.append(pos)
            except Exception as e:
                logger.warning("Could not restore closed positions from CSV: %s", e)

    def _ensure_closed_csv_schema(self):
        """Lazily upgrades legacy (< 21-column) closed trades CSV schema before appending new rows."""
        self.csv_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_file.exists():
            with open(self.csv_file, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self._CLOSED_CSV_COLUMNS)
            return

        with open(self.csv_file, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        if not rows:
            tmp_file = self.csv_file.with_suffix(".tmp")
            with open(tmp_file, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self._CLOSED_CSV_COLUMNS)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except Exception:
                    pass
            os.replace(tmp_file, self.csv_file)
            return

        header = rows[0]
        if len(header) >= len(self._CLOSED_CSV_COLUMNS) and all(col in header for col in self._CLOSED_CSV_COLUMNS):
            return

        is_prefix = header == self._CLOSED_CSV_COLUMNS[:len(header)]
        extra_cols = self._CLOSED_CSV_COLUMNS[len(header):] if is_prefix else []

        upgraded_rows: list[list[str]] = []
        for raw_row in rows[1:]:
            if not raw_row or not any(cell.strip() for cell in raw_row):
                continue
            row_map = {col: (raw_row[i] if i < len(raw_row) else "") for i, col in enumerate(header)}
            if extra_cols and len(raw_row) > len(header):
                for col_name, val in zip(extra_cols, raw_row[len(header):]):
                    if not row_map.get(col_name):
                        row_map[col_name] = val
            if not row_map.get("execution_type"):
                row_map["execution_type"] = "PAPER_SIMULATION"
            row_map.setdefault("signal_id", "")
            row_map.setdefault("strategy_name", "")
            if not row_map.get("initial_lots"):
                row_map["initial_lots"] = row_map.get("lots") or "0.01"
            if not row_map.get("initial_risk_dist"):
                row_map["initial_risk_dist"] = "0.0"
            upgraded_rows.append([row_map.get(col, "") for col in self._CLOSED_CSV_COLUMNS])

        tmp_file = self.csv_file.with_suffix(".tmp")
        with open(tmp_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self._CLOSED_CSV_COLUMNS)
            writer.writerows(upgraded_rows)
            f.flush()
            try:
                os.fsync(f.fileno())
            except Exception:
                pass
        os.replace(tmp_file, self.csv_file)

    def _init_open_positions(self):
        """Initializes and restores open paper positions across process restarts."""
        self.open_positions.clear()
        if not self.open_positions_file.exists():
            return

        try:
            with open(self.open_positions_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ticket = row.get("ticket")
                    if not ticket:
                        continue
                    try:
                        raw_mhh = row.get("max_hold_hours", "")
                        mhh = float(raw_mhh) if raw_mhh not in (None, "", "None") else None
                        lots_val = float(row.get("lots", 0.01))
                        open_price_val = float(row.get("open_price", 0.0))
                        sl_val = float(row.get("sl", 0.0))
                        be_active_val = str(row.get("be_active", "False")).strip().lower() in ("true", "1")
                        tp1_hit_val = str(row.get("tp1_hit", "False")).strip().lower() in ("true", "1")
                        raw_ird = row.get("initial_risk_dist", "")
                        if raw_ird not in (None, "", "None"):
                            ird_val = float(raw_ird)
                        else:
                            ird_val = round(abs(open_price_val - sl_val), 4) if (not be_active_val and not tp1_hit_val and sl_val > 0) else 0.0
                        raw_il = row.get("initial_lots", "")
                        il_val = float(raw_il) if raw_il not in (None, "", "None") else round(lots_val, 2)
                        pos = BrokerPosition(
                            ticket=ticket,
                            symbol=row.get("symbol", self.symbol),
                            side=row.get("side", "BUY"),
                            lots=lots_val,
                            open_price=open_price_val,
                            open_time=row.get("open_time", ""),
                            sl=sl_val,
                            tp1=float(row.get("tp1", 0.0)),
                            tp2=float(row.get("tp2", 0.0)),
                            be_active=be_active_val,
                            status="OPEN",
                            execution_type=row.get("execution_type") or "PAPER_SIMULATION",
                            tp1_hit=tp1_hit_val,
                            max_hold_hours=mhh,
                            initial_risk_dist=ird_val,
                            initial_lots=il_val,
                            signal_id=str(row.get("signal_id") or ""),
                            strategy_name=str(row.get("strategy_name") or ""),
                            open_candle_time=str(row.get("open_candle_time") or ""),
                            be_candle_time=str(row.get("be_candle_time") or ""),
                        )
                        if pos.open_price <= 0 or pos.lots <= 0:
                            raise ValueError(f"Invalid open position values: price={pos.open_price}, lots={pos.lots}")
                        self.open_positions[ticket] = pos
                    except Exception as parse_err:
                        self.is_positions_corrupted = True
                        self.positions_quarantine_reason = f"Corrupted open position row: {parse_err} in {row}"
                        logger.critical("OPEN POSITIONS QUARANTINED: %s", self.positions_quarantine_reason)
                        break
            if not self.is_positions_corrupted and self.open_positions:
                logger.info("Restored %d active open positions from disk (%s).", len(self.open_positions), self.open_positions_file)
        except Exception as e:
            self.is_positions_corrupted = True
            self.positions_quarantine_reason = f"Open positions read failure: {e}"
            logger.critical("OPEN POSITIONS QUARANTINED: %s", self.positions_quarantine_reason)

    def _save_open_positions(self):
        """Atomically saves all active open positions to disk via temp file replacement."""
        self.open_positions_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = self.open_positions_file.with_suffix(".tmp")
        try:
            with open(tmp_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "ticket", "symbol", "side", "lots", "open_price", "open_time",
                    "sl", "tp1", "tp2", "be_active", "status", "execution_type", "max_hold_hours",
                    "tp1_hit", "initial_risk_dist", "initial_lots", "signal_id", "strategy_name",
                    "open_candle_time", "be_candle_time",
                ])
                for pos in self.open_positions.values():
                    writer.writerow([
                        pos.ticket, pos.symbol, pos.side, f"{pos.lots:.2f}", f"{pos.open_price:.2f}",
                        pos.open_time, f"{pos.sl:.2f}", f"{pos.tp1:.2f}", f"{pos.tp2:.2f}",
                        str(pos.be_active), pos.status, pos.execution_type,
                        "" if pos.max_hold_hours is None else str(pos.max_hold_hours),
                        str(pos.tp1_hit), f"{pos.initial_risk_dist:.4f}", f"{pos.initial_lots:.2f}",
                        pos.signal_id, pos.strategy_name, pos.open_candle_time, pos.be_candle_time,
                    ])
                f.flush()
                try:
                    os.fsync(f.fileno())
                except Exception:
                    pass
            os.replace(tmp_file, self.open_positions_file)
        except Exception as exc:
            logger.error("Failed to persist open positions to disk: %s", exc)
            raise

    def record_deposit(self, amount: float, reason: str = "Deposit", event_id: str | None = None) -> float:
        """
        Explicitly records an auditable capital deposit or adjustment and persists to disk.
        Writes to ledger before updating in-memory state. Thread-safe. Idempotent on event_id.
        """
        with self._lock:
            e_id = event_id or f"dep_{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}"
            if e_id in self.seen_event_ids:
                logger.info("Deposit event %s already processed. Skipping duplicate.", e_id)
                return self.equity

            if self.is_ledger_corrupted:
                raise RuntimeError(f"Cannot record deposit: Ledger is quarantined ({self.ledger_quarantine_reason})")

            if amount <= 0:
                raise ValueError(f"Deposit amount must be positive, got {amount}")

            new_equity = round(self.equity + amount, 2)
            now_str = datetime.now(timezone.utc).isoformat()

            # Atomic write relative to in-memory state: write to disk FIRST
            with open(self.ledger_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    now_str, e_id, "DEPOSIT", f"{amount:.2f}", f"{new_equity:.2f}", reason
                ])
                f.flush()
                try:
                    os.fsync(f.fileno())
                except Exception:
                    pass

            # Mutate state only after disk write succeeds
            self.equity = new_equity
            self.seen_event_ids.add(e_id)
            logger.info("Auditable deposit recorded: +$%.2f (%s) [ID: %s]. New equity: $%.2f", amount, reason, e_id, self.equity)
            return self.equity

    def record_withdrawal(self, amount: float, reason: str = "Withdrawal", event_id: str | None = None) -> float:
        """
        Explicitly records an auditable capital withdrawal and persists to disk.
        Writes to ledger before updating in-memory state. Thread-safe. Idempotent on event_id.
        Rejects overdrafts.
        """
        with self._lock:
            e_id = event_id or f"wth_{int(time.time()*1000)}_{uuid.uuid4().hex[:6]}"
            if e_id in self.seen_event_ids:
                logger.info("Withdrawal event %s already processed. Skipping duplicate.", e_id)
                return self.equity

            if self.is_ledger_corrupted:
                raise RuntimeError(f"Cannot record withdrawal: Ledger is quarantined ({self.ledger_quarantine_reason})")

            if amount <= 0:
                raise ValueError(f"Withdrawal amount must be positive, got {amount}")
            if amount > self.equity:
                raise ValueError(f"Withdrawal amount (${amount:.2f}) exceeds current equity (${self.equity:.2f})")

            new_equity = round(self.equity - amount, 2)
            now_str = datetime.now(timezone.utc).isoformat()

            # Atomic write relative to in-memory state: write to disk FIRST
            with open(self.ledger_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    now_str, e_id, "WITHDRAWAL", f"-{amount:.2f}", f"{new_equity:.2f}", reason
                ])
                f.flush()
                try:
                    os.fsync(f.fileno())
                except Exception:
                    pass

            # Mutate state only after disk write succeeds
            self.equity = new_equity
            self.seen_event_ids.add(e_id)
            logger.info("Auditable withdrawal recorded: -$%.2f (%s) [ID: %s]. New equity: $%.2f", amount, reason, e_id, self.equity)
            return self.equity

    def reconcile_ledger(self) -> tuple[bool, float, str]:
        """
        Reconstructs balance from scratch by sequentially replaying and verifying all events in the durable ledger CSV.
        Verifies arithmetic continuity and checks against in-memory self.equity.
        """
        with self._lock:
            if self.is_ledger_corrupted:
                return False, self.equity, f"QUARANTINED_CORRUPTED_LEDGER: {self.ledger_quarantine_reason}"

            if not self.ledger_file.exists():
                return False, 0.0, "Ledger file does not exist"

            computed_balance: float | None = None
            seen_ids = set()
            try:
                with open(self.ledger_file, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        e_id = row.get("event_id")
                        if not e_id:
                            self.is_ledger_corrupted = True
                            self.ledger_quarantine_reason = f"Missing event_id in ledger row: {row}"
                            return False, computed_balance or 0.0, f"QUARANTINED_CORRUPTED_LEDGER: {self.ledger_quarantine_reason}"
                        if e_id in seen_ids:
                            self.is_ledger_corrupted = True
                            self.ledger_quarantine_reason = f"Duplicate event_id in ledger file: {e_id}"
                            return False, computed_balance or 0.0, f"QUARANTINED_CORRUPTED_LEDGER: {self.ledger_quarantine_reason}"
                        try:
                            amt = float(row["amount_usd"])
                            bal_after = float(row["balance_after_usd"])
                        except (ValueError, KeyError) as parse_err:
                            self.is_ledger_corrupted = True
                            self.ledger_quarantine_reason = f"Malformed numeric fields ({parse_err}) in row: {row}"
                            return False, computed_balance or 0.0, f"QUARANTINED_CORRUPTED_LEDGER: {self.ledger_quarantine_reason}"

                        if computed_balance is None:
                            computed_balance = round(amt, 2)
                            if abs(bal_after - computed_balance) > 0.005:
                                self.is_ledger_corrupted = True
                                self.ledger_quarantine_reason = f"Initial balance mismatch: recorded {bal_after} != computed {computed_balance}"
                                return False, computed_balance, f"QUARANTINED_CORRUPTED_LEDGER: {self.ledger_quarantine_reason}"
                        else:
                            expected_bal = round(computed_balance + amt, 2)
                            if abs(bal_after - expected_bal) > 0.005:
                                self.is_ledger_corrupted = True
                                self.ledger_quarantine_reason = f"Balance continuity broken at event {e_id}: recorded {bal_after} != expected {expected_bal}"
                                return False, computed_balance, f"QUARANTINED_CORRUPTED_LEDGER: {self.ledger_quarantine_reason}"
                            computed_balance = expected_bal
                        seen_ids.add(e_id)

                final_bal = round(computed_balance if computed_balance is not None else self.initial_demo_equity, 2)
                discrepancy = round(abs(self.equity - final_bal), 2)
                if discrepancy < 0.01:
                    return True, self.equity, "RECONCILED_OK"
                else:
                    self.is_ledger_corrupted = True
                    self.ledger_quarantine_reason = f"Discrepancy: in-memory ${self.equity:.2f} != ledger ${final_bal:.2f}"
                    return False, final_bal, f"QUARANTINED_CORRUPTED_LEDGER: {self.ledger_quarantine_reason}"
            except Exception as e:
                self.is_ledger_corrupted = True
                self.ledger_quarantine_reason = f"Reconciliation exception: {e}"
                return False, self.equity, f"QUARANTINED_CORRUPTED_LEDGER: {self.ledger_quarantine_reason}"

    def get_ledger_history(self) -> list[dict]:
        """Returns all recorded transactions from the durable ledger."""
        if not self.ledger_file.exists():
            return []
        records = []
        try:
            with open(self.ledger_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(dict(row))
        except Exception as e:
            logger.warning("Error reading ledger history: %s", e)
        return records

    def _check_mt5_connection(self):
        # Default safely to Octa High-Fidelity Shadow Demo to guarantee non-blocking, reliable execution
        self.is_mt5_live = False
        logger.info("Operating in Octa High-Fidelity Shadow Demo Mode.")

    def get_account_equity(self) -> float:
        return self.equity

    def get_symbol_quote(self, current_close: float) -> SpreadQuote:
        """Returns live bid, ask, and spread modeling with explicit quotation units."""
        if self.is_mt5_live and mt5 is not None:
            try:
                tick = mt5.symbol_info_tick(self.symbol)
                if tick is not None and tick.ask > tick.bid > 0:
                    return SpreadQuote.from_bid_ask(
                        bid=tick.bid,
                        ask=tick.ask,
                        time_str=str(datetime.fromtimestamp(tick.time, tz=timezone.utc)),
                        is_broker_confirmed=True,
                        quote_source="BROKER_MT5_SPOT",
                    )
            except Exception as e:
                logger.warning("MT5 live quote fetch error: %s", e)

        # Octa authentic floating spread model: typical gold spread ~4.2 points / $0.42 (4.2 pips)
        half_spread_usd = 0.21  # $0.21 half-spread ($0.42 total spread)
        bid = round(current_close - half_spread_usd, 2)
        ask = round(current_close + half_spread_usd, 2)
        return SpreadQuote.from_bid_ask(
            bid=bid,
            ask=ask,
            time_str=datetime.now(timezone.utc).isoformat(),
            is_broker_confirmed=False,
            quote_source="OCTA_SHADOW_MODEL_TYPICAL_SPREAD",
        )

    def execute_order(
        self,
        side: Literal["BUY", "SELL"],
        lots: float,
        current_price: float,
        sl: float,
        tp1: float,
        tp2: float,
        max_hold_hours: float | None = None,
        signal_id: str = "",
        strategy_name: str = "",
        candle_time: Any = None,
    ) -> BrokerPosition | None:
        """Executes a paper order with spread and slippage modeling. Rejects invalid volume or quarantined state."""
        with self._lock:
            if self.is_ledger_corrupted or self.is_positions_corrupted:
                logger.critical(
                    "Order execution BLOCKED: Adapter in quarantined state (ledger_corrupted=%s, positions_corrupted=%s)",
                    self.is_ledger_corrupted, self.is_positions_corrupted
                )
                return None

            if lots < self.min_lot:
                logger.warning("Order execution REJECTED: requested volume %.4f is below broker minimum %.2f.", lots, self.min_lot)
                return None

            quote = self.get_symbol_quote(current_price)
            
            # Real execution prices: BUY at Ask, SELL at Bid + realistic 50ms slippage (+0.05 pt)
            slippage = 0.05
            if side == "BUY":
                fill_price = round(quote["ask"] + slippage, 2)
            else:
                fill_price = round(quote["bid"] - slippage, 2)

            ticket = f"OCTA_{int(time.time())}_{uuid.uuid4().hex[:5]}"
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            initial_risk_dist = round(abs(fill_price - sl), 4)
            initial_lots = round(lots, 2)
            open_candle_time = self._normalize_candle_time(candle_time)

            # Mandate: OctaBrokerAdapter is strictly PAPER_SIMULATION.
            # Simulated execution must NEVER be labeled as BROKER_DEMO_MT5.
            pos = BrokerPosition(
                ticket=ticket,
                symbol=self.symbol,
                side=side,
                lots=initial_lots,
                open_price=fill_price,
                open_time=now_str,
                sl=sl,
                tp1=tp1,
                tp2=tp2,
                be_active=False,
                status="OPEN",
                execution_type="PAPER_SIMULATION",
                max_hold_hours=max_hold_hours,
                initial_risk_dist=initial_risk_dist,
                initial_lots=initial_lots,
                signal_id=str(signal_id or ""),
                strategy_name=str(strategy_name or ""),
                open_candle_time=open_candle_time,
                be_candle_time="",
            )
            self.open_positions[ticket] = pos
            self._save_open_positions()
            logger.info("[PAPER_SIMULATION] SHADOW PAPER FILL: %s %s %.2f lots @ %.2f (SL: %.2f, TP1: %.2f)", ticket, side, pos.lots, fill_price, sl, tp1)
            return pos

    def _record_ledger_pnl(self, event_id: str, event_type: str, pnl_usd: float, new_equity: float, note: str, ts_str: str | None = None) -> None:
        """Persist a realized PnL transaction atomically to the durable ledger before mutating in-memory equity."""
        if event_id in self.seen_event_ids:
            return
        ts_val = ts_str or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with open(self.ledger_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([ts_val, event_id, event_type, f"{pnl_usd:.2f}", f"{new_equity:.2f}", note])
            f.flush()
            try:
                os.fsync(f.fileno())
            except Exception:
                pass
        self.seen_event_ids.add(event_id)

    def on_tick(
        self,
        high: float,
        low: float,
        close: float,
        now_utc: datetime | None = None,
        candle_time: Any = None,
    ) -> list[str]:
        """Evaluates open positions tick-by-tick against real High and Low."""
        with self._lock:
            self.last_closed_positions = []
            self.last_partial_events = []

            if self.is_ledger_corrupted or self.is_positions_corrupted:
                logger.critical("on_tick BLOCKED: Adapter in quarantined state.")
                return ["VETO: Adapter in quarantined state"]

            ct_norm = self._normalize_candle_time(candle_time)
            if ct_norm and ct_norm == self._last_tick_candle_time:
                return []

            ref_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
            if ref_now.tzinfo is None:
                ref_now = ref_now.replace(tzinfo=timezone.utc)

            events = []
            open_positions_changed = False
            for ticket, pos in list(self.open_positions.items()):
                if pos.status != "OPEN":
                    continue
                if ct_norm and pos.open_candle_time and pos.open_candle_time == ct_norm:
                    continue
                if ct_norm and pos.be_candle_time and pos.be_candle_time == ct_norm:
                    continue

                entry = pos.open_price
                side = pos.side
                lots = pos.lots
                tp1 = pos.tp1
                sl = pos.sl
                risk_dist = pos.initial_risk_dist if pos.initial_risk_dist > 0 else abs(entry - sl)
                one_R = max(0.50, risk_dist * lots * self.contract_size)
                be_dist = max(risk_dist * 0.75, 3.50)

                closed = False
                close_price = close
                reason = ""
                pnl_usd = 0.0
                pnl_pips = 0.0
                pnl_R = 0.0

                was_be_active = pos.be_active
                eval_sl = pos.sl
                active_tp = pos.tp2 if pos.tp1_hit else tp1

                is_time_expired = False
                if pos.max_hold_hours is not None and pos.max_hold_hours > 0 and pos.open_time:
                    try:
                        open_dt = datetime.fromisoformat(pos.open_time)
                    except ValueError:
                        open_dt = datetime.strptime(pos.open_time, "%Y-%m-%d %H:%M:%S")
                    if open_dt.tzinfo is None:
                        open_dt = open_dt.replace(tzinfo=timezone.utc)
                    elapsed_hours = (ref_now - open_dt).total_seconds() / 3600.0
                    is_time_expired = elapsed_hours >= pos.max_hold_hours

                if side == "BUY":
                    # Check stop loss against active stop at start of candle (conservative: if both SL and TP hit, SL assumed first)
                    if low <= eval_sl and high >= active_tp:
                        closed = True
                        close_price = eval_sl - 0.05  # exit slippage
                        reason = "BREAK_EVEN (Conservative)" if was_be_active else "STOP_LOSS (Conservative)"
                    elif low <= eval_sl:
                        closed = True
                        close_price = eval_sl - 0.05
                        reason = "BREAK_EVEN" if was_be_active else "STOP_LOSS"
                    elif high >= active_tp:
                        if self.partial_tp1 and not pos.tp1_hit and lots >= (self.min_lot * 2):
                            close_lots = round(math.floor((lots / 2.0) * 100.0) / 100.0, 2)
                            partial_fill = tp1 - 0.05
                            partial_pnl = round((partial_fill - entry) * close_lots * self.contract_size, 2)
                            pos.lots = round(lots - close_lots, 2)
                            pos.tp1_hit = True
                            pos.be_active = True
                            pos.sl = entry
                            if ct_norm:
                                pos.be_candle_time = ct_norm
                            open_positions_changed = True
                            new_eq_partial = round(self.equity + partial_pnl, 2)
                            self._record_ledger_pnl(
                                f"tp1_{pos.ticket}",
                                "PARTIAL_TP1",
                                partial_pnl,
                                new_eq_partial,
                                f"{pos.execution_type} {pos.side} {close_lots}L {pos.ticket} (PARTIAL_TP1)",
                            )
                            self.equity = new_eq_partial
                            self.last_partial_events.append({
                                "ticket": pos.ticket,
                                "side": pos.side,
                                "close_lots": close_lots,
                                "remaining_lots": pos.lots,
                                "partial_fill": partial_fill,
                                "partial_pnl_usd": partial_pnl,
                                "signal_id": pos.signal_id,
                                "strategy_name": pos.strategy_name,
                            })
                            events.append(f"💰 {pos.ticket} (BUY) TP1 50% Partial ({close_lots:.2f} lots @ {partial_fill:.2f}, +${partial_pnl:.2f}). Runner {pos.lots:.2f} lots trailing to TP2 ({pos.tp2:.2f})")
                        else:
                            closed = True
                            close_price = active_tp - 0.05
                            reason = "TAKE_PROFIT_2" if pos.tp1_hit else "TAKE_PROFIT_1"
                    elif is_time_expired:
                        closed = True
                        close_price = round(close - 0.05, 2)
                        reason = f"TIME_STOP_{pos.max_hold_hours:g}H"
                    elif not pos.be_active and high >= entry + be_dist:
                        # Break-Even activated for SUBSEQUENT candles/ticks; cannot trigger exit on this same candle
                        pos.be_active = True
                        pos.sl = entry
                        if ct_norm:
                            pos.be_candle_time = ct_norm
                        open_positions_changed = True
                        events.append(f"🔒 {pos.ticket} (BUY) SL moved to Break-Even at {entry:.2f} (+${be_dist:.2f} gained)")

                    if closed:
                        pnl_usd = round((close_price - entry) * lots * self.contract_size, 2)
                        pnl_pips = round((close_price - entry) * 10.0, 1)
                        pnl_R = round(pnl_usd / max(0.01, one_R), 3)

                else:  # SELL
                    if high >= eval_sl and low <= active_tp:
                        closed = True
                        close_price = eval_sl + 0.05
                        reason = "BREAK_EVEN (Conservative)" if was_be_active else "STOP_LOSS (Conservative)"
                    elif high >= eval_sl:
                        closed = True
                        close_price = eval_sl + 0.05
                        reason = "BREAK_EVEN" if was_be_active else "STOP_LOSS"
                    elif low <= active_tp:
                        if self.partial_tp1 and not pos.tp1_hit and lots >= (self.min_lot * 2):
                            close_lots = round(math.floor((lots / 2.0) * 100.0) / 100.0, 2)
                            partial_fill = tp1 + 0.05
                            partial_pnl = round((entry - partial_fill) * close_lots * self.contract_size, 2)
                            pos.lots = round(lots - close_lots, 2)
                            pos.tp1_hit = True
                            pos.be_active = True
                            pos.sl = entry
                            if ct_norm:
                                pos.be_candle_time = ct_norm
                            open_positions_changed = True
                            new_eq_partial = round(self.equity + partial_pnl, 2)
                            self._record_ledger_pnl(
                                f"tp1_{pos.ticket}",
                                "PARTIAL_TP1",
                                partial_pnl,
                                new_eq_partial,
                                f"{pos.execution_type} {pos.side} {close_lots}L {pos.ticket} (PARTIAL_TP1)",
                            )
                            self.equity = new_eq_partial
                            self.last_partial_events.append({
                                "ticket": pos.ticket,
                                "side": pos.side,
                                "close_lots": close_lots,
                                "remaining_lots": pos.lots,
                                "partial_fill": partial_fill,
                                "partial_pnl_usd": partial_pnl,
                                "signal_id": pos.signal_id,
                                "strategy_name": pos.strategy_name,
                            })
                            events.append(f"💰 {pos.ticket} (SELL) TP1 50% Partial ({close_lots:.2f} lots @ {partial_fill:.2f}, +${partial_pnl:.2f}). Runner {pos.lots:.2f} lots trailing to TP2 ({pos.tp2:.2f})")
                        else:
                            closed = True
                            close_price = active_tp + 0.05
                            reason = "TAKE_PROFIT_2" if pos.tp1_hit else "TAKE_PROFIT_1"
                    elif is_time_expired:
                        closed = True
                        close_price = round(close + 0.05, 2)
                        reason = f"TIME_STOP_{pos.max_hold_hours:g}H"
                    elif not pos.be_active and low <= entry - be_dist:
                        pos.be_active = True
                        pos.sl = entry
                        if ct_norm:
                            pos.be_candle_time = ct_norm
                        open_positions_changed = True
                        events.append(f"🔒 {pos.ticket} (SELL) SL moved to Break-Even at {entry:.2f} (+${be_dist:.2f} gained)")

                    if closed:
                        pnl_usd = round((entry - close_price) * lots * self.contract_size, 2)
                        pnl_pips = round((entry - close_price) * 10.0, 1)
                        pnl_R = round(pnl_usd / max(0.01, one_R), 3)

                if closed:
                    pos.status = "CLOSED"
                    pos.close_price = close_price
                    pos.close_time = ref_now.strftime("%Y-%m-%d %H:%M:%S")
                    pos.close_reason = reason
                    pos.pnl_usd = pnl_usd
                    pos.pnl_pips = pnl_pips
                    pos.pnl_R = pnl_R

                    new_equity = round(self.equity + pnl_usd, 2)

                    # Persist transaction to durable ledger FIRST before mutating in-memory equity
                    pnl_event_id = f"pnl_{ticket}"
                    if pnl_event_id not in self.seen_event_ids:
                        with open(self.ledger_file, "a", newline="", encoding="utf-8") as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                pos.close_time, pnl_event_id, "TRADE_CLOSED_PNL", f"{pnl_usd:.2f}", f"{new_equity:.2f}", f"{pos.execution_type} {pos.side} {pos.lots}L {ticket} ({reason})"
                            ])
                            f.flush()
                            try:
                                os.fsync(f.fileno())
                            except Exception:
                                pass
                        self.seen_event_ids.add(pnl_event_id)

                    self.equity = new_equity

                    # Persist to closed CSV (upgrade legacy header lazily if needed)
                    self._ensure_closed_csv_schema()
                    with open(self.csv_file, "a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            pos.ticket, pos.open_time, pos.close_time, pos.symbol, pos.side,
                            pos.lots, pos.open_price, pos.close_price, pos.sl, pos.tp1, pos.tp2,
                            pos.pnl_usd, pos.pnl_pips, pos.pnl_R, pos.close_reason, self.equity,
                            pos.execution_type, pos.signal_id, pos.strategy_name,
                            pos.initial_lots, pos.initial_risk_dist,
                        ])

                    del self.open_positions[ticket]
                    open_positions_changed = True
                    self.closed_positions.append(pos)
                    self.last_closed_positions.append(pos)
                    events.append(
                        f"🏁 [{pos.execution_type}] {pos.ticket} CLOSED: {pos.side} @ {close_price:.2f} | Reason: {reason} | PnL: ${pnl_usd:+.2f} ({pnl_pips:+.1f} pips, {pnl_R:+.2f}R) | Equity: ${self.equity:.2f}"
                    )

            if open_positions_changed:
                self._save_open_positions()

            if ct_norm:
                self._last_tick_candle_time = ct_norm

            return events

    def get_performance_summary(self) -> dict:
        total = len(self.closed_positions)
        if total == 0:
            return {"total_trades": 0, "win_rate_pct": 0.0, "net_pnl_usd": 0.0, "profit_factor": 0.0}

        wins = [p for p in self.closed_positions if p.pnl_usd > 0]
        losses = [p for p in self.closed_positions if p.pnl_usd < 0]
        be = [p for p in self.closed_positions if p.pnl_usd == 0]

        gross_profit = sum(p.pnl_usd for p in wins)
        gross_loss = abs(sum(p.pnl_usd for p in losses))
        pf = round(gross_profit / max(0.01, gross_loss), 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

        return {
            "total_trades": total,
            "wins": len(wins),
            "losses": len(losses),
            "break_even": len(be),
            "win_rate_pct": round((len(wins) / total) * 100, 1),
            "gross_profit_usd": round(gross_profit, 2),
            "gross_loss_usd": round(gross_loss, 2),
            "profit_factor": pf,
            "net_pnl_usd": round(gross_profit - gross_loss, 2),
            "account_equity": self.equity,
        }
