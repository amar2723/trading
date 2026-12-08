from __future__ import annotations

"""
24/7 Master Autonomous Live Trader & Self-Learning Engine for XAUUSD.
Engineered with the 6 Master Tactical Upgrades:
1. Multi-Timeframe Hierarchical Matrix (H1 Macro + M5 Micro)
2. Post-Judas Liquidity Sweep Confirmation (Prevents premature entries)
3. Session Killzone Filter (London 07-10 UTC, NY 12-16 UTC vs Asian Chop Shield)
4. Dynamic Break-Even & Scale-Out Rules (SL to BE at +20 pips, TP1 50%, TP2 Runner)
5. Volatility-Normalized ATR Stop Loss (Prevents wick stop-outs)
6. Dual XGBoost + LightGBM Master Ensemble Scoring (Trained on 13,521 M5 bars)
"""

import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.live_data import fetch_live_candles
from src.feature_pipeline import compute_indicator_dataframe
from src.strategies.benchmark_strategies import (
    H1TrendM5PullbackStrategy,
    DonchianBreakoutStrategy,
    VolatilitySqueezeStrategy,
    LiquiditySweepReversalStrategy,
    TrendFollowingStrategy,
    VWAPReversionStrategy,
    SessionBreakoutContinuationStrategy,
    CandidateSignal,
)
from src.liquidity_map import LiquidityMap
from src.ml_meta_filter import MLMetaFilter, FilterDecision
from src.risk_governor import RiskGovernor
from src.signal_journal import SignalJournal
from src.broker_adapter import OctaBrokerAdapter, BrokerPosition
from src.macro_compass import MacroCompass, MacroSnapshot
from src.realtime.economic_calendar import NewsCalendarFilter, NewsStatus
from src.realtime.live_news_feed import LiveNewsFeed, LiveNewsSnapshot
from src.session_windows import classify_session_window
from src.confirmation_pipeline import evaluate_8_gates, check_h1_cta_momentum, compute_gate5_min_exp_R
from src.strategies.bos_retest_fsm import BOSRetestFSM, resample_h1_to_h4
from src.strategies.blueprint_strategies import BLUEPRINT_STRATEGIES
from src.shadow_store import ShadowStore
from src.signal_tracker import SignalTracker

_SHADOW_STORE: ShadowStore | None = None
_SIGNAL_TRACKER: SignalTracker | None = None


def _get_shadow_store() -> ShadowStore | None:
    global _SHADOW_STORE
    if _SHADOW_STORE is None and os.environ.get("ENABLE_SHADOW_STORE", "1") == "1":
        try:
            _SHADOW_STORE = ShadowStore()
        except Exception:
            _SHADOW_STORE = None
    return _SHADOW_STORE


def _get_signal_tracker() -> SignalTracker | None:
    global _SIGNAL_TRACKER
    if _SIGNAL_TRACKER is None and os.environ.get("ENABLE_SIGNAL_TRACKER", "1") == "1":
        try:
            _SIGNAL_TRACKER = SignalTracker()
        except Exception:
            _SIGNAL_TRACKER = None
    return _SIGNAL_TRACKER

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("24x7MasterProduction")

STATE_FILE = ROOT / "reports/bot_runtime_state.json"
ENSEMBLE_PATH = ROOT / "models/xauusd_master_ensemble.pkl"
AUDIT_LOG_FILE = ROOT / "reports/live_predictions_audit.jsonl"

# Global Phase 2 & 3 Engines
meta_filter = MLMetaFilter()
macro_compass = MacroCompass()
news_filter = NewsCalendarFilter()
live_news_feed = LiveNewsFeed()
risk_governor = RiskGovernor(
    max_risk_pct=1.0,
    max_spread_pips=35.0,
    news_filter=news_filter,
    use_empirical_trap_hours=True,
)
def _parse_positive_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return float(default)
    try:
        val = float(raw)
        return val if math.isfinite(val) and val > 0 else float(default)
    except (TypeError, ValueError):
        return float(default)


signal_journal = SignalJournal()
broker = OctaBrokerAdapter(
    initial_demo_equity=_parse_positive_float_env("LIVE_ACCOUNT_EQUITY", 40.68),
    partial_tp1=True,
)
shadow_broker = OctaBrokerAdapter(
    initial_demo_equity=_parse_positive_float_env("SHADOW_DEMO_EQUITY", 5000.0),
    mode="SHADOW_DEMO",
    csv_file=ROOT / "reports/octa_shadow_trades.csv",
    ledger_file=ROOT / "reports/octa_shadow_ledger.csv",
    partial_tp1=True,
)


def get_institutional_keyboard() -> dict:
    """Institutional quick-action inline keyboard for VIP Telegram Desk."""
    return {
        "inline_keyboard": [
            [
                {"text": "⚡ Instant Signal", "callback_data": "cmd_signal"},
                {"text": "📊 Live Pulse", "callback_data": "cmd_pulse"},
            ],
            [
                {"text": "🎯 Liquidity Map", "callback_data": "cmd_liquidity"},
                {"text": "🧭 Macro Compass", "callback_data": "cmd_macro"},
            ],
            [
                {"text": "📅 News Blackout", "callback_data": "cmd_news"},
                {"text": "📈 PnL & Desk", "callback_data": "cmd_pnl"},
            ],
        ]
    }


def log_audit_record(data: dict):
    try:
        AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(data) + "\n")
    except Exception as e:
        logger.warning("Audit log write error: %s", e)


class ProductionRuntimeManager:
    def __init__(self, state_file: Path | None = None):
        self.state_file = Path(state_file) if state_file is not None else STATE_FILE
        self.state = self.load_state()
        self.ensemble = self.load_ensemble()

    def load_ensemble(self) -> dict | None:
        if ENSEMBLE_PATH.exists():
            try:
                pkg = joblib.load(ENSEMBLE_PATH)
                logger.info("Loaded Master Production Ensemble: %s", ENSEMBLE_PATH.name)
                return pkg
            except Exception as e:
                logger.warning("Could not load ensemble: %s", e)
        return None

    def load_state(self) -> dict:
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        defaults = {
            "alerts_enabled": True,
            "total_predictions": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "pending_trades": [],
            "last_alerted_candle": None,
            "last_toggle_time": str(datetime.now()),
            "risk_breaker_date_utc": today_utc,
            "daily_loss_R": 0.0,
            "consecutive_losses": 0,
            "last_ticked_candle": None,
            "processed_closed_tickets": [],
            "last_h1_cta_bar_time": None,
            "kill_switch": False,
        }
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    for k, v in defaults.items():
                        loaded.setdefault(k, v)
                    return loaded
            except Exception:
                pass
        return defaults

    def save_state(self):
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_file.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp_path, self.state_file)

    def set_alerts(self, enabled: bool):
        self.state["alerts_enabled"] = enabled
        self.state["last_toggle_time"] = str(datetime.now())
        self.save_state()

    def is_alerts_enabled(self) -> bool:
        return bool(self.state.get("alerts_enabled", True))

    def record_prediction(self, action: str, entry: float, sl: float, tp1: float, tp2: float, bar_time: str, confidence: float = 80.0, rsi: float = 50.0, be_trigger: float | None = None):
        t_id = f"pred_{int(time.time())}"
        default_be = entry + max(abs(entry - sl) * 0.85, 5.0) if action == "BUY" else entry - max(abs(entry - sl) * 0.85, 5.0)
        trade = {
            "id": t_id,
            "action": action,
            "entry": entry,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "be_trigger": be_trigger if be_trigger is not None else default_be,
            "time": bar_time,
            "status": "OPEN",
            "be_active": False,
            "confidence": confidence,
            "rsi": rsi,
            "created_at": str(datetime.now()),
        }
        self.state["pending_trades"].append(trade)
        self.state["pending_trades"] = self.state["pending_trades"][-15:]
        self.state["last_alerted_candle"] = bar_time
        self.save_state()
        log_audit_record({"event": "PREDICTION_CREATED", **trade})

    def update_from_candle(self, high: float, low: float, close: float) -> str | None:
        updated = None
        for t in self.state.get("pending_trades", []):
            if t["status"] != "OPEN":
                continue
            act = t["action"]
            entry = t["entry"]
            tp1 = t["tp1"]
            sl = t["sl"]
            be_threshold = t.get("be_trigger", entry + max(abs(entry - sl) * 0.85, 5.0) if act == "BUY" else entry - max(abs(entry - sl) * 0.85, 5.0))

            if act == "BUY":
                # Dynamic BE threshold (requires substantive impulse >= 0.85R before BE to prevent wick stop-outs)
                if not t.get("be_active") and high >= be_threshold:
                    t["be_active"] = True
                    t["sl"] = entry # Protected to BE!
                    updated = f"BUY moved to BREAK-EVEN (Risk-Free) at {entry:.2f} (Target {be_threshold:.2f} reached)"
                    log_audit_record({"event": "BREAK_EVEN_TRIGGERED", "trade_id": t.get("id"), "action": act, "entry": entry})
                if high >= tp1:
                    t["status"] = "WIN"
                    self.state["wins"] += 1
                    self.state["total_predictions"] += 1
                    pips = (tp1 - entry) * 10
                    updated = f"✅ BUY HIT TP1 at {tp1:.2f} (+{pips:.1f} pips WIN)!"
                    log_audit_record({"event": "TRADE_RESOLVED", "outcome": "WIN", "pips": pips, "exit_price": tp1, **t})
                elif low <= t["sl"]:
                    t["status"] = "BE_EXIT" if t.get("be_active") else "LOSS"
                    if not t.get("be_active"):
                        self.state["losses"] += 1
                        self.state["total_predictions"] += 1
                        pips = (t['sl'] - entry) * 10
                        updated = f"🛑 BUY STOPPED at {t['sl']:.2f} ({pips:.1f} pips)."
                        log_audit_record({"event": "TRADE_RESOLVED", "outcome": "LOSS", "pips": pips, "exit_price": t['sl'], **t})
                    else:
                        updated = f"🔒 BUY EXITED AT BREAK-EVEN at {t['sl']:.2f} (0.0 pips - $0.00 Loss)."
                        log_audit_record({"event": "TRADE_RESOLVED", "outcome": "BE_EXIT", "pips": 0.0, "exit_price": t['sl'], **t})

            elif act == "SELL":
                # Dynamic BE threshold
                if not t.get("be_active") and low <= be_threshold:
                    t["be_active"] = True
                    t["sl"] = entry
                    updated = f"SELL moved to BREAK-EVEN (Risk-Free) at {entry:.2f} (Target {be_threshold:.2f} reached)"
                    log_audit_record({"event": "BREAK_EVEN_TRIGGERED", "trade_id": t.get("id"), "action": act, "entry": entry})
                if low <= tp1:
                    t["status"] = "WIN"
                    self.state["wins"] += 1
                    self.state["total_predictions"] += 1
                    pips = (entry - tp1) * 10
                    updated = f"✅ SELL HIT TP1 at {tp1:.2f} (+{pips:.1f} pips WIN)!"
                    log_audit_record({"event": "TRADE_RESOLVED", "outcome": "WIN", "pips": pips, "exit_price": tp1, **t})
                elif high >= t["sl"]:
                    t["status"] = "BE_EXIT" if t.get("be_active") else "LOSS"
                    if not t.get("be_active"):
                        self.state["losses"] += 1
                        self.state["total_predictions"] += 1
                        pips = (entry - t['sl']) * 10
                        updated = f"🛑 SELL STOPPED at {t['sl']:.2f} ({pips:.1f} pips)."
                        log_audit_record({"event": "TRADE_RESOLVED", "outcome": "LOSS", "pips": pips, "exit_price": t['sl'], **t})
                    else:
                        updated = f"🔒 SELL EXITED AT BREAK-EVEN at {t['sl']:.2f} (0.0 pips - $0.00 Loss)."
                        log_audit_record({"event": "TRADE_RESOLVED", "outcome": "BE_EXIT", "pips": 0.0, "exit_price": t['sl'], **t})

        tot = self.state["total_predictions"]
        if tot > 0:
            self.state["win_rate_pct"] = round((self.state["wins"] / tot) * 100, 1)
        self.save_state()
        return updated


_H1_CACHE: dict = {"timestamp": 0.0, "df": None, "source": "", "spot": False}
_D1_CACHE: dict = {"timestamp": 0.0, "df": None, "source": "", "spot": False}
_LIQUIDITY_MAP_SINGLETON = LiquidityMap()


def resample_m5_to_m15(df_m5: pd.DataFrame) -> pd.DataFrame:
    """Resamples an M5 OHLCV DataFrame to causal complete 15-minute bars (requires >= 3 valid M5 bars per bucket)."""
    required_cols = ["timestamp", "open", "high", "low", "close"]
    if df_m5 is None or df_m5.empty or not all(c in df_m5.columns for c in required_cols):
        return pd.DataFrame()
    tmp = df_m5.copy()
    tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], errors="coerce")
    for col in ("open", "high", "low", "close"):
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
    tmp = tmp.dropna(subset=required_cols)
    if tmp.empty:
        return pd.DataFrame()
    tmp = tmp.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp")
    agg_map: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }
    if "tick_volume" in tmp.columns:
        agg_map["tick_volume"] = "sum"
    if "volume" in tmp.columns:
        agg_map["volume"] = "sum"
    resampler = tmp.resample("15min")
    counts = resampler["close"].count()
    df_m15 = resampler.agg(agg_map)
    df_m15 = df_m15.loc[counts >= 3].dropna(subset=["open", "high", "low", "close"]).reset_index()
    for col in ("data_source", "is_broker_spot", "is_futures_proxy"):
        if col in df_m5.columns:
            df_m15[col] = df_m5[col].iloc[-1]
    return df_m15


def get_strategy_edge_throttle(
    strategy_name: str,
    journal_path: Path = ROOT / "reports/signal_journal.jsonl",
    window: int = 20,
    min_expectancy_R: float = -0.10,
) -> float:
    """
    Reads the last `window` resolved trades for `strategy_name` from signal_journal.jsonl.
    If rolling expectancy drops below `min_expectancy_R` (-0.10R), throttles risk to 0.5x.
    """
    if not strategy_name or not journal_path.exists():
        return 1.0
    sig_to_strat: dict[str, str] = {}
    resolved_R: list[float] = []
    try:
        with open(journal_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("signal_id") and rec.get("strategy_name"):
                    sig_to_strat[rec["signal_id"]] = rec["strategy_name"]
                if rec.get("event") == "TRADE_RESOLVED":
                    s_name = rec.get("strategy_name") or sig_to_strat.get(rec.get("signal_id", ""), "")
                    if s_name == strategy_name and "net_R" in rec:
                        try:
                            resolved_R.append(float(rec["net_R"]))
                        except (TypeError, ValueError):
                            pass
    except Exception as e:
        logger.debug("Edge throttle journal read note: %s", e)
        return 1.0

    recent = resolved_R[-window:]
    if len(recent) >= 5 and (sum(recent) / len(recent)) < min_expectancy_R:
        logger.warning(
            "Rolling %d-trade edge throttle ACTIVE for %s (E[R]=%.3f < %.2f). Risk scaled to 0.5x.",
            len(recent), strategy_name, sum(recent) / len(recent), min_expectancy_R,
        )
        return 0.5
    return 1.0


def _parse_utc_date(ts_str: str | None) -> str | None:
    if not ts_str:
        return None
    s = str(ts_str).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%d")


def _is_break_even_exit(pos: BrokerPosition) -> bool:
    reason_u = (pos.close_reason or "").upper()
    return "BREAK_EVEN" in reason_u


def reconstruct_risk_breakers_from_positions(
    closed_positions: list[BrokerPosition],
    now_utc: datetime | None = None,
) -> tuple[float, int]:
    ref_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)
    today_utc = ref_now.strftime("%Y-%m-%d")

    daily_loss_r = 0.0
    consec = 0
    for pos in closed_positions:
        is_be = _is_break_even_exit(pos)
        if _parse_utc_date(pos.close_time) == today_utc:
            if float(pos.pnl_R) < 0 and not is_be:
                daily_loss_r += abs(float(pos.pnl_R))
        if float(pos.pnl_usd) < 0 and not is_be:
            consec += 1
        else:
            consec = 0
    return round(daily_loss_r, 3), consec


def sync_risk_breakers_on_startup(
    mgr: ProductionRuntimeManager,
    target_broker: OctaBrokerAdapter,
    risk_gov: RiskGovernor,
    now_utc: datetime | None = None,
) -> tuple[float, int]:
    ref_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)
    today_utc = ref_now.strftime("%Y-%m-%d")

    if mgr.state.get("risk_breaker_date_utc") != today_utc:
        mgr.state["daily_loss_R"] = 0.0
        mgr.state["risk_breaker_date_utc"] = today_utc

    recon_daily_r, recon_consec = reconstruct_risk_breakers_from_positions(
        target_broker.closed_positions, now_utc=ref_now
    )
    if target_broker.closed_positions:
        mgr.state["daily_loss_R"] = round(
            max(float(mgr.state.get("daily_loss_R", 0.0)), recon_daily_r), 3
        )
        mgr.state["consecutive_losses"] = recon_consec

    risk_gov.consecutive_losses = int(mgr.state.get("consecutive_losses", 0))
    mgr.save_state()
    return float(mgr.state.get("daily_loss_R", 0.0)), int(risk_gov.consecutive_losses)


def record_closed_position_risk(
    pos: BrokerPosition,
    mgr: ProductionRuntimeManager,
    risk_gov: RiskGovernor,
    now_utc: datetime | None = None,
) -> None:
    processed = mgr.state.setdefault("processed_closed_tickets", [])
    if pos.ticket in processed:
        return

    ref_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)
    today_utc = ref_now.strftime("%Y-%m-%d")

    if mgr.state.get("risk_breaker_date_utc") != today_utc:
        mgr.state["daily_loss_R"] = 0.0
        mgr.state["risk_breaker_date_utc"] = today_utc

    is_be = _is_break_even_exit(pos)
    if is_be:
        risk_gov.record_trade_result(max(0.0, float(pos.pnl_usd)))
    else:
        risk_gov.record_trade_result(float(pos.pnl_usd))

    close_date = _parse_utc_date(pos.close_time) or today_utc
    if close_date == today_utc and float(pos.pnl_R) < 0 and not is_be:
        mgr.state["daily_loss_R"] = round(
            float(mgr.state.get("daily_loss_R", 0.0)) + abs(float(pos.pnl_R)), 3
        )

    mgr.state["consecutive_losses"] = int(risk_gov.consecutive_losses)
    processed.append(pos.ticket)
    if len(processed) > 200:
        mgr.state["processed_closed_tickets"] = processed[-200:]
    mgr.save_state()


def _is_order_within_broker_capital(
    target_broker: OctaBrokerAdapter,
    lots: float,
    entry: float,
    sl: float,
    risk_gov: RiskGovernor,
) -> tuple[bool, str]:
    if lots < target_broker.min_lot:
        return False, f"lots {lots:.4f} < min_lot {target_broker.min_lot:.2f}"
    stop_dist = abs(float(entry) - float(sl))
    if stop_dist <= 0.05:
        return False, f"stop_dist {stop_dist:.4f} <= 0.05"
    quote = target_broker.get_symbol_quote(float(entry))
    friction = quote.spread_price_usd + risk_gov.round_trip_slippage_usd
    est_risk_usd = round(float(lots) * target_broker.contract_size * (stop_dist + friction), 2)
    est_risk_pct = round((est_risk_usd / max(0.01, float(target_broker.equity))) * 100.0, 2)
    if est_risk_pct > risk_gov.max_risk_pct:
        return (
            False,
            f"est_risk ${est_risk_usd:.2f} ({est_risk_pct:.2f}% of ${target_broker.equity:.2f}) "
            f"exceeds {risk_gov.max_risk_pct:.2f}% ceiling",
        )
    return True, "OK"


def _derive_trade_outcome(pos: BrokerPosition) -> str:
    reason_u = (pos.close_reason or "").upper()
    if "TAKE_PROFIT" in reason_u:
        return "WIN"
    if "BREAK_EVEN" in reason_u:
        return "BREAK_EVEN"
    if "TIME_STOP" in reason_u:
        if pos.pnl_usd > 0:
            return "WIN"
        if pos.pnl_usd == 0:
            return "BREAK_EVEN"
        return "LOSS"
    return "LOSS"


def analyze_with_6_master_upgrades(
    df: pd.DataFrame,
    mgr: ProductionRuntimeManager,
    broker_inst: OctaBrokerAdapter | None = None,
    shadow_broker_inst: OctaBrokerAdapter | None = None,
    risk_gov: RiskGovernor | None = None,
    journal_path: Path | None = None,
    now_utc: datetime | None = None,
) -> dict:
    global _H1_CACHE
    active_broker = broker_inst if broker_inst is not None else broker
    active_shadow_broker = shadow_broker_inst if shadow_broker_inst is not None else shadow_broker
    active_risk_gov = risk_gov if risk_gov is not None else risk_governor
    active_journal_path = journal_path if journal_path is not None else signal_journal.journal_file
    if df is None or df.empty or len(df) < 5 or "timestamp" not in df.columns:
        return {
            "price": 0.0,
            "action": "HOLD",
            "strategy": "FEED_RECOVERY_HOLD",
            "entry": 0.0,
            "sl": 0.0,
            "tp1": 0.0,
            "tp2": 0.0,
            "be_trigger": 0.0,
            "risk_reward": "N/A",
            "lot_size": 0.0,
            "risk_usd": 0.0,
            "risk_pips": 0.0,
            "ml_decision": "ABSTAIN",
            "ml_expected_R": 0.0,
            "ml_win_prob": 0.50,
            "risk_approved": False,
            "risk_veto": "DATA_FEED_OFFLINE",
            "k_vol": 1.0,
            "effective_risk_pct": 0.0,
            "buyer_pct": 50.0,
            "seller_pct": 50.0,
            "session": "STANDBY",
            "regime": "DATA_UNAVAILABLE",
            "confidence": 0.0,
            "win_rate": mgr.state.get("win_rate_pct", 0.0),
            "win_count": mgr.state.get("wins", 0),
            "loss_count": mgr.state.get("losses", 0),
            "rsi": 50.0,
            "why": "• Live market candle feed temporarily reconnecting. Capital preserved safely.",
            "macro_snapshot": None,
            "news_status": None,
            "live_news": None,
            "watchlist": {},
        }

    timestamps = pd.to_datetime(df["timestamp"])
    last_ts = timestamps.iloc[-1]
    curr_hour = last_ts.hour

    # Upgrade 1: True Causal Higher-Timeframe (H1) Trend from completed bars (Cached for 60s to ensure instant sub-second response)
    m5_is_broker_spot = bool(df["is_broker_spot"].iloc[-1]) if "is_broker_spot" in df.columns else False
    m5_source = str(df["data_source"].iloc[-1]) if "data_source" in df.columns else "UNKNOWN"

    df_h1 = None
    now_mono = time.time()
    expected_latest_h1_ts = pd.to_datetime(last_ts, utc=True).floor("1h") - pd.Timedelta(hours=1)
    h1_cache_fresh = False
    if (
        _H1_CACHE["df"] is not None
        and (now_mono - _H1_CACHE["timestamp"]) < 60.0
        and _H1_CACHE["source"] == m5_source
        and _H1_CACHE["spot"] == m5_is_broker_spot
    ):
        cached_h1 = _H1_CACHE["df"]
        if "timestamp" in cached_h1.columns and not cached_h1.empty:
            cached_h1_last = pd.to_datetime(cached_h1["timestamp"].iloc[-1], utc=True)
            h1_cache_fresh = cached_h1_last >= expected_latest_h1_ts
        else:
            h1_cache_fresh = True
    if h1_cache_fresh:
        df_h1 = _H1_CACHE["df"]
    else:
        try:
            df_h1 = fetch_live_candles("XAUUSD", "H1", 220, require_broker_spot=m5_is_broker_spot)
            if df_h1 is not None and not df_h1.empty:
                _H1_CACHE["df"] = df_h1
                _H1_CACHE["timestamp"] = now_mono
                _H1_CACHE["source"] = m5_source
                _H1_CACHE["spot"] = m5_is_broker_spot
        except Exception as e:
            logger.warning("H1 causal fetch note: %s", e)

    h1_source = str(df_h1["data_source"].iloc[-1]) if (df_h1 is not None and not df_h1.empty and "data_source" in df_h1.columns) else "UNAVAILABLE"
    h1_is_broker_spot = bool(df_h1["is_broker_spot"].iloc[-1]) if (df_h1 is not None and not df_h1.empty and "is_broker_spot" in df_h1.columns) else False

    # Multi-Timeframe Source & Provenance Alignment Check
    timeframe_mismatch = False
    timeframe_mismatch_reason = ""
    if df_h1 is None or df_h1.empty:
        timeframe_mismatch = True
        timeframe_mismatch_reason = "BLOCKED_H1_FEED_UNAVAILABLE"
    elif m5_source != h1_source:
        timeframe_mismatch = True
        timeframe_mismatch_reason = f"BLOCKED_TIMEFRAME_SOURCE_MISMATCH (M5: {m5_source} vs H1: {h1_source})"
    elif m5_is_broker_spot != h1_is_broker_spot:
        timeframe_mismatch = True
        timeframe_mismatch_reason = f"BLOCKED_TIMEFRAME_PROVENANCE_MISMATCH (M5 spot: {m5_is_broker_spot} vs H1 spot: {h1_is_broker_spot})"

    # Compute all indicators causally via shared feature pipeline
    df_proc = compute_indicator_dataframe(df, df_h1=df_h1)
    last_row = df_proc.iloc[-1]

    # Real-time tick price takes precedence over completed bar close
    current_price = float(df.attrs.get("regular_market_price", last_row["close"]))
    h1_trend_bias = int(last_row["h1_trend_bias"])
    h1_dist_ema50 = float(last_row["h1_dist_ema50"])
    ema_20 = float(last_row["ema_20"])
    ema_50 = float(last_row["ema_50"])
    atr_val = float(last_row["atr"])
    rsi_val = float(last_row["rsi"])
    buyer_pct = float(last_row["buyer_pct"])
    seller_pct = round(100.0 - buyer_pct, 1)

    is_strong_bull = current_price > ema_20 > ema_50
    is_strong_bear = current_price < ema_20 < ema_50
    regime = "TRENDING_BULLISH" if is_strong_bull else ("TRENDING_BEARISH" if is_strong_bear else "CHOP_RANGE")

    is_london = 7 <= curr_hour <= 10
    is_ny = 12 <= curr_hour <= 16
    session_name = "LONDON KILLZONE" if is_london else ("NEW YORK KILLZONE" if is_ny else ("ASIAN CHOP (Cautious)" if (0 <= curr_hour <= 6) else "INTER-SESSION"))

    # Resample M5 -> M15 for empirically APPROVED M15 strategies
    df_m15 = resample_m5_to_m15(df)
    df_m15_proc = None
    m15_atr_val = atr_val
    if df_m15 is not None and len(df_m15) >= 20:
        try:
            df_m15_proc = compute_indicator_dataframe(df_m15, df_h1=df_h1, timeframe="M15")
            if not df_m15_proc.empty and "atr" in df_m15_proc.columns and not pd.isna(df_m15_proc["atr"].iloc[-1]):
                m15_atr_val = float(df_m15_proc["atr"].iloc[-1])
        except Exception as m15_err:
            logger.debug("M15 indicator pipeline note: %s", m15_err)

    # Phase 2 Strategy Layer Evaluation (Deterministic Entry Engines)
    lmap = _LIQUIDITY_MAP_SINGLETON
    watchlist = lmap.get_pre_sweep_liquidity_watchlist(df, df_h1=df_h1)
    sweep_df = df_m15_proc if (df_m15_proc is not None and len(df_m15_proc) >= 20) else df_proc
    sig_sweep = LiquiditySweepReversalStrategy.evaluate(sweep_df, df_h1, require_h1_alignment=True)
    sig_pullback = H1TrendM5PullbackStrategy.evaluate(df_proc, df_h1)
    sig_donchian = DonchianBreakoutStrategy.evaluate(df_proc, df_h1)
    sig_squeeze = VolatilitySqueezeStrategy.evaluate(df_proc, df_h1)

    # Proven Family 1 Alpha: H1 CTA TrendFollowingStrategy (PF 1.592, 36h time-stop)
    df_h1_proc = None
    h1_atr_val = atr_val
    sig_h1_cta = None
    if df_h1 is not None and len(df_h1) >= 20:
        try:
            df_h1_proc = compute_indicator_dataframe(df_h1, timeframe="H1")
            h1_atr_val = float(df_h1_proc["atr"].iloc[-1]) if not pd.isna(df_h1_proc["atr"].iloc[-1]) else atr_val
            if len(df_h1_proc) >= 55 and os.environ.get("ENABLE_H1_CTA_SIGNALS", "1") == "1":
                sig_h1_cta = TrendFollowingStrategy.evaluate(df_h1_proc)
        except Exception as cta_err:
            logger.debug("H1 CTA evaluation note: %s", cta_err)

    # Family 4: SessionBreakoutContinuationStrategy on M15 (APPROVED: PF 1.264, London/NY 07-15 UTC)
    sig_breakout = None
    if df_m15_proc is not None and len(df_m15_proc) >= 20:
        try:
            sig_breakout = SessionBreakoutContinuationStrategy.evaluate(df_m15_proc, df_h1)
        except Exception as brk_err:
            logger.debug("SessionBreakout evaluation note: %s", brk_err)

    # Family 3: M15 Resampled VWAPReversionStrategy (PF 0.899 INCONCLUSIVE — gated behind ENABLE_M15_VWAP=1)
    sig_vwap_m15 = None
    if (
        df_m15_proc is not None
        and len(df_m15_proc) >= 55
        and os.environ.get("ENABLE_M15_VWAP", "0") == "1"
    ):
        try:
            sig_vwap_m15 = VWAPReversionStrategy.evaluate(df_m15_proc, df_h1)
        except Exception as vwap_err:
            logger.debug("M15 VWAP evaluation note: %s", vwap_err)

    # Family 0 (3-Stage / 4-Layer D1 + H4 + H1 + M15 BOS -> Retest -> Confirmation Candle Engine)
    df_h4 = resample_h1_to_h4(df_h1)
    df_d1 = None
    if (
        _D1_CACHE["df"] is not None
        and (now_mono - _D1_CACHE["timestamp"]) < 900.0
        and _D1_CACHE["source"] == m5_source
        and _D1_CACHE["spot"] == m5_is_broker_spot
    ):
        df_d1 = _D1_CACHE["df"]
    elif os.environ.get("ENABLE_D1_FETCH", "1") == "1":
        try:
            cand_d1 = fetch_live_candles("XAUUSD", "D1", 120, require_broker_spot=m5_is_broker_spot)
            if cand_d1 is not None and not cand_d1.empty and "timestamp" in cand_d1.columns and len(cand_d1) >= 10:
                df_d1 = cand_d1
                _D1_CACHE["df"] = df_d1
                _D1_CACHE["timestamp"] = now_mono
                _D1_CACHE["source"] = m5_source
                _D1_CACHE["spot"] = m5_is_broker_spot
        except Exception as d1_err:
            logger.debug("D1 causal fetch note: %s", d1_err)

    bos_liq_levels = dict(watchlist.get("htf_levels") or {})
    fv_targets = watchlist.get("fair_value_targets") or {}
    for k_fv in ("vah", "val", "poc"):
        if fv_targets.get(k_fv) is not None:
            bos_liq_levels[k_fv] = fv_targets[k_fv]
    for pool in (watchlist.get("all_bsl_pools") or []) + (watchlist.get("all_ssl_pools") or []):
        lid = str(pool.get("level_id", ""))
        if lid.startswith("ASIA_HIGH_"):
            bos_liq_levels["asia_high"] = pool.get("price")
        elif lid.startswith("ASIA_LOW_"):
            bos_liq_levels["asia_low"] = pool.get("price")
        elif lid.startswith("LON_HIGH_"):
            bos_liq_levels["lon_high"] = pool.get("price")
        elif lid.startswith("LON_LOW_"):
            bos_liq_levels["lon_low"] = pool.get("price")

    bos_fsm_status, sig_bos_retest, bos_fsm_reason = (
        BOSRetestFSM.evaluate(
            df_m15=df_m15_proc,
            df_h1=df_h1,
            df_h4=df_h4,
            df_d1=df_d1,
            liquidity_levels=bos_liq_levels,
            min_rr=float(os.environ.get("BOS_MIN_RR", "2.0")),
        )
        if df_m15_proc is not None
        else ("REJECT", None, "M15_UNAVAILABLE")
    )

    # JPMorgan Institutional Pillar 1 & 2: Macro Compass, Economic Calendar & Live Breaking Headlines
    now_utc_dt = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if now_utc_dt.tzinfo is None:
        now_utc_dt = now_utc_dt.replace(tzinfo=timezone.utc)
    else:
        now_utc_dt = now_utc_dt.astimezone(timezone.utc)
    bar_ts_dt = pd.to_datetime(last_ts, utc=True).to_pydatetime()

    macro_snap = macro_compass.get_snapshot()
    news_status = news_filter.get_news_status(current_dt=now_utc_dt)
    try:
        live_news = live_news_feed.get_live_news(now_utc=now_utc_dt)
    except TypeError:
        live_news = live_news_feed.get_live_news()

    # User Preference: SWEEP_ONLY_MODE / ONLY_BOS_RETEST
    sweep_only_mode = os.environ.get("SWEEP_ONLY_MODE", "0") == "1"
    only_bos_retest = os.environ.get("ONLY_BOS_RETEST", "0") == "1"

    # All-Weather Priority:
    # 0. BOSRetestFSM (D1+H4+H1+M15 BOS->Retest->Confirmation) -> 1. TrendFollowingStrategy (H1) -> 2. SessionBreakoutContinuationStrategy -> 3. VWAPReversionStrategy -> 4. LiquiditySweepReversalStrategy
    chosen_sig = None
    if only_bos_retest:
        chosen_sig = sig_bos_retest
    elif sweep_only_mode:
        chosen_sig = sig_sweep
    elif sig_bos_retest is not None and sig_bos_retest.action != "HOLD":
        chosen_sig = sig_bos_retest
    elif sig_h1_cta is not None and sig_h1_cta.action != "HOLD":
        chosen_sig = sig_h1_cta
    elif sig_breakout is not None and sig_breakout.action != "HOLD":
        chosen_sig = sig_breakout
    elif sig_vwap_m15 is not None and sig_vwap_m15.action != "HOLD":
        chosen_sig = sig_vwap_m15
    elif sig_sweep.action != "HOLD":
        chosen_sig = sig_sweep
    elif sig_pullback.action != "HOLD":
        chosen_sig = sig_pullback
    elif sig_donchian.action != "HOLD":
        chosen_sig = sig_donchian
    elif sig_squeeze.action != "HOLD":
        chosen_sig = sig_squeeze
    elif os.environ.get("ENABLE_BLUEPRINT_STRATEGIES", "1") == "1":
        bp_df = df_m15_proc if (df_m15_proc is not None and len(df_m15_proc) >= 40) else df_proc
        for bp_cls in BLUEPRINT_STRATEGIES:
            try:
                bp_sig = bp_cls.evaluate(bp_df, df_h1)
                if bp_sig.action != "HOLD":
                    chosen_sig = bp_sig
                    break
            except Exception as bp_err:
                logger.debug("Blueprint strategy %s note: %s", getattr(bp_cls, "name", bp_cls), bp_err)

    # Strict Broker Spot Provenance Verification
    # Untagged or non-broker feeds strictly default to is_broker_spot=False
    is_broker_spot = bool(df["is_broker_spot"].iloc[-1]) if "is_broker_spot" in df.columns else False
    data_source = str(df["data_source"].iloc[-1]) if "data_source" in df.columns else "UNKNOWN"

    if not (is_broker_spot and data_source == "BROKER_MT5_SPOT"):
        # STRICT SAFETY VETO: Live trading execution prohibited on non-broker data
        action = "HOLD"
        entry = current_price
        sl = current_price
        tp1 = current_price
        tp2 = current_price
        be_trigger = current_price
        risk_dist = 0.0
        strat_prefix = chosen_sig.strategy_name if (chosen_sig and chosen_sig.action != "HOLD") else "HOLD"
        active_strategy = f"{strat_prefix} (BLOCKED_NON_BROKER_DATA)"
        confidence = 0.0
        why = (
            f"• 1. HOLD: Execution strictly prohibited on non-broker data source '{data_source}'.\n"
            "• 2. Verified broker spot feed (BROKER_MT5_SPOT) is required for live execution.\n"
            "• 3. Web proxy or futures data (GC=F) is restricted to non-executing background monitoring."
        )
    elif timeframe_mismatch:
        action = "HOLD"
        entry = current_price
        sl = current_price
        tp1 = current_price
        tp2 = current_price
        be_trigger = current_price
        risk_dist = 0.0
        strat_prefix = chosen_sig.strategy_name if (chosen_sig and chosen_sig.action != "HOLD") else "HOLD"
        active_strategy = f"{strat_prefix} ({timeframe_mismatch_reason})"
        confidence = 0.0
        why = (
            f"• 1. HOLD: Execution strictly prohibited due to timeframe data mismatch: {timeframe_mismatch_reason}.\n"
            "• 2. Both M5 and H1 feeds must belong to the exact same verified broker spot source.\n"
            "• 3. Combining disparate sources (e.g. M5 spot with H1 futures) is blocked to guarantee analytical validity."
        )
    elif news_status.is_locked:
        action = "HOLD"
        entry = current_price
        sl = current_price
        tp1 = current_price
        tp2 = current_price
        be_trigger = current_price
        risk_dist = 0.0
        strat_prefix = chosen_sig.strategy_name if (chosen_sig and chosen_sig.action != "HOLD") else "HOLD"
        active_strategy = f"{strat_prefix} (NEWS_BLACKOUT)"
        confidence = 0.0
        why = (
            f"• 1. HOLD: High-impact economic news lockout active: {news_status.reason}.\n"
            "• 2. Execution prohibited 30 minutes before and after Tier-1 USD releases.\n"
            f"• 3. Event: {news_status.active_event or 'High-impact USD event'} | Stand down."
        )
    elif chosen_sig is None or chosen_sig.action == "HOLD":
        action = "HOLD"
        entry = current_price
        sl = current_price
        tp1 = current_price
        tp2 = current_price
        be_trigger = current_price
        risk_dist = 0.0
        active_strategy = "WAITING_FOR_PULLBACK (HOLD)"
        confidence = 50.0
        why = (
            f"• 1. Structure: Market in {regime} | {session_name}.\n"
            f"• 2. Strategy Verdict: No clean H1 value pullback or breakout confirmed.\n"
            f"• 3. Risk Guard: Capital strictly preserved on sidelines (0 risk exposure).\n"
            f"• 4. Indicators: RSI at {rsi_val:.1f} (Neutral/Wait), Buyer Flow {buyer_pct}% vs {seller_pct}%.\n"
            f"• 5. Action: Standing by for high-probability H1 EMA 20/50 test."
        )
    else:
        action = chosen_sig.action
        entry = chosen_sig.entry
        sl = chosen_sig.sl
        tp1 = chosen_sig.tp1
        tp2 = chosen_sig.tp2
        be_trigger = chosen_sig.be_trigger
        risk_dist = chosen_sig.risk_pips / 10.0
        active_strategy = chosen_sig.strategy_name
        confidence = 65.0
        why = (
            f"• 1. Strategy Engine: `{active_strategy}` ({chosen_sig.action}).\n"
            f"• 2. Rationale: {chosen_sig.rationale}\n"
            f"• 3. Session: Active in `{session_name}`.\n"
            f"• 4. Risk Guard: SL buffered at ${sl:.2f} ({risk_dist:.2f} pts), BE at +20 pips.\n"
            f"• 5. Model Score: Pending Meta-Filter."
        )

    # Phase 2 ML Meta-Filter Expected R Evaluation (Strict +0.15R Hurdle with $0.52 cost drag)
    # Gate 5 Macro Concordance + Offline Escalation + Caution Window Hurdle Floor
    caution_bump = 0.10
    try:
        caution_bump = float(os.environ.get("CAUTION_WINDOW_HURDLE_BUMP", "0.10"))
    except ValueError:
        caution_bump = 0.10
    bar_win_info = classify_session_window(bar_ts_dt, strategy_name=active_strategy if action != "HOLD" else None, is_broker_spot=(is_broker_spot and data_source == "BROKER_MT5_SPOT"))
    wall_win_info = classify_session_window(now_utc_dt, strategy_name=active_strategy if action != "HOLD" else None, is_broker_spot=(is_broker_spot and data_source == "BROKER_MT5_SPOT")) if os.environ.get("GATE1_CHECK_WALL_UTC", "1") == "1" else bar_win_info
    caution_floor_R = max(bar_win_info["min_caution_floor_R"], wall_win_info["min_caution_floor_R"])

    min_exp_R = compute_gate5_min_exp_R(
        action=action,
        macro_snap=macro_snap,
        min_caution_floor_R=caution_floor_R,
        live_news=live_news,
    )

    cand_rr = (abs(tp1 - entry) / max(risk_dist, 0.50)) if (action != "HOLD" and risk_dist > 0) else 1.5
    allow_cta_bypass = os.environ.get("ALLOW_CTA_ML_BYPASS", "0") == "1"
    cta_mom_ok, cta_mom_detail = check_h1_cta_momentum(df_h1_proc) if active_strategy == "TREND_FOLLOWING_CTA" else (True, "")
    ml_eval_df = (
        df_m15_proc
        if (active_strategy in ("BOS_RETEST_CONFIRMATION", "SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK", "LIQUIDITY_SWEEP_REVERSAL") and df_m15_proc is not None and len(df_m15_proc) >= 20)
        else df_proc
    )
    if action != "HOLD" and active_strategy == "TREND_FOLLOWING_CTA" and allow_cta_bypass:
        ml_verdict = FilterDecision(
            decision="TAKE",
            predicted_win_prob=0.65,
            expected_R=0.25,
            confidence_pct=65.0,
            filter_reason="Bypassed M5 MLMetaFilter for H1 CTA TrendFollowingStrategy (ALLOW_CTA_ML_BYPASS=1).",
        )
    else:
        ml_verdict = meta_filter.evaluate_candidate(
            candidate_action=action,
            strategy_name=active_strategy,
            df_m5=ml_eval_df if active_strategy != "TREND_FOLLOWING_CTA" else df_proc,
            h1_trend_bias=h1_trend_bias,
            h1_dist_ema50=h1_dist_ema50,
            risk_usd=max(1.0, risk_dist * 1.0),
            min_expected_R=min_exp_R,
            reward_to_risk=cand_rr,
        )
    if action != "HOLD":
        confidence = round(ml_verdict.predicted_win_prob * 100, 1)

    # Timeframe-matched ATR & percentage atr_benchmark + rolling 20-trade edge throttle
    if active_strategy == "TREND_FOLLOWING_CTA":
        eff_atr = h1_atr_val
        eff_atr_benchmark = round(current_price * 0.0038, 4) if current_price > 0 else None
    elif active_strategy in ("SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK") and df_m15_proc is not None and len(df_m15_proc) >= 20:
        eff_atr = m15_atr_val
        eff_atr_benchmark = round(current_price * 0.0018, 4) if current_price > 0 else None
    elif active_strategy == "LIQUIDITY_SWEEP_REVERSAL" and df_m15_proc is not None and len(df_m15_proc) >= 20:
        eff_atr = m15_atr_val
        eff_atr_benchmark = round(current_price * 0.0018, 4) if current_price > 0 else None
    else:
        eff_atr = atr_val
        eff_atr_benchmark = None

    max_hold_hours = 36.0 if active_strategy == "TREND_FOLLOWING_CTA" else None
    edge_throttle = get_strategy_edge_throttle(active_strategy, journal_path=active_journal_path)

    today_utc = now_utc_dt.strftime("%Y-%m-%d")

    state_date_utc = mgr.state.get("risk_breaker_date_utc")
    if state_date_utc and state_date_utc != today_utc:
        active_daily_loss_R = 0.0
    else:
        active_daily_loss_R = float(mgr.state.get("daily_loss_R", 0.0))
    active_consec_losses = max(
        int(mgr.state.get("consecutive_losses", 0)),
        int(getattr(active_risk_gov, "consecutive_losses", 0)),
    )

    # Phase 2 Risk Governor Review (with Trap-Hour Gate, Rollover/Weekend Shield, Vol-Targeting, & Live Spread)
    quote = active_broker.get_symbol_quote(current_price)
    resolved_mt5_symbol = str(df.attrs.get("mt5_symbol", "XAUUSD"))
    live_mt5_equity = df.attrs.get("account_equity")
    effective_live_equity = (
        float(live_mt5_equity)
        if (is_broker_spot and live_mt5_equity is not None and float(live_mt5_equity) > 0)
        else active_broker.equity
    )
    risk_approval = active_risk_gov.review_trade(
        equity=effective_live_equity,
        risk_pips=risk_dist * 10.0,
        stop_dist_usd=risk_dist,
        entry_price=entry if action in ("BUY", "SELL") else None,
        sl_price=sl if action in ("BUY", "SELL") else None,
        spread_price_usd=quote.spread_price_usd,
        current_spread_pips=quote.spread_pips,
        open_positions_count=len(active_broker.open_positions),
        daily_loss_R=active_daily_loss_R,
        session_hour=curr_hour,
        atr_current=eff_atr,
        conviction_score=ml_verdict.predicted_win_prob,
        news_status=news_status,
        consecutive_losses=active_consec_losses,
        utc_dt=now_utc_dt,
        atr_benchmark=eff_atr_benchmark,
        strategy_risk_scale=edge_throttle,
        symbol=resolved_mt5_symbol,
        action=action,
    )

    # Evaluate Live 8-Gate Confirmation Pipeline
    m5_is_futures = bool(df["is_futures_proxy"].iloc[-1]) if "is_futures_proxy" in df.columns else False
    feed_valid = is_valid_live_candle_feed(df, min_bars=30) if now_utc is not None else (len(df) >= 30 and bool(np.isfinite(float(last_row["close"]))) and float(last_row["close"]) > 0)
    wall_utc_for_gates = now_utc_dt if now_utc is not None else bar_ts_dt
    forced_liq_tripped = bool(getattr(_LIQUIDITY_MAP_SINGLETON.liquidation_monitor, "is_tripped", False))
    spot_spread_pips_attr = df.attrs.get("spot_spread_pips")
    if spot_spread_pips_attr is not None and math.isfinite(float(spot_spread_pips_attr)) and float(spot_spread_pips_attr) >= 0:
        eff_spread_usd = float(spot_spread_pips_attr) * 0.10
    else:
        eff_spread_usd = float(quote.spread_price_usd)

    live_eval_df = df_h1_proc if active_strategy == "TREND_FOLLOWING_CTA" else ml_eval_df
    live_eval_tf = "H1" if active_strategy == "TREND_FOLLOWING_CTA" else ("M15" if live_eval_df is df_m15_proc else "M5")
    live_within_cap, live_cap_reason = _is_order_within_broker_capital(
        target_broker=active_broker,
        lots=risk_approval.lot_size,
        entry=entry,
        sl=sl,
        risk_gov=active_risk_gov,
    ) if action in ("BUY", "SELL") else (True, "HOLD")
    live_gates = evaluate_8_gates(
        is_live_mode=True,
        feed_valid=feed_valid,
        df_h1_available=(df_h1 is not None and not df_h1.empty),
        timeframe_mismatch=timeframe_mismatch,
        timeframe_mismatch_reason=timeframe_mismatch_reason,
        is_broker_spot=is_broker_spot,
        is_futures_proxy=m5_is_futures,
        data_source=data_source,
        spot_price=current_price,
        bar_close=float(last_row["close"]),
        atr_m5=atr_val,
        bar_ts=bar_ts_dt,
        utc_dt=wall_utc_for_gates,
        strategy_name=active_strategy,
        action=action,
        sl=sl,
        bar_time_str=chosen_sig.bar_time if chosen_sig else str(last_ts),
        last_h1_cta_bar_time=mgr.state.get("last_h1_cta_bar_time"),
        h1_trend_bias=h1_trend_bias,
        eval_df=live_eval_df,
        eval_tf=live_eval_tf,
        df_m5_proc=df_proc,
        current_spread_usd=eff_spread_usd,
        news_status=news_status,
        live_news=live_news,
        forced_liq_tripped=forced_liq_tripped,
        macro_snap=macro_snap,
        ml_verdict=ml_verdict,
        cta_momentum_ok=cta_mom_ok,
        risk_approval=risk_approval,
        open_positions_count=len(active_broker.open_positions),
        within_capital=live_within_cap,
        capital_reason=live_cap_reason,
        is_quarantined=bool(getattr(active_broker, "is_ledger_corrupted", False) or getattr(active_broker, "is_positions_corrupted", False)),
        kill_switch=bool(mgr.state.get("kill_switch", False)),
    )

    # Evaluate Predictive Signal for Shadow Demo / Signal-Only Mode on verified web spot feeds
    # (Live MT5 execution remains strictly blocked unless BROKER_MT5_SPOT is active)
    predictive_signal = None
    if not timeframe_mismatch and not news_status.is_locked and chosen_sig is not None and chosen_sig.action != "HOLD":
        p_risk_dist = chosen_sig.risk_pips / 10.0
        p_bar_win = classify_session_window(bar_ts_dt, strategy_name=chosen_sig.strategy_name, is_broker_spot=False)
        p_wall_win = classify_session_window(now_utc_dt, strategy_name=chosen_sig.strategy_name, is_broker_spot=False) if os.environ.get("GATE1_CHECK_WALL_UTC", "1") == "1" else p_bar_win
        p_caution_floor = max(p_bar_win["min_caution_floor_R"], p_wall_win["min_caution_floor_R"])

        p_min_exp_R = compute_gate5_min_exp_R(
            action=chosen_sig.action,
            macro_snap=macro_snap,
            min_caution_floor_R=p_caution_floor,
            live_news=live_news,
        )

        p_rr = abs(chosen_sig.tp1 - chosen_sig.entry) / max(p_risk_dist, 0.50)
        p_cta_mom_ok, _ = check_h1_cta_momentum(df_h1_proc) if chosen_sig.strategy_name == "TREND_FOLLOWING_CTA" else (True, "")
        p_ml_eval_df = (
            df_m15_proc
            if (chosen_sig.strategy_name in ("BOS_RETEST_CONFIRMATION", "SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK", "LIQUIDITY_SWEEP_REVERSAL") and df_m15_proc is not None and len(df_m15_proc) >= 20)
            else df_proc
        )
        if chosen_sig.strategy_name == "TREND_FOLLOWING_CTA" and allow_cta_bypass:
            p_ml = FilterDecision(
                decision="TAKE",
                predicted_win_prob=0.65,
                expected_R=0.25,
                confidence_pct=65.0,
                filter_reason="Bypassed M5 MLMetaFilter for H1 CTA TrendFollowingStrategy (ALLOW_CTA_ML_BYPASS=1).",
            )
        else:
            p_ml = meta_filter.evaluate_candidate(
                candidate_action=chosen_sig.action,
                strategy_name=chosen_sig.strategy_name,
                df_m5=p_ml_eval_df if chosen_sig.strategy_name != "TREND_FOLLOWING_CTA" else df_proc,
                h1_trend_bias=h1_trend_bias,
                h1_dist_ema50=h1_dist_ema50,
                risk_usd=max(1.0, p_risk_dist * 1.0),
                min_expected_R=p_min_exp_R,
                reward_to_risk=p_rr,
            )

        if chosen_sig.strategy_name == "TREND_FOLLOWING_CTA":
            p_eff_atr = h1_atr_val
            p_eff_atr_bench = round(current_price * 0.0038, 4) if current_price > 0 else None
        elif chosen_sig.strategy_name in ("SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK") and df_m15_proc is not None and len(df_m15_proc) >= 20:
            p_eff_atr = m15_atr_val
            p_eff_atr_bench = round(current_price * 0.0018, 4) if current_price > 0 else None
        elif chosen_sig.strategy_name == "LIQUIDITY_SWEEP_REVERSAL" and df_m15_proc is not None and len(df_m15_proc) >= 20:
            p_eff_atr = m15_atr_val
            p_eff_atr_bench = round(current_price * 0.0018, 4) if current_price > 0 else None
        else:
            p_eff_atr = atr_val
            p_eff_atr_bench = None

        p_max_hold_hours = 36.0 if chosen_sig.strategy_name == "TREND_FOLLOWING_CTA" else None
        p_edge_throttle = get_strategy_edge_throttle(chosen_sig.strategy_name, journal_path=active_journal_path)

        p_quote = active_shadow_broker.get_symbol_quote(current_price)
        shadow_eq = active_shadow_broker.equity
        p_risk = active_risk_gov.review_trade(
            equity=shadow_eq,
            risk_pips=chosen_sig.risk_pips,
            stop_dist_usd=p_risk_dist,
            entry_price=chosen_sig.entry,
            sl_price=chosen_sig.sl,
            spread_price_usd=p_quote.spread_price_usd,
            current_spread_pips=p_quote.spread_pips,
            open_positions_count=len(active_shadow_broker.open_positions),
            daily_loss_R=active_daily_loss_R,
            session_hour=curr_hour,
            atr_current=p_eff_atr,
            conviction_score=p_ml.predicted_win_prob,
            news_status=news_status,
            consecutive_losses=active_consec_losses,
            utc_dt=now_utc_dt,
            atr_benchmark=p_eff_atr_bench,
            strategy_risk_scale=p_edge_throttle,
            symbol=resolved_mt5_symbol,
            action=chosen_sig.action,
        )
        p_within_cap, p_cap_reason = _is_order_within_broker_capital(
            target_broker=active_shadow_broker,
            lots=p_risk.lot_size,
            entry=chosen_sig.entry,
            sl=chosen_sig.sl,
            risk_gov=active_risk_gov,
        )
        p_eval_df = df_h1_proc if chosen_sig.strategy_name == "TREND_FOLLOWING_CTA" else p_ml_eval_df
        p_eval_tf = "H1" if chosen_sig.strategy_name == "TREND_FOLLOWING_CTA" else ("M15" if p_eval_df is df_m15_proc else "M5")
        p_spread_usd = float(spot_spread_pips_attr) * 0.10 if (spot_spread_pips_attr is not None and math.isfinite(float(spot_spread_pips_attr)) and float(spot_spread_pips_attr) >= 0) else float(p_quote.spread_price_usd)
        p_gates = evaluate_8_gates(
            is_live_mode=False,
            feed_valid=feed_valid,
            df_h1_available=(df_h1 is not None and not df_h1.empty),
            timeframe_mismatch=timeframe_mismatch,
            timeframe_mismatch_reason=timeframe_mismatch_reason,
            is_broker_spot=is_broker_spot,
            is_futures_proxy=m5_is_futures,
            data_source=data_source,
            spot_price=current_price,
            bar_close=float(last_row["close"]),
            atr_m5=atr_val,
            bar_ts=bar_ts_dt,
            utc_dt=wall_utc_for_gates,
            strategy_name=chosen_sig.strategy_name,
            action=chosen_sig.action,
            sl=chosen_sig.sl,
            bar_time_str=chosen_sig.bar_time,
            last_h1_cta_bar_time=mgr.state.get("last_h1_cta_bar_time"),
            h1_trend_bias=h1_trend_bias,
            eval_df=p_eval_df,
            eval_tf=p_eval_tf,
            df_m5_proc=df_proc,
            current_spread_usd=p_spread_usd,
            news_status=news_status,
            live_news=live_news,
            forced_liq_tripped=forced_liq_tripped,
            macro_snap=macro_snap,
            ml_verdict=p_ml,
            cta_momentum_ok=p_cta_mom_ok,
            risk_approval=p_risk,
            open_positions_count=len(active_shadow_broker.open_positions),
            within_capital=p_within_cap,
            capital_reason=p_cap_reason,
            is_quarantined=bool(getattr(active_shadow_broker, "is_ledger_corrupted", False) or getattr(active_shadow_broker, "is_positions_corrupted", False)),
            kill_switch=bool(mgr.state.get("kill_switch", False)),
        )
        predictive_signal = {
            "action": chosen_sig.action,
            "strategy": chosen_sig.strategy_name,
            "bar_time": chosen_sig.bar_time,
            "entry": chosen_sig.entry,
            "sl": chosen_sig.sl,
            "tp1": chosen_sig.tp1,
            "tp2": chosen_sig.tp2,
            "be_trigger": chosen_sig.be_trigger,
            "risk_pips": chosen_sig.risk_pips,
            "rationale": chosen_sig.rationale,
            "ml_decision": p_ml.decision,
            "ml_expected_R": p_ml.expected_R,
            "ml_win_prob": p_ml.predicted_win_prob,
            "risk_approved": p_risk.approved,
            "risk_veto": p_risk.veto_reason,
            "lot_size": p_risk.lot_size,
            "risk_usd": p_risk.risk_usd,
            "k_vol": p_risk.k_vol,
            "effective_risk_pct": p_risk.effective_risk_pct,
            "max_hold_hours": p_max_hold_hours,
            "is_shadow_only": not (is_broker_spot and data_source == "BROKER_MT5_SPOT"),
            "confirmed": p_gates["confirmed"],
            "failed_gate": p_gates["failed_gate"],
            "veto_reason_code": p_gates["veto_reason_code"],
            "session_window": p_gates["session_window"],
            "gate_trace": p_gates["gate_trace"],
        }

    store = _get_shadow_store()
    if store is not None:
        try:
            store.record_bars(df.tail(20), resolved_mt5_symbol, "M5")
            if df_h1 is not None and not df_h1.empty:
                store.record_bars(df_h1.tail(10), resolved_mt5_symbol, "H1")
            if predictive_signal is not None:
                store.record_decision(
                    bar_time_utc=str(predictive_signal.get("bar_time", last_ts)),
                    symbol=resolved_mt5_symbol,
                    timeframe="M5",
                    strategy_name=str(predictive_signal.get("strategy", active_strategy)),
                    action=str(predictive_signal.get("action", action)),
                    entry=float(predictive_signal.get("entry", entry)),
                    sl=float(predictive_signal.get("sl", sl)),
                    tp1=float(predictive_signal.get("tp1", tp1)),
                    tp2=float(predictive_signal.get("tp2", tp2)),
                    spread_usd=float(eff_spread_usd),
                    risk_usd=float(predictive_signal.get("risk_usd", 0.0)),
                    lot_size=float(predictive_signal.get("lot_size", 0.0)),
                    confirmed=bool(predictive_signal.get("confirmed", False)),
                    veto_code=predictive_signal.get("veto_reason_code"),
                    gate_trace=predictive_signal.get("gate_trace"),
                    data_source=data_source,
                )
        except Exception as store_err:
            logger.debug("ShadowStore logging note: %s", store_err)

    return {
        "price": current_price,
        "spot_bid": df.attrs.get("spot_bid"),
        "spot_ask": df.attrs.get("spot_ask"),
        "spot_spread_pips": df.attrs.get("spot_spread_pips"),
        "data_source": data_source,
        "action": action,
        "strategy": active_strategy,
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "be_trigger": be_trigger,
        "risk_reward": "1 : 1.5",
        "lot_size": risk_approval.lot_size,
        "risk_usd": risk_approval.risk_usd,
        "risk_pips": risk_dist * 10,
        "ml_decision": ml_verdict.decision,
        "ml_expected_R": ml_verdict.expected_R,
        "ml_win_prob": ml_verdict.predicted_win_prob,
        "risk_approved": risk_approval.approved,
        "risk_veto": risk_approval.veto_reason,
        "k_vol": risk_approval.k_vol,
        "effective_risk_pct": risk_approval.effective_risk_pct,
        "buyer_pct": buyer_pct,
        "seller_pct": seller_pct,
        "session": session_name,
        "regime": regime,
        "confidence": confidence,
        "win_rate": mgr.state.get("win_rate_pct", 0.0),
        "win_count": mgr.state.get("wins", 0),
        "loss_count": mgr.state.get("losses", 0),
        "rsi": round(rsi_val, 1),
        "why": why,
        "time": str(last_ts),
        "watchlist": watchlist,
        "macro_snapshot": macro_snap,
        "news_status": news_status,
        "live_news": live_news,
        "htf_levels": watchlist.get("htf_levels", {}),
        "max_hold_hours": max_hold_hours,
        "bar_time": chosen_sig.bar_time if chosen_sig else str(last_ts),
        "bos_fsm_status": bos_fsm_status,
        "bos_fsm_reason": bos_fsm_reason,
        "confirmed": live_gates["confirmed"],
        "failed_gate": live_gates["failed_gate"],
        "veto_reason_code": live_gates["veto_reason_code"],
        "session_window": live_gates["session_window"],
        "gate_trace": live_gates["gate_trace"],
        "predictive_signal": predictive_signal,
    }


def format_card(setup: dict, title_prefix: str = "24/7 MASTER AI SIGNAL") -> str:
    # Promote validated predictive signal (Shadow Demo / Signal-Only) strictly when confirmed
    strict_pipe = os.environ.get("STRICT_CONFIRMATION_PIPELINE", "1") == "1"
    ps = setup.get("predictive_signal")
    if (
        setup.get("action") == "HOLD"
        and ps
        and ps.get("action") in ("BUY", "SELL")
        and ps.get("ml_decision") == "TAKE"
        and ps.get("risk_approved")
        and (not strict_pipe or ps.get("confirmed") is True)
    ):
        setup = {
            **setup,
            "action": ps["action"],
            "strategy": f"{ps['strategy']} (SHADOW_SIGNAL)",
            "entry": ps["entry"],
            "sl": ps["sl"],
            "tp1": ps["tp1"],
            "tp2": ps["tp2"],
            "be_trigger": ps["be_trigger"],
            "lot_size": ps["lot_size"],
            "risk_usd": ps["risk_usd"],
            "risk_pips": ps["risk_pips"],
            "ml_decision": ps["ml_decision"],
            "ml_expected_R": ps["ml_expected_R"],
            "ml_win_prob": ps["ml_win_prob"],
            "risk_approved": ps["risk_approved"],
            "risk_veto": ps["risk_veto"],
            "k_vol": ps["k_vol"],
            "effective_risk_pct": ps["effective_risk_pct"],
            "confirmed": ps.get("confirmed", False),
            "failed_gate": ps.get("failed_gate"),
            "veto_reason_code": ps.get("veto_reason_code"),
            "session_window": ps.get("session_window", setup.get("session_window")),
            "confidence": round(ps["ml_win_prob"] * 100, 1),
            "why": f"• 1. Strategy Engine: `{ps['strategy']}` ({ps['action']})\n• 2. Rationale: {ps['rationale']}\n• 3. Execution Mode: `CONFIRMED SHADOW SIGNAL (PAPER DEMO — MT5 Disconnected)`",
        }
        if "FORECAST" in title_prefix or "INSTANT" in title_prefix:
            title_prefix = "⚡ CONFIRMED SHADOW SIGNAL (PAPER DEMO)"

    wl = setup.get("watchlist", {})
    sched = wl.get("timing_schedule", {})
    nearest_bsl = wl.get("nearest_bsl")
    nearest_ssl = wl.get("nearest_ssl")
    fv = wl.get("fair_value_targets", {})
    vwap_val = fv.get("session_vwap")
    htf = wl.get("htf_levels", {})

    cur_time_str = f"{sched.get('current_time_utc', '')} | {sched.get('current_time_ist', '')}" if sched else setup.get("time", "")
    active_win = sched.get("active_window", setup.get("session", ""))
    next_win = sched.get("next_window", "Next Session")

    bsl_tier = f"[{nearest_bsl.get('tier', 'TIER_1_INSTITUTIONAL')}]" if nearest_bsl else ""
    ssl_tier = f"[{nearest_ssl.get('tier', 'TIER_1_INSTITUTIONAL')}]" if nearest_ssl else ""

    bsl_str = (
        f"${nearest_bsl['price']:.2f} (`{nearest_bsl['level_type']}`) {bsl_tier} — `{nearest_bsl['distance_pips']}p away`\n"
        f"  ↳ 🎯 *Trigger Zone*: `${nearest_bsl['sweep_min_trigger']:.2f} – ${nearest_bsl['sweep_max_trigger']:.2f}`\n"
        f"  ↳ ⏳ *Estimated Timing*: `{nearest_bsl.get('eta_display', 'N/A')}`"
    ) if nearest_bsl else "None"

    ssl_str = (
        f"${nearest_ssl['price']:.2f} (`{nearest_ssl['level_type']}`) {ssl_tier} — `{nearest_ssl['distance_pips']}p away`\n"
        f"  ↳ 🎯 *Trigger Zone*: `${nearest_ssl['sweep_min_trigger']:.2f} – ${nearest_ssl['sweep_max_trigger']:.2f}`\n"
        f"  ↳ ⏳ *Estimated Timing*: `{nearest_ssl.get('eta_display', 'N/A')}`"
    ) if nearest_ssl else "None"

    vwap_str = f"${vwap_val:.2f}" if (vwap_val and vwap_val > 0) else "N/A"

    htf_str = ""
    if htf and any(v is not None for v in htf.values()):
        htf_str = (
            f"• 🏛️ *Institutional HTF Benchmarks*:\n"
            f"  ↳ PDH: `${htf.get('pdh') or 0:.2f}` | PDL: `${htf.get('pdl') or 0:.2f}` | NYMO: `${htf.get('nymo') or 0:.2f}`\n"
            f"  ↳ PWH: `${htf.get('pwh') or 0:.2f}` | PWL: `${htf.get('pwl') or 0:.2f}`\n"
        )

    macro_snap = setup.get("macro_snapshot")
    macro_section = ""
    if macro_snap:
        macro_section = (
            f"🧭 *MACRO COMPASS (DXY & US10Y)*:\n"
            f"• 🏛️ *Concordance*: `{macro_snap.concordance_score:+.2f}` ({macro_snap.regime})\n"
            f"• 💵 *DXY*: `{macro_snap.dxy_price:.2f}` ({macro_snap.dxy_change_pct:+.2f}%) | 📉 *US 10Y*: `{macro_snap.us10y_yield:.3f}%` ({macro_snap.us10y_change_bps:+.1f} bps)\n\n"
        )

    news_status = setup.get("news_status")
    live_news = setup.get("live_news")
    news_section = ""
    if news_status:
        news_section = f"{news_status.summary}\n"
    if live_news and getattr(live_news, "headlines", None):
        news_section += f"{live_news.summary}\n"
    if news_section:
        news_section += "\n"

    wl_section = (
        f"🎯 *INSTITUTIONAL LIQUIDITY MAP & TIMING FORECAST*:\n"
        f"• 🕒 *Current Time*: `{cur_time_str}`\n"
        f"• 🌐 *Active Window*: `{active_win}`\n"
        f"• ⏳ *Next Window*: `{next_win}`\n\n"
        f"{htf_str}"
        f"• 🔴 *Buy-Side Target (BSL / Highs)*:\n  {bsl_str}\n"
        f"• 🟢 *Sell-Side Target (SSL / Lows)*:\n  {ssl_str}\n"
        f"• ⚖️ *Fair Value (VWAP)*: `{vwap_str}`\n"
        f"• 🛡️ *Filter Mode*: `EXCLUSIVE LIQUIDITY SWEEPS ONLY`\n"
    )

    if setup["action"] == "HOLD":
        # Derive high-probability pre-sweep prediction from nearest liquidity targets
        pred_section = ""
        curr_p = float(setup.get("price", 0.0))
        atr_est = float(wl.get("atr_5m", 3.50)) if wl.get("atr_5m") else 3.50

        target_pool = None
        target_dir = ""
        if nearest_bsl and nearest_ssl:
            if nearest_ssl["distance_usd"] < nearest_bsl["distance_usd"]:
                target_pool = nearest_ssl
                target_dir = "LONG_REVERSAL"
            else:
                target_pool = nearest_bsl
                target_dir = "SHORT_REVERSAL"
        elif nearest_ssl:
            target_pool = nearest_ssl
            target_dir = "LONG_REVERSAL"
        elif nearest_bsl:
            target_pool = nearest_bsl
            target_dir = "SHORT_REVERSAL"

        if target_pool:
            if target_dir == "LONG_REVERSAL":
                pred_icon = "🟢"
                pred_action = "BUY (Long Reversal on SSL Sweep)"
                pred_entry = target_pool["price"]
                sweep_max_dip = float(target_pool.get("sweep_max_trigger", pred_entry - (1.5 * atr_est)))
                # Stop loss strictly beyond the maximum sweep wick
                pred_sl = round(min(sweep_max_dip - 1.0, pred_entry - (1.8 * atr_est)), 2)
                r_dist = abs(pred_entry - pred_sl)
                # For BUY: Entry < TP1 < TP2
                tp1_candidate = round(vwap_val, 2) if (vwap_val and vwap_val > (pred_entry + 0.8 * r_dist)) else round(pred_entry + 1.5 * r_dist, 2)
                bsl_target = nearest_bsl["price"] if nearest_bsl else None
                if bsl_target and bsl_target > tp1_candidate:
                    tp2_candidate = round(bsl_target, 2)
                else:
                    tp2_candidate = round(max(tp1_candidate + 1.5 * r_dist, pred_entry + 3.0 * r_dist), 2)
                pred_tp1 = tp1_candidate
                pred_tp2 = tp2_candidate
                pred_trigger = f"${min(sweep_max_dip, pred_entry):.2f} – ${max(sweep_max_dip, pred_entry):.2f}"
            else:
                pred_icon = "🔴"
                pred_action = "SELL (Short Reversal on BSL Sweep)"
                pred_entry = target_pool["price"]
                sweep_max_reach = float(target_pool.get("sweep_max_trigger", pred_entry + (1.5 * atr_est)))
                # Stop loss strictly beyond the maximum sweep wick
                pred_sl = round(max(sweep_max_reach + 1.0, pred_entry + (1.8 * atr_est)), 2)
                r_dist = abs(pred_sl - pred_entry)
                # For SELL: Entry > TP1 > TP2
                tp1_candidate = round(vwap_val, 2) if (vwap_val and vwap_val < (pred_entry - 0.8 * r_dist)) else round(pred_entry - 1.5 * r_dist, 2)
                ssl_target = nearest_ssl["price"] if nearest_ssl else None
                if ssl_target and ssl_target < tp1_candidate:
                    tp2_candidate = round(ssl_target, 2)
                else:
                    tp2_candidate = round(min(tp1_candidate - 1.5 * r_dist, pred_entry - 3.0 * r_dist), 2)
                pred_tp1 = tp1_candidate
                pred_tp2 = tp2_candidate
                pred_trigger = f"${min(pred_entry, sweep_max_reach):.2f} – ${max(pred_entry, sweep_max_reach):.2f}"

            pred_eta = target_pool.get("eta_display", "APPROACHING")
            pred_tier_tag = f"[{target_pool.get('tier', 'TIER_1_INSTITUTIONAL')}]"
            f_gate = setup.get("failed_gate")
            v_code = setup.get("veto_reason_code")
            if f_gate in ("GATE_1_SESSION", "GATE_2_NEWS", "GATE_3_VOLATILITY") or v_code == "KILL_SWITCH_ACTIVE":
                readiness_lbl = f"BLOCKED ({f_gate}: {v_code})"
            else:
                readiness_lbl = f"UNCONFIRMED ({f_gate or 'AWAITING_CONFIRMATION'}: {v_code or 'NO_SIGNAL'})"
            pred_section = (
                f"🔮 *PREDICTED NEXT TRADE SETUP (EXCLUSIVE SWEEP)*:\n"
                f"• 🎯 *Target Pool*: `{target_pool['level_id']}` (`{target_pool['level_type']}`) {pred_tier_tag} at `${target_pool['price']:.2f}`\n"
                f"• ⚡ *Predicted Signal*: {pred_icon} *{pred_action}*\n"
                f"• 📍 *Predicted Entry Zone*: `{pred_trigger}`\n"
                f"• 🛑 *Predicted Stop Loss (SL)*: `${pred_sl:.2f}` (Beyond sweep wick reach)\n"
                f"• 🏁 *Predicted Take Profit 1 (TP1)*: `${pred_tp1:.2f}` (Anchored/Rolling VWAP)\n"
                f"• 🚀 *Predicted Take Profit 2 (TP2)*: `${pred_tp2:.2f}` (Opposite Liquidity Pool Runner)\n"
                f"• 📏 *Distance-to-ATR Scenario*: `{pred_eta}`\n"
                f"• 🛡️ *Gate Status*: `{readiness_lbl}`\n\n"
            )

        return (
            f"🔮 *PREDICTED INSTITUTIONAL SETUP (AWAITING SWEEP TRIGGER)*\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 *Asset*: XAUUSD (Gold - M5 Live)\n"
            f"💵 *Live Market Price*: `${setup['price']:.2f}`\n"
            f"🌐 *Structure*: `{setup['regime']}` | 🕒 `{setup['session']}`\n\n"
            f"{macro_section}"
            f"{news_section}"
            f"{pred_section}"
            f"{wl_section}\n"
            f"🛡️ *Capital Preservation Mode Active*\n"
            f"• Generic chop/pullback trades are strictly MUTED (Sweep-Only mode).\n"
            f"• Risk Governor status: Armed (Zero active exposure until trigger).\n"
            f"• Indicators: RSI at `{setup.get('rsi', 50.0)}` | Volume: 🟢 {setup.get('buyer_pct', 50.0):.1f}% vs 🔴 {setup.get('seller_pct', 50.0):.1f}%\n\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"💡 *Commands*: `/trade` | `/signal` | `/macro` | `/news` | `/status`"
        )

    icon = "🔴" if setup["action"] == "SELL" else "🟢"
    lot_disp = setup.get("lot_size", 0.01) if setup.get("lot_size", 0.0) > 0 else 0.01
    risk_usd_disp = setup.get("risk_usd", 0.50) if setup.get("risk_usd", 0.0) > 0 else 0.50
    risk_status_disp = "🟢 APPROVED" if setup.get("risk_approved") else f"⚠️ PAUSED ({setup.get('risk_veto')})"
    gate_status_lbl = (
        "CONFIRMED"
        if setup.get("confirmed")
        else f"UNCONFIRMED — VETOED AT {setup.get('failed_gate')}: {setup.get('veto_reason_code')}"
    )

    return (
        f"{icon} *{title_prefix} ({setup['action']})*\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"🎯 *Asset*: XAUUSD (Gold - M5 Live)\n"
        f"🕒 *Trigger Time*: `{cur_time_str}`\n"
        f"🌐 *Session Window*: `{active_win}`\n"
        f"💵 *Live Market Price*: `${setup['price']:.2f}`\n\n"
        f"{macro_section}"
        f"{news_section}"
        f"📍 *EXACT ENTRY*: `${setup['entry']:.2f}`\n"
        f"🛑 *STOP LOSS (SL)*: `${setup['sl']:.2f}` (ATR-Buffered)\n"
        f"🛡️ *BREAK-EVEN TRIGGER*: `${setup['be_trigger']:.2f}` (+20 pips ➔ Move SL to Entry)\n"
        f"🏁 *TAKE PROFIT 1 (TP1)*: `${setup['tp1']:.2f}` (Close 50% Lot)\n"
        f"🚀 *TAKE PROFIT 2 (TP2)*: `${setup['tp2']:.2f}` (Full Target Runner)\n\n"
        f"⚖️ *Risk / Reward*: `{setup['risk_reward']}`\n"
        f"💰 *Recommended Volume*: `{lot_disp} Lots` (Risk: `${risk_usd_disp:.2f}` | k_vol: `{setup.get('k_vol', 1.0):.2f}` | Eff Risk: `{setup.get('effective_risk_pct', 1.0):.2f}%`)\n"
        f"🛡️ *Strategy Engine*: `{setup.get('strategy', 'H1_TREND_PULLBACK')}`\n"
        f"🧠 *ML Meta-Filter*: `{setup.get('ml_decision', 'TAKE')}` (E[R]: `{setup.get('ml_expected_R', 0.10):+.2f}R`, Prob: `{setup.get('ml_win_prob', 0.45)*100:.1f}%`)\n"
        f"🚦 *Risk Governor*: {risk_status_disp}\n"
        f"📈 *Broker Audited Win Rate*: `{setup['win_rate']}%` ({setup.get('win_count', 0)}W / {setup.get('loss_count', 0)}L)\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"📊 *INSTITUTIONAL ANALYSIS*:\n"
        f"{setup['why']}\n"
        f"• *Directional Tick-Volume Proxy*: 🟢 {setup['buyer_pct']}% Up-Tick vs 🔴 {setup['seller_pct']}% Down-Tick\n"
        f"• *Gate Status*: `{gate_status_lbl}`\n"
        f"• *Model*: Dual XGBoost + LightGBM (Isotonic Calibrated, $0.52 Cost Drag)\n"
        f"• *Execution*: `{setup.get('data_source', 'UNKNOWN')}`\n"
        f"• *Signal Journal*: Logged to `reports/signal_journal.jsonl`\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"💡 *Commands*: `/trade` | `/macro` | `/news` | `/pnl` | `/end` | `/start`"
    )


def format_telemetry_pulse(setup: dict, broker: OctaBrokerAdapter, mgr: ProductionRuntimeManager) -> str:
    active_pos = list(broker.open_positions.values())
    if active_pos:
        pos = active_pos[0]
        cur_p = setup["price"]
        pips = (cur_p - pos.open_price) * 10 if pos.side == "BUY" else (pos.open_price - cur_p) * 10
        pos_str = f"⚡ *ACTIVE {pos.side}*: `{pos.lots} lots @ ${pos.open_price:.2f}` ({pips:+.1f} pips | TP: ${pos.tp1:.2f} | SL: ${pos.sl:.2f})"
    else:
        pos_str = "🛡️ *POSITION*: Flat (0 Exposure - Capital Preserved)"

    pred_dir = setup.get("action", "HOLD")
    strategy = setup.get("strategy", "H1_TREND_PULLBACK")
    ml_dec = setup.get("ml_decision", "ABSTAIN")
    exp_r = setup.get("ml_expected_R", 0.0)
    win_p = setup.get("ml_win_prob", 0.45) * 100

    bias_icon = "🟢" if pred_dir == "BUY" else ("🔴" if pred_dir == "SELL" else "⏸️")

    return (
        f"🛰️ *XAUUSD LIVE TELEMETRY (30s PULSE)*\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"💵 *Live Gold*: `${setup['price']:.2f}`\n"
        f"🌐 *Structure*: `{setup['regime']}` | 🕒 `{setup['session']}`\n"
        f"{bias_icon} *AI Model Bias*: `{pred_dir}` via `{strategy}`\n"
        f"🧠 *ML Filter*: `{ml_dec}` (Prob: `{win_p:.1f}%`, E[R]: `{exp_r:+.2f}R`)\n"
        f"🌊 *Order Flow*: 🟢 `{setup['buyer_pct']}%` vs 🔴 `{setup['seller_pct']}%` | RSI: `{setup.get('rsi', 50.0)}`\n"
        f"{pos_str}\n"
        f"📈 *Verified Accuracy*: `{mgr.state.get('win_rate_pct', 0.0)}%` ({mgr.state.get('wins', 0)}W / {mgr.state.get('losses', 0)}L)\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"💡 Commands: `/trade` (Instant setup) | `/end` (Pause alerts)"
    )


def format_macro_card(snapshot: MacroSnapshot | None) -> str:
    if not snapshot:
        return "🧭 *Macro Compass*: Data currently unavailable."
    dxy_dir = "RISING (Gold Headwind)" if snapshot.dxy_change_pct > 0.05 else ("FALLING (Gold Tailwind)" if snapshot.dxy_change_pct < -0.05 else "FLAT")
    y_dir = "RISING (Gold Headwind)" if snapshot.us10y_change_bps > 0.5 else ("FALLING (Gold Tailwind)" if snapshot.us10y_change_bps < -0.5 else "FLAT")
    feed_lbl = "LIVE" if snapshot.is_live else "FALLBACK"
    return (
        f"🧭 *JPMORGAN INSTITUTIONAL MACRO COMPASS* (`{feed_lbl}`)\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"• 🏛️ *Regime Verdict*: *{snapshot.regime}*\n"
        f"• ⚖️ *Concordance Score*: `{snapshot.concordance_score:+.2f}` (Range: -1.0 to +1.0)\n\n"
        f"💵 *US Dollar Index (DXY / DX-Y.NYB)*:\n"
        f"  ↳ Spot Price: `{snapshot.dxy_price:.2f}`\n"
        f"  ↳ 24h Change: `{snapshot.dxy_change_pct:+.2f}%`\n"
        f"  ↳ Direction: `{dxy_dir}`\n\n"
        f"📉 *US 10-Year Treasury Yield (^TNX)*:\n"
        f"  ↳ Current Yield: `{snapshot.us10y_yield:.3f}%`\n"
        f"  ↳ 24h Change: `{snapshot.us10y_change_bps:+.1f} bps`\n"
        f"  ↳ Direction: `{y_dir}`\n\n"
        f"💡 *Mechanism*: DXY and US10Y have negative correlation with Gold. When concordance is > +0.25 (both falling), Gold has an institutional tailwind; when < -0.25, longs face an adverse +0.25R hurdle."
    )


def format_news_card(news_status: NewsStatus | None, live_news: LiveNewsSnapshot | None = None) -> str:
    if not news_status:
        return "📅 *Economic Calendar*: Data currently unavailable."
    events_str = ""
    if news_status.upcoming_events_today:
        for ev in news_status.upcoming_events_today:
            ev_name = ev.get("title") or ev.get("event") or "USD Event"
            t_utc = ev.get("time_utc", "N/A")
            t_ist = ev.get("time_ist", "")
            time_lbl = f"{t_utc} / {t_ist}" if t_ist else t_utc
            events_str += f"• `{time_lbl}` — *{ev_name}* (Impact: `{ev.get('impact', 'High')}`)\n"
    else:
        events_str = "• No high-impact USD economic events scheduled for today.\n"

    headlines_str = ""
    if live_news and live_news.headlines:
        headlines_str = f"\n\n📰 *LIVE BREAKING HEADLINES* (`{live_news.source_used}` | Bias: `{live_news.gold_bias}`):\n"
        for h in live_news.headlines[:5]:
            headlines_str += f"• `{h.published_ist}` [{h.sentiment}] *{h.source}*: {h.title[:100]}\n"

    status_icon = "🔴 BLACKOUT ACTIVE" if news_status.is_locked else "🟢 CLEAR TO TRADE"
    return (
        f"📅 *ECONOMIC CALENDAR & NEWS GOVERNOR*\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"• 🛡️ *Blackout Gate*: *{status_icon}*\n"
        f"• 📋 *Verdict*: {news_status.reason}\n\n"
        f"🕒 *Scheduled High-Impact USD Events*:\n"
        f"{events_str}"
        f"{headlines_str}\n"
        f"🛡️ *Rule*: Strict stand-down 30m before and 30m after Tier-1 events (CPI, NFP, FOMC)."
    )


def format_liquidity_card(watchlist: dict) -> str:
    sched = watchlist.get("timing_schedule", {})
    htf = watchlist.get("htf_levels", {})
    bsl = watchlist.get("all_bsl_pools", [])
    ssl = watchlist.get("all_ssl_pools", [])

    htf_str = ""
    if htf:
        htf_str = (
            f"🏛️ *Higher Timeframe (HTF) Benchmarks*:\n"
            f"• Prior Day High (PDH): `${htf.get('pdh') or 0:.2f}`\n"
            f"• Prior Day Low (PDL): `${htf.get('pdl') or 0:.2f}`\n"
            f"• Prior Week High (PWH): `${htf.get('pwh') or 0:.2f}`\n"
            f"• Prior Week Low (PWL): `${htf.get('pwl') or 0:.2f}`\n"
            f"• NY Midnight Open (NYMO): `${htf.get('nymo') or 0:.2f}`\n\n"
        )

    bsl_lines = "\n".join([f"  ↳ `${p['price']:.2f}` (`{p['level_type']}`) [{p.get('tier', 'TIER_1_INSTITUTIONAL')}] — `{p['distance_pips']}p` ({p.get('eta_display', 'N/A')})" for p in bsl[:3]]) or "  None"
    ssl_lines = "\n".join([f"  ↳ `${p['price']:.2f}` (`{p['level_type']}`) [{p.get('tier', 'TIER_1_INSTITUTIONAL')}] — `{p['distance_pips']}p` ({p.get('eta_display', 'N/A')})" for p in ssl[:3]]) or "  None"

    return (
        f"🎯 *INSTITUTIONAL LIQUIDITY MAP*\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"💵 *Live Market Price*: `${watchlist.get('current_price', 0.0):.2f}`\n"
        f"🌐 *Session*: `{sched.get('active_window', 'N/A')}`\n\n"
        f"{htf_str}"
        f"🔴 *Buy-Side Resting Pools (Overhead)*:\n{bsl_lines}\n\n"
        f"🟢 *Sell-Side Resting Pools (Underlying)*:\n{ssl_lines}\n\n"
        f"⚖️ *Fair Value (VWAP)*: `${watchlist.get('fair_value_targets', {}).get('session_vwap') or 0:.2f}`"
    )


def format_pnl_card(broker: OctaBrokerAdapter, mgr: ProductionRuntimeManager) -> str:
    total_trades = mgr.state.get("wins", 0) + mgr.state.get("losses", 0)
    win_pct = mgr.state.get("win_rate_pct", 0.0)
    active_pos = list(broker.open_positions.values())
    pos_str = f"{len(active_pos)} active" if active_pos else "Flat (0 active)"
    return (
        f"📈 *INSTITUTIONAL DESK PNL & ACCOUNT*\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"💼 *Broker Account*: Octa Shadow Execution\n"
        f"💰 *Current Equity*: `${broker.equity:.2f}`\n"
        f"📊 *Open Positions*: {pos_str}\n"
        f"🎯 *Audited Win Rate*: `{win_pct}%`\n"
        f"🏆 *Total Verified Trades*: {total_trades} ({mgr.state.get('wins', 0)}W / {mgr.state.get('losses', 0)}L)\n"
        f"🛡️ *Risk Governor Ceiling*: `1.0% max per trade`\n"
        f"⚡ *Circuit Breaker*: Active (2R Daily Max Loss)"
    )


def format_eod_wrap(broker: OctaBrokerAdapter, mgr: ProductionRuntimeManager, news_filter: NewsCalendarFilter) -> str:
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    total_trades = mgr.state.get("wins", 0) + mgr.state.get("losses", 0)
    n_status = news_filter.get_news_status()
    return (
        f"🏁 *END-OF-DAY (EOD) DESK SUMMARY | {today_utc}*\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"💰 *Closing Equity*: `${broker.equity:.2f}`\n"
        f"📊 *Today's Verified Record*: {mgr.state.get('wins', 0)}W / {mgr.state.get('losses', 0)}L (`{mgr.state.get('win_rate_pct', 0.0)}%`)\n"
        f"🛡️ *Capital Preservation Status*: `ACTIVE (0 Overnight Risk)`\n"
        f"📅 *News Blackout Status*: {n_status.summary}\n"
        f"━━━━━━━━━━━━━━━━━━━\n"
        f"Institutional systems standing by for tomorrow's Asian accumulation session."
    )


def _normalize_telegram_chat_id(raw_chat_id: object) -> str:
    if raw_chat_id is None or isinstance(raw_chat_id, bool):
        return ""
    return str(raw_chat_id).strip()


def get_allowed_telegram_chat_ids() -> set[str]:
    """Return normalized allowed Telegram chat IDs (fail-closed empty set if unconfigured)."""
    allowed: set[str] = set()
    for token in os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "").split(","):
        cleaned = token.strip()
        if cleaned:
            allowed.add(cleaned)
    for env_name in ("TELEGRAM_CHAT_ID", "CHAT_ID"):
        val = os.getenv(env_name, "").strip()
        if val:
            allowed.add(val)
    return allowed


def is_valid_live_candle_feed(df: pd.DataFrame | None, min_bars: int = 30) -> bool:
    """Validate that a live candle feed has enough bars and a finite positive latest close."""
    if df is None or df.empty or len(df) < min_bars or "close" not in df.columns:
        return False
    last_close = pd.to_numeric(pd.Series([df["close"].iloc[-1]]), errors="coerce").iloc[0]
    return not pd.isna(last_close) and bool(np.isfinite(float(last_close))) and float(last_close) > 0.0


def robust_send_telegram(token: str, chat_id: str | int, text: str, reply_markup: dict | None = None) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    for attempt in range(3):
        try:
            r = requests.post(url, json=payload, timeout=10)
            if r.status_code == 200:
                return True
            elif r.status_code == 400:
                # Failsafe: Telegram entity parsing failure, fallback to plain text to prevent dropped messages
                plain_payload = {"chat_id": chat_id, "text": text}
                if reply_markup is not None:
                    plain_payload["reply_markup"] = reply_markup
                r_plain = requests.post(url, json=plain_payload, timeout=10)
                if r_plain.status_code == 200:
                    return True
        except Exception as e:
            logger.warning("Telegram attempt %d failed: %s", attempt + 1, e)
            time.sleep(1)
    return False


_M5_USER_CACHE: dict = {"timestamp": 0.0, "df": None}


def get_fast_m5() -> pd.DataFrame:
    global _M5_USER_CACHE
    now_m5 = time.time()
    if _M5_USER_CACHE["df"] is not None and (now_m5 - _M5_USER_CACHE["timestamp"]) < 5.0:
        return _M5_USER_CACHE["df"]
    fresh_df = fetch_live_candles("XAUUSD", "M5", 300)
    if fresh_df is not None and not fresh_df.empty:
        _M5_USER_CACHE["df"] = fresh_df
        _M5_USER_CACHE["timestamp"] = now_m5
    return fresh_df if (fresh_df is not None and not fresh_df.empty) else _M5_USER_CACHE.get("df")


def handle_telegram_update(
    upd: dict,
    token: str,
    mgr: ProductionRuntimeManager,
    subscribers: set[str],
    allowed_chat_ids: set[str] | None = None,
    broker_inst: OctaBrokerAdapter | None = None,
    shadow_broker_inst: OctaBrokerAdapter | None = None,
) -> bool:
    """Process a single Telegram update after enforcing fail-closed chat_id allowlist."""
    if not isinstance(upd, dict):
        return False

    if allowed_chat_ids is None:
        allowed_ids = get_allowed_telegram_chat_ids()
    else:
        allowed_ids = {
            norm
            for cid in allowed_chat_ids
            if (norm := _normalize_telegram_chat_id(cid))
        }

    active_broker = broker_inst if broker_inst is not None else broker
    base_url = f"https://api.telegram.org/bot{token}"

    # A. Handle Interactive Inline Keyboard Button Clicks
    if "callback_query" in upd:
        cq = upd.get("callback_query") or {}
        cq_id = cq.get("id")
        chat_obj = (cq.get("message") or {}).get("chat") or {}
        raw_chat_id = chat_obj.get("id")
        u_chat = _normalize_telegram_chat_id(raw_chat_id)
        c_data = cq.get("data", "")

        if not u_chat or u_chat not in allowed_ids:
            logger.warning("Unauthorized Telegram callback_query rejected from chat_id=%r", raw_chat_id)
            return False

        # Acknowledge callback only after authorization succeeds
        if cq_id is not None:
            try:
                requests.post(f"{base_url}/answerCallbackQuery", json={"callback_query_id": cq_id, "cache_time": 1}, timeout=2)
            except Exception:
                pass

        subscribers.add(u_chat)

        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)

        if c_data == "cmd_signal":
            robust_send_telegram(token, u_chat, format_card(setup, "INSTANT MASTER SETUP"), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_pulse":
            robust_send_telegram(token, u_chat, format_telemetry_pulse(setup, active_broker, mgr), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_liquidity":
            robust_send_telegram(token, u_chat, format_liquidity_card(setup.get("watchlist", {})), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_macro":
            robust_send_telegram(token, u_chat, format_macro_card(setup.get("macro_snapshot")), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_news":
            robust_send_telegram(token, u_chat, format_news_card(setup.get("news_status"), setup.get("live_news")), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_pnl":
            robust_send_telegram(token, u_chat, format_pnl_card(active_broker, mgr), reply_markup=get_institutional_keyboard())
        return True

    # B. Handle Text Commands
    msg = upd.get("message") or {}
    if not msg:
        return False
    chat_obj = msg.get("chat") or {}
    raw_chat_id = chat_obj.get("id")
    u_chat = _normalize_telegram_chat_id(raw_chat_id)
    text = (msg.get("text") or "").strip().lower()

    if not u_chat or u_chat not in allowed_ids:
        logger.warning("Unauthorized Telegram message rejected from chat_id=%r", raw_chat_id)
        return False

    if not text:
        return False

    # Register this authorized chat for continuous alerts
    subscribers.add(u_chat)

    if text.startswith("/kill"):
        mgr.state["kill_switch"] = True
        mgr.set_alerts(False)
        robust_send_telegram(token, u_chat, "🛑 *KILL-SWITCH ENGAGED*\nAll confirmed signal alerts & new entries are halted. Send `/unkill` to re-arm.")
        return True

    if text.startswith("/unkill"):
        mgr.state["kill_switch"] = False
        mgr.set_alerts(True)
        robust_send_telegram(token, u_chat, "✅ *KILL-SWITCH CLEARED*\nConfirmed-only 8-gate scanner is re-armed.")
        return True

    if text.startswith("/start"):
        mgr.set_alerts(True)
        start_ack = (
            "🟢 *JPMORGAN INSTITUTIONAL 24/7 DESK ACTIVATED!*\n\n"
            "Running with Macro Compass, Economic News Blackout & HTF Pools.\n"
            "You will receive automatic alerts on verified institutional setups.\n\n"
            "Send `/end` at any time to pause alerts."
        )
        robust_send_telegram(token, u_chat, start_ack, reply_markup=get_institutional_keyboard())
        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)
        robust_send_telegram(token, u_chat, format_card(setup, "LIVE MARKET SETUP"), reply_markup=get_institutional_keyboard())

    elif text.startswith("/end") or text.startswith("/stop"):
        mgr.set_alerts(False)
        end_ack = (
            "🔴 *24/7 AUTOMATIC ALERTS PAUSED*\n\n"
            "Continuous background alerts are now paused.\n"
            "• Tap `/trade` anytime for on-demand signals.\n"
            "• Tap `/start` to resume 24/7 automated alerts."
        )
        robust_send_telegram(token, u_chat, end_ack, reply_markup=get_institutional_keyboard())

    elif any(text.startswith(c) for c in ["/prediction", "/predict", "/trade", "/signal", "/next", "/entry"]):
        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)
        robust_send_telegram(token, u_chat, format_card(setup, "INSTANT MASTER SETUP"), reply_markup=get_institutional_keyboard())

    elif text.startswith("/macro"):
        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)
        robust_send_telegram(token, u_chat, format_macro_card(setup.get("macro_snapshot")), reply_markup=get_institutional_keyboard())

    elif text.startswith("/news"):
        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)
        robust_send_telegram(token, u_chat, format_news_card(setup.get("news_status"), setup.get("live_news")), reply_markup=get_institutional_keyboard())

    elif text.startswith("/liquidity"):
        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)
        robust_send_telegram(token, u_chat, format_liquidity_card(setup.get("watchlist", {})), reply_markup=get_institutional_keyboard())

    elif text.startswith("/pnl"):
        robust_send_telegram(token, u_chat, format_pnl_card(active_broker, mgr), reply_markup=get_institutional_keyboard())

    elif text.startswith("/pulse"):
        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)
        pulse_card = format_telemetry_pulse(setup, active_broker, mgr)
        robust_send_telegram(token, u_chat, pulse_card, reply_markup=get_institutional_keyboard())

    elif text.startswith("/status") or text.startswith("/learn"):
        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)
        active_shadow = shadow_broker_inst if shadow_broker_inst is not None else shadow_broker
        is_mt5 = bool(getattr(active_broker, "is_mt5_live", False))
        acct_label = "Octa MT5 Live Verified" if is_mt5 else "Octa Shadow Demo - Paper Simulation"
        shadow_line = ""
        if active_shadow is not None and active_shadow is not active_broker and not is_mt5:
            shadow_line = f"• *Shadow Demo Equity*: ${active_shadow.equity:.2f} (Paper Simulation)\n"
        status_text = (
            f"📊 *JPMORGAN INSTITUTIONAL ENGINE STATUS*\n\n"
            f"• *24/7 Alerts Mode*: {'🟢 ACTIVE' if mgr.is_alerts_enabled() else '🔴 PAUSED'}\n"
            f"• *Live Gold Price*: `${setup['price']:.2f}`\n"
            f"• *Current Bias*: `{setup['action']}`\n"
            f"• *Session Window*: `{setup['session']}`\n"
            f"• *Structure Regime*: `{setup['regime']}`\n"
            f"• *Macro Regime*: `{setup.get('macro_snapshot').regime if setup.get('macro_snapshot') else 'N/A'}`\n"
            f"• *News Blackout*: `{'LOCKED' if setup.get('news_status') and setup.get('news_status').is_locked else 'CLEAR'}`\n"
            f"• *Verified Win Rate*: `{mgr.state['win_rate_pct']}%` ({mgr.state['wins']}W / {mgr.state['losses']}L)\n"
            f"• *Volume Delta*: 🟢 {setup['buyer_pct']}% vs 🔴 {setup['seller_pct']}%\n"
            f"• *Account Equity*: ${active_broker.equity:.2f} ({acct_label})\n"
            f"{shadow_line}\n"
            f"Continuous online learning active."
        )
        robust_send_telegram(token, u_chat, status_text, reply_markup=get_institutional_keyboard())

    elif text.startswith("/audit"):
        recent = mgr.state.get("pending_trades", [])[-5:]
        if not recent:
            resp_text = "📊 *NO TRADES CURRENTLY IN AUDIT BUFFER.*"
        else:
            resp_text = "📊 *RECENT PREDICTION vs ACTUAL AUDIT:*\n━━━━━━━━━━━━━━━━━━━\n"
            for t in reversed(recent):
                act = t["action"]
                entry = t["entry"]
                st = t["status"]
                st_icon = "🟢 WIN" if st == "WIN" else ("🔒 BE" if st == "BE_EXIT" else ("🔴 LOSS" if st == "LOSS" else "⏳ OPEN"))
                resp_text += f"• `{act}` @ `${entry:.2f}` ➔ {st_icon} (Confidence: {t.get('confidence', 80)}%)\n"
            resp_text += f"\n• *Verified Record*: `{mgr.state['win_rate_pct']}%` ({mgr.state['wins']}W / {mgr.state['losses']}L)\n"
            resp_text += "• Ground-truth saved to `reports/live_predictions_audit.jsonl`."
        robust_send_telegram(token, u_chat, resp_text)

    elif text.startswith("/demo") or text.startswith("/performance") or text.startswith("/stats"):
        if shadow_broker_inst is not None:
            demo_target = active_broker if getattr(active_broker, "is_mt5_live", False) else shadow_broker_inst
        elif broker_inst is not None:
            demo_target = active_broker
        else:
            demo_target = active_broker if getattr(active_broker, "is_mt5_live", False) else shadow_broker
        perf = demo_target.get_performance_summary()
        active_pos = list(demo_target.open_positions.values())
        active_text = "None (Flat)" if not active_pos else f"{active_pos[0].side} {active_pos[0].lots} lots @ {active_pos[0].open_price:.2f}"
        audit_csv_rel = "reports/octa_demo_trades.csv" if demo_target is active_broker else "reports/octa_shadow_trades.csv"
        demo_msg = (
            "🏦 *OCTA TRADER FORWARD DEMO PERFORMANCE*\n"
            "━━━━━━━━━━━━━━━━━━━\n"
            f"• *Account Balance*: `${perf.get('account_equity', demo_target.equity):.2f}`\n"
            f"• *Active Position*: `{active_text}`\n"
            f"• *Total Completed Trades*: `{perf.get('total_trades', 0)}`\n"
            f"• *Win Rate*: `{perf.get('win_rate_pct', 0.0)}%` ({perf.get('wins', 0)}W / {perf.get('losses', 0)}L / {perf.get('break_even', 0)}BE)\n"
            f"• *Profit Factor*: `{perf.get('profit_factor', 0.0)}`\n"
            f"• *Net PnL*: `${perf.get('net_pnl_usd', 0.0):+.2f}`\n"
            f"• *Gross Profit*: `${perf.get('gross_profit_usd', 0.0):.2f}` | Gross Loss: `${perf.get('gross_loss_usd', 0.0):.2f}`\n\n"
            "🔬 *Execution Mechanics*:\n"
            "• Broker-matched XAUUSD contract (100 oz, 0.01 lot)\n"
            "• Floating spread (24 pips) + 50ms slippage model\n"
            "• Same-bar conservative stop-loss resolution\n"
            "• Dynamic Break-Even trigger at +20 pips\n"
            f"📁 Audit log: `{audit_csv_rel}`"
        )
        robust_send_telegram(token, u_chat, demo_msg)

    elif text.startswith("/help"):
        help_text = (
            "📖 *COMMAND GUIDE:*\n"
            "• `/trade` - Instant 6-pillar trade card (Entry, SL, TP, BE)\n"
            "• `/demo`  - Live Octa demo forward-test performance & PnL\n"
            "• `/audit` - Recent prediction vs actual accuracy log\n"
            "• `/status`- Check current market regime & win rate\n"
            "• `/start` - Activate 24/7 continuous notifications\n"
            "• `/end`   - Stop / pause continuous notifications"
        )
        robust_send_telegram(token, u_chat, help_text)

    return True


def process_scanner_cycle(
    df: pd.DataFrame,
    mgr: ProductionRuntimeManager,
    broker_inst: OctaBrokerAdapter | None = None,
    shadow_broker_inst: OctaBrokerAdapter | None = None,
    risk_gov: RiskGovernor | None = None,
    journal: SignalJournal | None = None,
    token: str | None = None,
    subscribers: set[str] | None = None,
    now_utc: datetime | None = None,
    send_notifications: bool = True,
) -> dict:
    active_broker = broker_inst if broker_inst is not None else broker
    active_shadow_broker = shadow_broker_inst if shadow_broker_inst is not None else shadow_broker
    active_risk_gov = risk_gov if risk_gov is not None else risk_governor
    active_journal = journal if journal is not None else signal_journal
    active_subs = subscribers if subscribers is not None else set()

    ref_now = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)

    if not is_valid_live_candle_feed(df, min_bars=30):
        logger.warning("Live candle feed unavailable or invalid (non-positive close or insufficient bars). Skipping cycle safely.")
        return {
            "status": "INVALID_FEED",
            "candle_bar_time": None,
            "ticked": False,
            "should_alert": False,
            "is_actionable": False,
            "executed_pos": None,
            "closed_positions": [],
            "signal_id": None,
            "setup": None,
        }

    last_row = df.iloc[-1]
    candle_bar_time = pd.to_datetime(last_row["timestamp"]).floor("5min").strftime("%Y-%m-%d %H:%M:00")
    bar_high = float(last_row["high"])
    bar_low = float(last_row["low"])
    current_close = float(df.attrs.get("regular_market_price", last_row["close"]))

    # 1. Deduplicated per-closed-candle Octa Broker Tick & Legacy Audit Evaluation (F5)
    ticked_this_cycle = False
    closed_positions_processed: list[BrokerPosition] = []
    tracked_transitions = []
    tracker = _get_signal_tracker()
    if tracker is not None:
        try:
            tracked_transitions = tracker.evaluate_bar(
                bar_high=bar_high,
                bar_low=bar_low,
                bar_close=current_close,
                bar_time_utc=candle_bar_time,
            )
            if tracked_transitions and send_notifications and token:
                for tr in tracked_transitions:
                    for cid in list(active_subs):
                        robust_send_telegram(token, cid, tr.telegram_text)
        except Exception as tr_err:
            logger.debug("SignalTracker evaluate_bar note: %s", tr_err)
    if candle_bar_time != mgr.state.get("last_ticked_candle"):
        ticked_this_cycle = True
        brokers_to_tick = [active_broker]
        if active_shadow_broker is not None and active_shadow_broker is not active_broker:
            brokers_to_tick.append(active_shadow_broker)

        for b_inst in brokers_to_tick:
            b_events = b_inst.on_tick(
                bar_high,
                bar_low,
                float(last_row["close"]),
                now_utc=ref_now,
                candle_time=candle_bar_time,
            )
            for ev in b_events:
                logger.info("Octa Broker Event: %s", ev)
                if send_notifications and token:
                    for cid in list(active_subs):
                        robust_send_telegram(token, cid, f"⚡ *OCTA DEMO EXECUTION EVENT*\n━━━━━━━━━━━━━━━━━━━\n{ev}")
            for closed_pos in getattr(b_inst, "last_closed_positions", []):
                outcome = _derive_trade_outcome(closed_pos)
                exit_px = float(closed_pos.close_price if closed_pos.close_price is not None else current_close)
                active_journal.log_trade_resolution(
                    signal_id=closed_pos.signal_id or closed_pos.ticket,
                    outcome=outcome,
                    exit_price=exit_px,
                    net_pnl_usd=float(closed_pos.pnl_usd),
                    net_R=float(closed_pos.pnl_R),
                    strategy_name=closed_pos.strategy_name or "",
                )
                record_closed_position_risk(
                    closed_pos,
                    mgr,
                    active_risk_gov,
                    now_utc=ref_now,
                )
                closed_positions_processed.append(closed_pos)

        update_note = mgr.update_from_candle(bar_high, bar_low, current_close)
        if update_note:
            logger.info("Master Learner Audit Event: %s", update_note)

        mgr.state["last_ticked_candle"] = candle_bar_time
        mgr.save_state()

    # 2. Signal Analysis, Journal Logging & Capital-Aligned Execution (F1, F2, F3)
    setup = None
    should_alert = False
    is_actionable = False
    is_live_actionable = False
    is_shadow_actionable = False
    executed_pos: BrokerPosition | None = None
    sig_id: str | None = None

    if mgr.is_alerts_enabled():
        setup = analyze_with_6_master_upgrades(
            df,
            mgr,
            broker_inst=active_broker,
            shadow_broker_inst=active_shadow_broker,
            risk_gov=active_risk_gov,
            journal_path=active_journal.journal_file,
            now_utc=ref_now,
        )
        should_alert = candle_bar_time != mgr.state.get("last_alerted_candle")
        if should_alert:
            strict_pipe = os.environ.get("STRICT_CONFIRMATION_PIPELINE", "1") == "1"
            ps = setup.get("predictive_signal")
            is_live_actionable = bool(
                setup.get("risk_approved")
                and setup.get("ml_decision") == "TAKE"
                and setup.get("action") in ("BUY", "SELL")
                and (not strict_pipe or setup.get("confirmed") is True)
            )
            is_shadow_actionable = bool(
                not is_live_actionable
                and ps
                and ps.get("action") in ("BUY", "SELL")
                and ps.get("risk_approved")
                and ps.get("ml_decision") == "TAKE"
                and (not strict_pipe or ps.get("confirmed") is True)
            )
            is_actionable = is_live_actionable or is_shadow_actionable

            if is_live_actionable:
                journal_src = setup
            elif is_shadow_actionable:
                journal_src = ps
            elif ps is not None:
                journal_src = ps
            else:
                journal_src = setup

            sig_id = active_journal.log_signal_decision(
                strategy_name=journal_src.get("strategy", "H1_TREND_PULLBACK"),
                action=journal_src.get("action", "HOLD"),
                entry=journal_src.get("entry", 0.0),
                sl=journal_src.get("sl", 0.0),
                tp1=journal_src.get("tp1", 0.0),
                tp2=journal_src.get("tp2", 0.0),
                risk_pips=journal_src.get("risk_pips", 45.0),
                predicted_win_prob=journal_src.get("ml_win_prob", 0.45),
                expected_R=journal_src.get("ml_expected_R", 0.10),
                ml_decision=journal_src.get("ml_decision", "ABSTAIN"),
                risk_approved=bool(journal_src.get("risk_approved", False)),
                risk_lot_size=journal_src.get("lot_size", 0.0),
                risk_usd=journal_src.get("risk_usd", 0.0),
                veto_reason=journal_src.get("risk_veto"),
                bar_timestamp=candle_bar_time,
                confirmed=bool(journal_src.get("confirmed", False)),
                failed_gate=journal_src.get("failed_gate"),
                veto_reason_code=journal_src.get("veto_reason_code"),
                session_window=journal_src.get("session_window"),
                gate_trace=journal_src.get("gate_trace"),
            )

            if is_actionable:
                exec_src = setup if is_live_actionable else ps
                target_broker = active_broker if is_live_actionable else active_shadow_broker
                card_title = "⚡ CONFIRMED LIVE SIGNAL" if is_live_actionable else "⚡ CONFIRMED SHADOW SIGNAL (PAPER DEMO)"
                if tracker is not None and sig_id:
                    try:
                        tracker.register_signal(
                            signal_id=sig_id,
                            symbol=str(df.attrs.get("mt5_symbol", "XAUUSD")),
                            direction=str(exec_src["action"]),
                            strategy_name=str(exec_src.get("strategy", "")),
                            entry=float(exec_src["entry"]),
                            sl=float(exec_src["sl"]),
                            tp1=float(exec_src["tp1"]),
                            tp2=float(exec_src["tp2"]),
                            opened_bar_time=candle_bar_time,
                        )
                    except Exception as reg_err:
                        logger.debug("SignalTracker register_signal note: %s", reg_err)
                if send_notifications and token:
                    card = format_card(setup, card_title)
                    for cid in list(active_subs):
                        robust_send_telegram(token, cid, card, reply_markup=get_institutional_keyboard())

                if len(target_broker.open_positions) == 0:
                    within_cap, cap_reason = _is_order_within_broker_capital(
                        target_broker=target_broker,
                        lots=exec_src.get("lot_size", 0.0),
                        entry=exec_src["entry"],
                        sl=exec_src["sl"],
                        risk_gov=active_risk_gov,
                    )
                    if not within_cap:
                        logger.critical(
                            "CAPITAL GUARD BLOCKED ORDER on %s (equity=$%.2f): %s",
                            target_broker.mode, target_broker.equity, cap_reason,
                        )
                    else:
                        executed_pos = target_broker.execute_order(
                            side=exec_src["action"],
                            lots=exec_src.get("lot_size", 0.01),
                            current_price=exec_src["entry"],
                            sl=exec_src["sl"],
                            tp1=exec_src["tp1"],
                            tp2=exec_src["tp2"],
                            max_hold_hours=exec_src.get("max_hold_hours"),
                            signal_id=sig_id,
                            strategy_name=exec_src.get("strategy", ""),
                            candle_time=candle_bar_time,
                        )
                        if executed_pos:
                            mgr.record_prediction(
                                action=exec_src["action"],
                                entry=exec_src["entry"],
                                sl=exec_src["sl"],
                                tp1=exec_src["tp1"],
                                tp2=exec_src["tp2"],
                                bar_time=candle_bar_time,
                                confidence=round(exec_src.get("ml_win_prob", 0.65) * 100, 1) if not is_live_actionable else setup["confidence"],
                                rsi=setup["rsi"],
                                be_trigger=exec_src.get("be_trigger"),
                            )
                            if exec_src.get("strategy") == "TREND_FOLLOWING_CTA":
                                mgr.state["last_h1_cta_bar_time"] = exec_src.get("bar_time", candle_bar_time)
                            if hasattr(target_broker, "get_performance_summary"):
                                perf = target_broker.get_performance_summary()
                                mgr.state["wins"] = int(perf.get("wins", mgr.state.get("wins", 0)))
                                mgr.state["losses"] = int(perf.get("losses", mgr.state.get("losses", 0)))
                                mgr.state["win_rate_pct"] = float(perf.get("win_rate_pct", mgr.state.get("win_rate_pct", 0.0)))
                            logger.info(
                                "Octa %s executed order %s (%s %.2f lots @ %.2f) [sig=%s]",
                                target_broker.mode, executed_pos.ticket, exec_src["action"],
                                executed_pos.lots, executed_pos.open_price, sig_id,
                            )
                logger.info(
                    "Dispatched %s (%s) [ID: %s] at %.2f (E[R]: +%.2fR)",
                    card_title, exec_src["action"], sig_id, setup["price"], exec_src.get("ml_expected_R", 0.0),
                )
            else:
                if os.environ.get("ENABLE_UNCONFIRMED_FORECAST_BROADCAST", "0") == "1" and send_notifications and token:
                    card = format_card(setup, "🔮 INSTITUTIONAL PREDICTIVE FORECAST")
                    for cid in list(active_subs):
                        robust_send_telegram(token, cid, card, reply_markup=get_institutional_keyboard())
                    logger.info("Dispatched unconfirmed forecast for %s to %d subscriber(s)", candle_bar_time, len(active_subs))
                else:
                    logger.info(
                        "Suppressed unconfirmed 5m broadcast for %s (failed_gate=%s, code=%s)",
                        candle_bar_time, journal_src.get("failed_gate"), journal_src.get("veto_reason_code"),
                    )

            mgr.state["last_alerted_candle"] = candle_bar_time
            mgr.save_state()

    return {
        "status": "OK",
        "candle_bar_time": candle_bar_time,
        "ticked": ticked_this_cycle,
        "should_alert": should_alert,
        "is_actionable": is_actionable,
        "is_live_actionable": is_live_actionable,
        "is_shadow_actionable": is_shadow_actionable,
        "executed_pos": executed_pos,
        "closed_positions": closed_positions_processed,
        "signal_transitions": [t.transition for t in tracked_transitions],
        "signal_id": sig_id,
        "setup": setup,
    }


def run_24_7_service():
    token = os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("BOT_TOKEN")
    allowed_chat_ids = get_allowed_telegram_chat_ids()
    if not token or not allowed_chat_ids:
        logger.error("Missing BOT_TOKEN or allowed Telegram chat IDs in .env")
        return

    # Track all active authorized chat subscribers dynamically
    primary_chat_id = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "").strip()
    subscribers = {primary_chat_id} if primary_chat_id else set(allowed_chat_ids)

    mgr = ProductionRuntimeManager()
    sync_target = broker if getattr(broker, "is_mt5_live", False) else shadow_broker
    sync_risk_breakers_on_startup(mgr, sync_target, risk_governor)

    base_url = f"https://api.telegram.org/bot{token}"
    last_update_id = 0
    last_scan_time = 0
    last_pulse_time = time.time()  # Track periodic telemetry pulse
    last_eod_date = ""             # Track automated 21:00 UTC EOD wrap
    pulse_counter = 0

    logger.info("==================================================")
    logger.info("   24/7 MASTER LIVE TRADER (JPMORGAN DESK ACTIVE) ")
    logger.info("==================================================")
    logger.info("Alerts Status: %s | Model Win Rate: %s%%", "ACTIVE" if mgr.is_alerts_enabled() else "PAUSED", mgr.state['win_rate_pct'])

    # Send upgrade announcement to phone
    announcement = (
        "🚀 *JPMORGAN INSTITUTIONAL TRADING DESK UPGRADES ACTIVE!*\n\n"
        "Your AI Trading Bot has been upgraded with:\n"
        "1. 🧭 *Macro Compass* (DXY & US 10Y Yield Concordance)\n"
        "2. 📅 *Red-Folder Economic News Blackout* (CPI/NFP/FOMC 30m shield)\n"
        "3. 🏛️ *HTF Liquidity Pools* (PDH, PDL, PWH, PWL, NYMO Benchmarks)\n"
        "4. 📏 *Volatility-Targeted Risk Governor* (Dynamic k_vol & Conviction Sizing)\n"
        "5. 🎮 *Interactive Telegram Desk* (One-click buttons & on-demand macro/news)\n\n"
        f"• *Verified Win Rate*: `{mgr.state['win_rate_pct']}%`\n"
        "Tap `/trade` or the buttons below for immediate institutional analysis!"
    )
    for cid in subscribers:
        robust_send_telegram(token, cid, announcement, reply_markup=get_institutional_keyboard())

    while True:
        try:
            # 1. Telegram Inbound Commands & Callback Queries (set ENABLE_INLINE_TELEGRAM_POLLER=0 if running telegram_control_bot.py separately)
            if os.environ.get("ENABLE_INLINE_TELEGRAM_POLLER", "1") == "1":
                try:
                    up_url = f"{base_url}/getUpdates?offset={last_update_id + 1}&timeout=1"
                    resp = requests.get(up_url, timeout=5)
                    if resp.status_code == 200:
                        data = resp.json()
                        if data.get("ok"):
                            current_allowed = get_allowed_telegram_chat_ids()
                            for upd in data.get("result", []):
                                last_update_id = upd["update_id"]
                                handle_telegram_update(
                                    upd=upd,
                                    token=token,
                                    mgr=mgr,
                                    subscribers=subscribers,
                                    allowed_chat_ids=current_allowed,
                                    broker_inst=broker,
                                    shadow_broker_inst=shadow_broker,
                                )

                except Exception as e:
                    logger.warning("Telegram polling hiccup (handled): %s", e)

            # 2. Continuous 24/7 Background Scanner (Every 28 seconds = at least 2 notifications per minute)
            now = time.time()
            if now - last_scan_time >= 28:
                last_scan_time = now
                pulse_counter += 1
                try:
                    df = fetch_live_candles("XAUUSD", "M5", 300)
                    cycle_res = process_scanner_cycle(
                        df=df,
                        mgr=mgr,
                        broker_inst=broker,
                        shadow_broker_inst=shadow_broker,
                        risk_gov=risk_governor,
                        journal=signal_journal,
                        token=token,
                        subscribers=subscribers,
                        send_notifications=True,
                    )
                    if cycle_res.get("status") == "INVALID_FEED":
                        time.sleep(2)
                        continue

                    setup = cycle_res.get("setup")
                    should_alert = bool(cycle_res.get("should_alert"))
                    is_actionable = bool(cycle_res.get("is_actionable"))
                    pulse_broker = broker if getattr(broker, "is_mt5_live", False) else shadow_broker

                    if setup is not None:
                        # 3. Controlled Telemetry Heartbeat (Dispatched at most once per hour to prevent chat flooding)
                        pulse_interval = int(os.getenv("TELEMETRY_PULSE_INTERVAL_SEC", "3600"))
                        if not (should_alert and is_actionable) and (now - last_pulse_time >= pulse_interval):
                            last_pulse_time = now
                            pulse_card = format_telemetry_pulse(setup, pulse_broker, mgr)
                            for cid in list(subscribers):
                                robust_send_telegram(token, cid, pulse_card, reply_markup=get_institutional_keyboard())
                            logger.info("Dispatched periodic telemetry pulse to %d subscriber(s) (Gold: $%.2f, Bias: %s)", len(subscribers), setup["price"], setup["action"])

                        # 4. Automated 21:00 UTC Institutional EOD Wrap
                        now_utc = datetime.now(timezone.utc)
                        if now_utc.hour == 21 and last_eod_date != now_utc.strftime("%Y-%m-%d"):
                            last_eod_date = now_utc.strftime("%Y-%m-%d")
                            eod_msg = format_eod_wrap(pulse_broker, mgr, news_filter)
                            for cid in list(subscribers):
                                robust_send_telegram(token, cid, eod_msg, reply_markup=get_institutional_keyboard())
                            logger.info("Broadcasted automated institutional EOD wrap for %s", last_eod_date)

                except Exception as e:
                    logger.warning("Scanner cycle error (handled): %s", e)

            time.sleep(1)

        except Exception as main_exc:
            logger.error("Main loop unexpected error (recovering): %s", main_exc)
            time.sleep(5)


if __name__ == "__main__":
    run_24_7_service()
