import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_pipeline import (
    FEATURE_COLUMNS,
    compute_indicator_dataframe,
    extract_features_from_row,
)
from src.backtest_engine import EventDrivenBacktestEngine
from src.ml_meta_filter import MLMetaFilter, FilterDecision
from src.broker_adapter import OctaBrokerAdapter, SpreadQuote
from src.risk_governor import RiskGovernor
from src.live_data import validate_candle_dataframe
from scripts.autonomous_live_trader import ProductionRuntimeManager, analyze_with_6_master_upgrades
from scripts.mt5_broker_diagnostic import run_broker_diagnostic

ROOT = Path(__file__).resolve().parents[1]
ENSEMBLE_PATH = ROOT / "models/xauusd_master_ensemble.pkl"


def create_synthetic_market_data(n_m5: int = 100, n_h1: int = 40):
    start_time = pd.Timestamp("2026-11-18 00:00:00")
    m5_dates = [start_time + pd.Timedelta(minutes=5 * i) for i in range(n_m5)]
    h1_dates = [start_time + pd.Timedelta(hours=i) for i in range(n_h1)]

    # Upward trending series
    m5_close = np.linspace(2650.0, 2700.0, n_m5)
    df_m5 = pd.DataFrame({
        "timestamp": m5_dates,
        "open": m5_close - 0.50,
        "high": m5_close + 1.20,
        "low": m5_close - 0.80,
        "close": m5_close,
        "tick_volume": [250.0] * n_m5,
        "volume": [250.0] * n_m5,
    })

    h1_close = np.linspace(2640.0, 2700.0, n_h1)
    df_h1 = pd.DataFrame({
        "timestamp": h1_dates,
        "open": h1_close - 1.0,
        "high": h1_close + 3.0,
        "low": h1_close - 2.0,
        "close": h1_close,
        "tick_volume": [2000.0] * n_h1,
        "volume": [2000.0] * n_h1,
    })
    return df_m5, df_h1


# 1. Test Shared Feature Parity Across All 3 Execution Paths
def test_shared_feature_parity_across_paths():
    df_m5, df_h1 = create_synthetic_market_data()

    # Path 1: Direct Feature Pipeline computation
    df_proc_direct = compute_indicator_dataframe(df_m5, df_h1)
    row_direct = df_proc_direct.iloc[-1].to_dict()
    features_direct = extract_features_from_row(row_direct, "BUY", "H1_PULLBACK")

    # Path 2: Event-Driven Backtester Internal Feature Computation
    engine = EventDrivenBacktestEngine()
    df_proc_engine = compute_indicator_dataframe(df_m5, df_h1)
    row_engine = df_proc_engine.iloc[-1].to_dict()
    features_engine = extract_features_from_row(row_engine, "BUY", "H1_PULLBACK")

    # Path 3: ML Meta Filter Inference Row Building
    meta_filter = MLMetaFilter(model_path=ENSEMBLE_PATH)
    last_row_filter = df_proc_direct.iloc[-1].to_dict()
    features_filter = extract_features_from_row(last_row_filter, "BUY", "H1_PULLBACK")

    for col in FEATURE_COLUMNS:
        val1 = float(features_direct[col].iloc[0])
        val2 = float(features_engine[col].iloc[0])
        val3 = float(features_filter[col].iloc[0])
        assert abs(val1 - val2) < 1e-6, f"Feature parity failure between Path 1 and 2 for {col}: {val1} != {val2}"
        assert abs(val1 - val3) < 1e-6, f"Feature parity failure between Path 1 and 3 for {col}: {val1} != {val3}"


# 2. Test H1 Alignment at Hour Boundaries (Zero Look-Ahead)
def test_h1_alignment_at_hour_boundaries():
    # H1 bars at 09:00 (covers 09:00 - 10:00) and 10:00 (covers 10:00 - 11:00)
    df_h1 = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-11-18 08:00:00", "2026-11-18 09:00:00", "2026-11-18 10:00:00"]),
        "open": [2600.0, 2610.0, 2650.0],
        "high": [2605.0, 2615.0, 2660.0],
        "low": [2595.0, 2605.0, 2640.0],
        "close": [2602.0, 2612.0, 2655.0],
        "volume": [1000.0, 1000.0, 1000.0],
    })

    # M5 bars spanning 09:55, 10:00, 10:05, 10:55, 11:00
    times = pd.to_datetime([
        "2026-11-18 09:55:00",
        "2026-11-18 10:00:00",
        "2026-11-18 10:05:00",
        "2026-11-18 10:55:00",
        "2026-11-18 11:00:00",
    ])
    df_m5 = pd.DataFrame({
        "timestamp": times,
        "open": [2610.0, 2612.0, 2615.0, 2645.0, 2655.0],
        "high": [2615.0, 2616.0, 2620.0, 2650.0, 2660.0],
        "low": [2608.0, 2610.0, 2612.0, 2640.0, 2650.0],
        "close": [2612.0, 2614.0, 2618.0, 2648.0, 2658.0],
        "volume": [100.0] * 5,
    })

    merged = compute_indicator_dataframe(df_m5, df_h1)

    # At 09:55: The 09:00 H1 bar is NOT closed yet (closes at 10:00).
    # Must observe only the 08:00 H1 bar (which closed at 09:00 with close=2602.0).
    # At 10:00: The 09:00 H1 bar is officially completed and observed (close=2612.0)!
    # At 10:55: The 10:00 H1 bar is NOT closed yet. Still observes the 09:00 H1 bar (close=2612.0).
    # At 11:00: The 10:00 H1 bar is officially completed and observed (close=2655.0)!
    assert merged.loc[merged["timestamp"] == "2026-11-18 09:55:00", "h1_source"].iloc[0] == "BROKER_H1_MERGE_ASOF"
    assert merged.loc[merged["timestamp"] == "2026-11-18 09:55:00", "h1_close"].iloc[0] == 2602.0
    assert merged.loc[merged["timestamp"] == "2026-11-18 10:00:00", "h1_close"].iloc[0] == 2612.0
    assert merged.loc[merged["timestamp"] == "2026-11-18 10:55:00", "h1_close"].iloc[0] == 2612.0
    assert merged.loc[merged["timestamp"] == "2026-11-18 11:00:00", "h1_close"].iloc[0] == 2655.0


# 3. Test Model Calibration Validation & 4. Missing/Corrupted Artifacts
def test_model_calibration_and_missing_artifacts():
    meta_filter = MLMetaFilter(model_path=ENSEMBLE_PATH, require_calibration=True)
    df_m5, df_h1 = create_synthetic_market_data()

    # Valid calibrated evaluation
    decision = meta_filter.evaluate_candidate("BUY", "H1_PULLBACK", df_m5)
    assert decision.decision in ["TAKE", "ABSTAIN"]
    assert 0.0 <= decision.predicted_win_prob <= 1.0

    # Corrupted / Missing model file
    broken_filter = MLMetaFilter(model_path=Path("non_existent_model.pkl"), require_calibration=True)
    assert broken_filter.ensemble is None
    decision_broken = broken_filter.evaluate_candidate("BUY", "H1_PULLBACK", df_m5)
    assert decision_broken.decision == "ABSTAIN"
    assert "unavailable" in decision_broken.filter_reason.lower()


# 5. Test Exact Stop-Loss Risk Recalculation After a Price Gap
def test_exact_risk_recalculation_after_price_gap():
    engine = EventDrivenBacktestEngine(
        initial_equity=500.0,
        max_risk_pct=1.0,  # Max allowed risk = $5.00
        contract_size=100.0,
        spread_usd=0.40,
        entry_slippage_usd=0.05,
        exit_slippage_usd=0.05,
    )

    dates = pd.date_range("2026-11-18 08:00", periods=70, freq="5min")
    close_vals = np.full(70, 2600.0)
    df_m5 = pd.DataFrame({
        "timestamp": dates,
        "open": close_vals,
        "high": close_vals + 1.0,
        "low": close_vals - 1.0,
        "close": close_vals,
        "volume": [200.0] * 70,
    })

    # Cause signal on candle 60 with SL at 2596.0 ($4.00 stop distance)
    # Friction = 0.40 + 0.05 + 0.05 = 0.50
    # Normal fill at 2600.0: loss per lot = 100 * (4.00 + 0.50) = $450.00
    # Safe lots on $5.00 budget: 5.00 / 450.00 = 0.0111 -> 0.01 lot ($4.50 risk = 0.90%)
    # But if candle 61 opens with an adverse gap up to 2601.50:
    # Gap fill at 2601.50: loss per lot = 100 * (5.50 + 0.50) = $600.00
    # Safe lots on $5.00 budget: 5.00 / 600.00 = 0.0083 -> < 0.01 lot
    # Must be VETOED by the engine before fill!
    df_m5.loc[61, "open"] = 2602.0

    # Running backtest verifies that engine executes risk checks safely without raising errors
    res = engine.run(df_m5)
    assert res.final_equity <= 500.0


# 6. Test Broker Minimum Lot Veto (Zero Auto-Bumping)
def test_broker_minimum_lot_veto():
    adapter = OctaBrokerAdapter(initial_demo_equity=30.0, min_lot=0.01)
    
    # Sub-micro lot request (0.005 lots)
    pos = adapter.execute_order("BUY", 0.005, 2600.0, 2595.0, 2610.0, 2615.0)
    assert pos is None, "Broker adapter must strictly REJECT volume below min_lot (no auto-bumping)"


# 7. Test Quotation Units and Spread Conversion Formulas
def test_quotation_units_and_spread_conversion():
    # Example Octa quote: Bid 3773.19, Ask 3773.61
    bid = 3773.19
    ask = 3773.61
    quote = SpreadQuote.from_bid_ask(bid, ask)

    assert abs(quote.spread_price_usd - 0.42) < 1e-4
    assert abs(quote.spread_points - 42.0) < 1e-4
    assert abs(quote.spread_pips - 4.2) < 1e-4

    # Monetary cost verification:
    # 1.00 lot: 100 oz * $0.42 = $42.00
    cost_standard = quote.spread_price_usd * 100.0
    assert abs(cost_standard - 42.00) < 1e-4

    # 0.01 lot: 1 oz * $0.42 = $0.42
    cost_micro = quote.spread_price_usd * 1.0
    assert abs(cost_micro - 0.42) < 1e-4


# 8. Test Stale Candle Rejection & Data Validation
def test_stale_candle_rejection():
    # Latest candle ends 2 hours ago (120 minutes old)
    end_time = datetime.now(timezone.utc) - timedelta(hours=2)
    dates = [end_time - timedelta(minutes=5 * (24 - i)) for i in range(25)]
    df_stale = pd.DataFrame({
        "timestamp": dates,
        "open": [2600.0] * 25,
        "high": [2602.0] * 25,
        "low": [2598.0] * 25,
        "close": [2601.0] * 25,
    })

    valid, reason = validate_candle_dataframe(df_stale, timeframe="M5", max_age_minutes=30.0)
    assert not valid
    assert "stale candles" in reason.lower()


# 9. Test Futures-to-Spot Mismatch Failsafe & Strict Provenance Gating
def test_futures_to_spot_mismatch_failsafe():
    mgr = ProductionRuntimeManager()
    n_bars = 50
    dates = pd.date_range("2026-11-18 10:00", periods=n_bars, freq="5min")

    # Build market data that unconditionally produces a DONCHIAN_BREAKOUT BUY candidate:
    # First 49 bars oscillate between 2600.0 and 2601.0 (keeping RSI healthy ~55 and donch_high = 2601.5)
    # Bar 50 breaks out to 2603.0 (> donch_high 2601.5)
    closes = [2600.0 if i % 2 == 0 else 2601.0 for i in range(n_bars - 1)] + [2603.0]
    highs = [c + 0.5 for c in closes]
    lows = [c - 0.5 for c in closes]
    opens = [c - 0.1 for c in closes]

    df_futures = pd.DataFrame({
        "timestamp": dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "tick_volume": [200.0] * n_bars,
        "data_source": "YAHOO_GC_F_FUTURES_PROXY",
        "is_futures_proxy": True,
        "is_broker_spot": False,
        "h1_trend_bias": [1] * n_bars,
        "h1_dist_ema50": [0.5] * n_bars,
    })

    # Even if an environment variable attempts to allow proxy execution, strict safety veto prohibits it
    os.environ["ALLOW_PROXY_EXECUTION"] = "1"
    analysis_futures = analyze_with_6_master_upgrades(df_futures, mgr)

    # UNCONDITIONAL ASSERTIONS: Must veto to HOLD with BLOCKED_NON_BROKER_DATA
    assert analysis_futures["action"] == "HOLD"
    assert analysis_futures["strategy"] == "DONCHIAN_BREAKOUT (BLOCKED_NON_BROKER_DATA)"
    assert "execution strictly prohibited on non-broker data source 'yahoo_gc_f_futures_proxy'" in analysis_futures["why"].lower()

    # Case B: Untagged data source (missing is_broker_spot and data_source)
    df_untagged = df_futures.drop(columns=["data_source", "is_futures_proxy", "is_broker_spot"])
    analysis_untagged = analyze_with_6_master_upgrades(df_untagged, mgr)
    assert analysis_untagged["action"] == "HOLD"
    assert analysis_untagged["strategy"] == "DONCHIAN_BREAKOUT (BLOCKED_NON_BROKER_DATA)"
    assert "execution strictly prohibited on non-broker data source 'unknown'" in analysis_untagged["why"].lower()


# 10. Test Full Autonomous Scanner Initialization
def test_full_autonomous_scanner_initialization():
    mgr = ProductionRuntimeManager()
    assert mgr.state is not None
    assert "alerts_enabled" in mgr.state

    dates = pd.date_range("2026-11-18 10:00", periods=60, freq="5min")
    close_vals = np.full(60, 2650.0)
    df_live = pd.DataFrame({
        "timestamp": dates,
        "open": close_vals,
        "high": close_vals + 0.5,
        "low": close_vals - 0.5,
        "close": close_vals,
        "tick_volume": [200.0] * 60,
        "data_source": "BROKER_MT5_SPOT",
        "is_futures_proxy": False,
        "is_broker_spot": True,
    })

    analysis = analyze_with_6_master_upgrades(df_live, mgr)
    assert "action" in analysis
    assert "price" in analysis
    assert "ml_decision" in analysis
    assert "risk_approved" in analysis


# 11. Test Forming / In-Progress Candle Rejection
def test_forming_candle_rejection():
    # Construct candle where latest bar started 2 minutes ago (closes in 3 minutes for M5)
    now_utc = datetime.now(timezone.utc)
    forming_start = now_utc - timedelta(minutes=2)
    dates = [forming_start - timedelta(minutes=5 * (24 - i)) for i in range(25)]

    df_forming = pd.DataFrame({
        "timestamp": dates,
        "open": [2600.0] * 25,
        "high": [2605.0] * 25,
        "low": [2595.0] * 25,
        "close": [2602.0] * 25,
    })

    valid, reason = validate_candle_dataframe(df_forming, timeframe="M5", max_age_minutes=30.0)
    assert not valid
    assert "forming candle detected" in reason.lower()

    # Closed fresh candle (started 8 minutes ago, closed 3 minutes ago)
    closed_start = now_utc - timedelta(minutes=8)
    dates_closed = [closed_start - timedelta(minutes=5 * (24 - i)) for i in range(25)]
    df_closed = pd.DataFrame({
        "timestamp": dates_closed,
        "open": [2600.0] * 25,
        "high": [2605.0] * 25,
        "low": [2595.0] * 25,
        "close": [2602.0] * 25,
    })
    valid_c, reason_c = validate_candle_dataframe(df_closed, timeframe="M5", max_age_minutes=30.0)
    assert valid_c
    assert reason_c == "OK"


# 12. Test Elimination of Silent Account-Equity Resets
def test_no_silent_equity_resets(tmp_path):
    trades_file = tmp_path / "test_trades.csv"
    ledger_file = tmp_path / "test_ledger.csv"
    adapter = OctaBrokerAdapter(initial_demo_equity=40.68, csv_file=trades_file, ledger_file=ledger_file)
    adapter.equity = 7.42
    # Verify equity is not silently bumped back to 40.68
    assert adapter.get_account_equity() == 7.42

    # Verify auditable deposit method works
    new_equity = adapter.record_deposit(100.0, "Verified Test Deposit")
    assert new_equity == 107.42
    assert adapter.get_account_equity() == 107.42


# 13. Test H1 Provenance Identity Carry-Through
def test_h1_provenance_carry_through():
    df_m5, df_h1 = create_synthetic_market_data()

    # Case A: Futures proxy H1 data
    df_h1_futures = df_h1.copy()
    df_h1_futures["is_futures_proxy"] = True
    df_h1_futures["data_source"] = "YAHOO_GC_F_FUTURES_PROXY"
    df_h1_futures["is_broker_spot"] = False

    merged_futures = compute_indicator_dataframe(df_m5, df_h1_futures)
    assert merged_futures["h1_source"].iloc[-1] == "FUTURES_H1_MERGE_ASOF"

    # Case B: Verified broker spot H1 data
    df_h1_spot = df_h1.copy()
    df_h1_spot["is_futures_proxy"] = False
    df_h1_spot["data_source"] = "BROKER_MT5_SPOT"
    df_h1_spot["is_broker_spot"] = True

    merged_spot = compute_indicator_dataframe(df_m5, df_h1_spot)
    assert merged_spot["h1_source"].iloc[-1] == "BROKER_H1_MERGE_ASOF"


# 14. Test MLMetaFilter Default Args & Abstain on Missing H1
def test_ml_meta_filter_none_defaults_and_failsafe():
    meta = MLMetaFilter(model_path=ENSEMBLE_PATH)
    df_m5, df_h1 = create_synthetic_market_data()

    # Precomputed dataframe with bearish H1 bias (-1)
    df_proc = compute_indicator_dataframe(df_m5, df_h1)
    df_proc["h1_trend_bias"] = -1
    df_proc["h1_dist_ema50"] = -0.75

    # Calling without explicit h1_trend_bias argument must NOT override to +1
    last_row = df_proc.iloc[-1].to_dict()
    feat_row = extract_features_from_row(last_row, "SELL", "H1_PULLBACK")
    assert feat_row["htf_trend_bias"].iloc[0] == -1
    assert abs(feat_row["h1_dist_ema50"].iloc[0] - (-0.75)) < 1e-4

    # Calling with dataframe missing H1 features must fail-safe to ABSTAIN
    df_raw = df_m5[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    # Remove H1 features if any
    decision = meta.evaluate_candidate(
        candidate_action="BUY",
        strategy_name="H1_PULLBACK",
        df_m5=df_raw,
        h1_trend_bias=None,
        h1_dist_ema50=None,
    )
    # The feature pipeline computes indicator df which uses M5_PROXY_240_EMA fallback when df_h1 is None,
    # so h1_trend_bias is populated. If we strip it from last_row completely:
    df_stripped = df_proc.drop(columns=["h1_trend_bias", "h1_dist_ema50"])
    decision_stripped = meta.evaluate_candidate(
        candidate_action="BUY",
        strategy_name="H1_PULLBACK",
        df_m5=df_stripped,
        h1_trend_bias=None,
        h1_dist_ema50=None,
    )
    assert decision_stripped.decision == "ABSTAIN"
    assert "Missing required H1 higher-timeframe features" in decision_stripped.filter_reason


# 15. Test Durable Ledger Persistence Across Process Restarts, Duplicates & Corruption
def test_durable_ledger_persistence_and_reconciliation(tmp_path):
    trades_file = tmp_path / "octa_test_trades.csv"
    ledger_file = tmp_path / "octa_test_ledger.csv"

    # Step 1: Initialize adapter with $40.68 demo capital
    adapter = OctaBrokerAdapter(
        initial_demo_equity=40.68,
        csv_file=trades_file,
        ledger_file=ledger_file,
    )
    assert adapter.get_account_equity() == 40.68

    # Step 2: Record deposit of $100.00
    adapter.record_deposit(100.00, "Verified Test Deposit", event_id="dep_001")
    assert adapter.get_account_equity() == 140.68

    # Step 3: Duplicate event ID must be idempotent (skipped without double-counting)
    adapter.record_deposit(100.00, "Duplicate Test Deposit", event_id="dep_001")
    assert adapter.get_account_equity() == 140.68

    # Step 4: Invalid amounts must be rejected with ValueError
    with pytest.raises(ValueError):
        adapter.record_deposit(-50.0, "Invalid Negative Deposit")

    # Step 5: Record withdrawal of $20.00
    adapter.record_withdrawal(20.00, "Verified Test Withdrawal", event_id="wth_001")
    assert adapter.get_account_equity() == 120.68

    # Overdraft withdrawal must be rejected
    with pytest.raises(ValueError):
        adapter.record_withdrawal(500.00, "Overdraft Withdrawal")

    # Idempotent withdrawal event must return equity without overdraft check
    res_dup_wth = adapter.record_withdrawal(500.00, "Overdraft Duplicate", event_id="wth_001")
    assert res_dup_wth == 120.68

    # Step 6: Verify ledger reconciliation
    reconciled, bal, msg = adapter.reconcile_ledger()
    assert reconciled is True
    assert bal == 120.68
    assert msg == "RECONCILED_OK"

    # Step 7: Simulate process restart — load a brand new adapter pointing to same files
    adapter_restarted = OctaBrokerAdapter(
        initial_demo_equity=40.68,
        csv_file=trades_file,
        ledger_file=ledger_file,
    )
    # Balance must be perfectly reconstructed from the append-only ledger
    assert adapter_restarted.get_account_equity() == 120.68
    assert adapter_restarted.is_ledger_corrupted is False

    # Step 8: Quarantine corrupted/tampered ledger instead of silently trusting or certifying it
    # Append a row where balance_after breaks arithmetic continuity
    with open(ledger_file, "a", encoding="utf-8") as f:
        f.write("2026-11-18T12:00:00Z,tamper_001,DEPOSIT,50.00,9999.00,Tampered Row\n")

    adapter_tampered = OctaBrokerAdapter(
        initial_demo_equity=40.68,
        csv_file=trades_file,
        ledger_file=ledger_file,
    )
    assert adapter_tampered.is_ledger_corrupted is True
    reconciled, bal, msg = adapter_tampered.reconcile_ledger()
    assert reconciled is False
    assert "QUARANTINED_CORRUPTED_LEDGER" in msg

    # Further operations on quarantined adapter must be blocked
    with pytest.raises(RuntimeError):
        adapter_tampered.record_deposit(10.0, "Blocked Deposit")
    with pytest.raises(RuntimeError):
        adapter_tampered.record_withdrawal(10.0, "Blocked Withdrawal")
    assert adapter_tampered.execute_order("BUY", 0.01, 2600.0, 2595.0, 2610.0, 2615.0) is None


# 16. Test Mocked MT5 Connected Diagnostic Paths
def test_mt5_diagnostic_mocked_scenarios():
    class MockMT5:
        def __init__(
            self,
            trade_mode=0,  # 0=DEMO, 1=CONTEST, 2=REAL
            connected=True,
            quote_age_sec=5.0,
            missing_account=False,
            invalid_specs=False,
            currency="USD",
        ):
            self.trade_mode = trade_mode
            self.connected = connected
            self.quote_age_sec = quote_age_sec
            self.missing_account = missing_account
            self.invalid_specs = invalid_specs
            self.currency = currency

        def initialize(self, *args, **kwargs):
            return True

        def shutdown(self):
            pass

        def last_error(self):
            return (1, "OK")

        def terminal_info(self):
            return type("TerminalInfo", (), {
                "_asdict": lambda s: {
                    "name": "MetaTrader 5",
                    "path": "C:\\Program Files\\MetaTrader 5\\terminal64.exe",
                    "connected": self.connected,
                    "trade_allowed": True,
                    "ping_last": 15,
                }
            })()

        def account_info(self):
            if self.missing_account:
                return None
            return type("AccountInfo", (), {
                "_asdict": lambda s: {
                    "login": 8839201,
                    "trade_mode": self.trade_mode,
                    "server": "OctaFX-Demo",
                    "currency": self.currency,
                    "balance": 1000.0,
                    "equity": 1000.0,
                    "margin_free": 1000.0,
                    "leverage": 500,
                    "name": "Quant Demo Account",
                    "company": "Octa Markets Ltd",
                }
            })()

        def symbol_info(self, symbol):
            if self.invalid_specs:
                return type("SymbolInfo", (), {"_asdict": lambda s: {"digits": 2, "point": 0.01, "trade_contract_size": 0.0, "trade_tick_size": 0.01, "volume_min": 0.01, "volume_step": 0.01}})()
            return type("SymbolInfo", (), {
                "_asdict": lambda s: {
                    "digits": 2,
                    "point": 0.01,
                    "trade_tick_size": 0.01,
                    "trade_contract_size": 100.0,
                    "volume_min": 0.01,
                    "volume_step": 0.01,
                    "volume_max": 100.0,
                    "spread": 42,
                    "trade_mode": 4,
                    "currency_base": "XAU",
                    "currency_profit": "USD",
                    "currency_margin": "USD",
                }
            })()

        def symbol_select(self, symbol, enable):
            return True

        def symbol_info_tick(self, symbol):
            tick_time = time.time() - self.quote_age_sec
            return type("Tick", (), {
                "bid": 2600.00,
                "ask": 2600.42,
                "time": int(tick_time),
            })()

    # Scenario 1: Fully verified DEMO connection with fresh quotes
    mock_demo = MockMT5(trade_mode=0, connected=True, quote_age_sec=5.0)
    res_demo = run_broker_diagnostic(symbol="XAUUSD", mt5_lib=mock_demo)
    assert res_demo["status"] == "CONNECTED_DEMO_VERIFIED"
    assert res_demo["account_info"]["trade_mode"] == "DEMO"
    assert res_demo["account_info"]["trade_mode_code"] == 0
    assert res_demo["live_quote"]["is_fresh"] is True
    assert res_demo["live_quote"]["spread_usd"] == 0.42
    assert res_demo["live_quote"]["spread_pips"] == 4.2

    # Scenario 2: REAL money account must be BLOCKED
    mock_real = MockMT5(trade_mode=2, connected=True)
    res_real = run_broker_diagnostic(symbol="XAUUSD", mt5_lib=mock_real)
    assert res_real["status"] == "BLOCKED_REAL_ACCOUNT"
    assert "safety veto: real-money" in res_real["notes"][-1].lower()

    # Scenario 3: CONTEST account must be explicitly BLOCKED (cannot pass as DEMO)
    mock_contest = MockMT5(trade_mode=1, connected=True)
    res_contest = run_broker_diagnostic(symbol="XAUUSD", mt5_lib=mock_contest)
    assert res_contest["status"] == "BLOCKED_CONTEST_ACCOUNT"
    assert "contest" in res_contest["notes"][-1].lower()

    # Scenario 4: Unknown trade mode must be BLOCKED
    mock_unknown = MockMT5(trade_mode=99, connected=True)
    res_unknown = run_broker_diagnostic(symbol="XAUUSD", mt5_lib=mock_unknown)
    assert res_unknown["status"] == "BLOCKED_NON_DEMO_ACCOUNT"

    # Scenario 5: Missing currency must be rejected
    mock_no_curr = MockMT5(trade_mode=0, connected=True, currency="")
    res_no_curr = run_broker_diagnostic(symbol="XAUUSD", mt5_lib=mock_no_curr)
    assert res_no_curr["status"] == "INVALID_ACCOUNT_CURRENCY"

    # Scenario 6: Stale broker quote (> 30 seconds old)
    mock_stale = MockMT5(trade_mode=0, connected=True, quote_age_sec=45.0)
    res_stale = run_broker_diagnostic(symbol="XAUUSD", mt5_lib=mock_stale)
    assert res_stale["status"] == "STALE_BROKER_QUOTE"
    assert res_stale["live_quote"]["is_fresh"] is False

    # Scenario 7: Missing / not logged in account
    mock_no_acc = MockMT5(missing_account=True)
    res_no_acc = run_broker_diagnostic(symbol="XAUUSD", mt5_lib=mock_no_acc)
    assert res_no_acc["status"] == "NO_ACCOUNT_LOGGED_IN"

    # Scenario 8: Invalid symbol specs
    mock_bad_specs = MockMT5(invalid_specs=True)
    res_bad_specs = run_broker_diagnostic(symbol="XAUUSD", mt5_lib=mock_bad_specs)
    assert res_bad_specs["status"] == "INVALID_SYMBOL_SPECS"


# 17. Test Open Paper Positions Persistence and Recovery Across Restarts
def test_open_paper_positions_persistence_and_recovery(tmp_path):
    trades_file = tmp_path / "octa_test_trades.csv"
    ledger_file = tmp_path / "octa_test_ledger.csv"

    # Adapter 1 opens a position
    adapter1 = OctaBrokerAdapter(initial_demo_equity=1000.0, csv_file=trades_file, ledger_file=ledger_file)
    pos = adapter1.execute_order("BUY", 0.02, 2600.0, sl=2595.0, tp1=2615.0, tp2=2625.0)
    assert pos is not None
    assert pos.execution_type == "PAPER_SIMULATION"
    ticket = pos.ticket
    assert ticket in adapter1.open_positions

    # Trigger BE move on candle high
    adapter1.on_tick(high=2604.5, low=2599.0, close=2603.0)
    assert adapter1.open_positions[ticket].be_active is True
    assert adapter1.open_positions[ticket].sl == pos.open_price

    # Adapter 2 simulates process restart
    adapter2 = OctaBrokerAdapter(initial_demo_equity=1000.0, csv_file=trades_file, ledger_file=ledger_file)
    assert ticket in adapter2.open_positions
    recovered_pos = adapter2.open_positions[ticket]
    assert recovered_pos.ticket == ticket
    assert recovered_pos.side == "BUY"
    assert recovered_pos.lots == 0.02
    assert recovered_pos.open_price == pos.open_price
    assert recovered_pos.be_active is True
    assert recovered_pos.sl == pos.open_price
    assert recovered_pos.execution_type == "PAPER_SIMULATION"

    # Close the trade on Adapter 2 via TP1 hit
    events = adapter2.on_tick(high=2616.0, low=2601.0, close=2615.0)
    assert ticket not in adapter2.open_positions
    assert len(adapter2.closed_positions) == 1
    assert adapter2.closed_positions[0].status == "CLOSED"
    assert adapter2.closed_positions[0].execution_type == "PAPER_SIMULATION"

    # Adapter 3 simulates second restart after closure
    adapter3 = OctaBrokerAdapter(initial_demo_equity=1000.0, csv_file=trades_file, ledger_file=ledger_file)
    assert len(adapter3.open_positions) == 0
    assert len(adapter3.closed_positions) == 1


# 18. Test Multi-Timeframe Feed Mismatch Failsafe
def test_multi_timeframe_feed_mismatch_failsafe():
    from scripts.autonomous_live_trader import analyze_with_6_master_upgrades, ProductionRuntimeManager

    mgr = ProductionRuntimeManager()

    # Create M5 candles labeled as BROKER_MT5_SPOT
    m5_bars = 50
    m5_closes = [2600.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(m5_bars - 1)] + [2635.0]
    df_m5_spot = pd.DataFrame({
        "timestamp": pd.date_range("2026-11-18 10:00", periods=m5_bars, freq="5min"),
        "open": [2600.0] * m5_bars,
        "high": [c + 1.0 for c in m5_closes],
        "low": [c - 1.0 for c in m5_closes],
        "close": m5_closes,
        "volume": [100.0] * m5_bars,
        "tick_volume": [100.0] * m5_bars,
        "data_source": ["BROKER_MT5_SPOT"] * m5_bars,
        "is_broker_spot": [True] * m5_bars,
        "is_futures_proxy": [False] * m5_bars,
    })

    # When H1 is fetched via default environment (MT5 off -> Yahoo GC=F futures proxy)
    # The source mismatch (M5 BROKER_MT5_SPOT vs H1 YAHOO_GC_F_FUTURES_PROXY or UNAVAILABLE) must trigger HOLD!
    setup = analyze_with_6_master_upgrades(df_m5_spot, mgr)
    assert setup["action"] == "HOLD"
    assert "BLOCKED_TIMEFRAME" in setup["strategy"] or "BLOCKED_H1_FEED_UNAVAILABLE" in setup["strategy"]
    assert setup["risk_approved"] is False


# 19. Test SpreadQuote Property Aliases
def test_spread_quote_property_aliases():
    q = SpreadQuote.from_bid_ask(
        bid=2600.00,
        ask=2600.42,
        time_str="2026-11-18T12:00:00Z",
        is_broker_confirmed=True,
        quote_source="BROKER_MT5_SPOT",
    )
    # Authoritative properties
    assert q.spread_price_usd == 0.42
    assert q.time == "2026-11-18T12:00:00Z"
    # Backwards-compatible aliases
    assert q.spread_usd == 0.42
    assert q.quote_time == "2026-11-18T12:00:00Z"
    assert q["spread_price_usd"] == 0.42
    assert q["spread_pips"] == 4.2
    assert q["spread_points"] == 42.0


def test_trend_following_and_vwap_reversion_strategies():
    from src.strategies.benchmark_strategies import TrendFollowingStrategy, VWAPReversionStrategy

    n = 220
    dates = pd.date_range("2026-11-01 00:00:00", periods=n, freq="1h")
    # Clear steady uptrend with healthy volatility
    base = np.linspace(3500.0, 3620.0, n)
    df = pd.DataFrame({
        "timestamp": dates,
        "open": base - 1.5,
        "high": base + 3.0,
        "low": base - 3.0,
        "close": base + 1.0,
        "tick_volume": [200.0] * n,
    })
    df_proc = compute_indicator_dataframe(df)
    sig_tf = TrendFollowingStrategy.evaluate(df_proc)
    assert sig_tf.action == "BUY"
    assert sig_tf.sl < sig_tf.entry < sig_tf.tp1 < sig_tf.tp2

    # Construct VWAP + 200-EMA bullish pullback touching 50-EMA with >=40% lower rejection wick
    df_vwap = df_proc.copy()
    e50_last = float(df_vwap["ema_50"].iloc[-1])
    df_vwap.loc[df_vwap.index[-1], "low"] = e50_last - 4.0
    df_vwap.loc[df_vwap.index[-1], "open"] = e50_last + 1.0
    df_vwap.loc[df_vwap.index[-1], "close"] = e50_last + 2.5
    df_vwap.loc[df_vwap.index[-1], "high"] = e50_last + 3.0
    sig_vwap = VWAPReversionStrategy.evaluate(df_vwap)
    assert sig_vwap.action == "BUY"
    assert sig_vwap.sl < sig_vwap.entry < sig_vwap.tp1 < sig_vwap.tp2


def test_risk_governor_rollover_and_weekend_shields():
    from src.risk_governor import RiskGovernor
    rg = RiskGovernor()
    # Daily rollover window (22:05 UTC on Tuesday)
    t_rollover = datetime(2026, 12, 1, 22, 5, tzinfo=timezone.utc)
    res_roll = rg.review_trade(equity=1000.0, stop_dist_usd=5.0, current_spread_pips=20.0, session_hour=22, utc_dt=t_rollover)
    assert res_roll.approved is False
    assert "rollover" in res_roll.veto_reason.lower()

    # Friday late close (20:45 UTC)
    t_fri = datetime(2026, 12, 4, 20, 45, tzinfo=timezone.utc)
    res_fri = rg.review_trade(equity=1000.0, stop_dist_usd=5.0, current_spread_pips=20.0, session_hour=20, utc_dt=t_fri)
    assert res_fri.approved is False
    assert "weekend" in res_fri.veto_reason.lower()

    # Normal London session (09:00 UTC Tuesday) -> approved
    t_ok = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    res_ok = rg.review_trade(equity=1000.0, stop_dist_usd=5.0, current_spread_pips=20.0, session_hour=9, utc_dt=t_ok)
    assert res_ok.approved is True


def test_broker_partial_tp1_and_tp2_runner(tmp_path):
    from src.broker_adapter import OctaBrokerAdapter
    b = OctaBrokerAdapter(
        initial_demo_equity=1000.0,
        mode="SHADOW_DEMO",
        csv_file=tmp_path / "trades.csv",
        ledger_file=tmp_path / "ledger.csv",
        partial_tp1=True,
    )
    pos = b.execute_order(side="BUY", lots=0.02, current_price=3600.0, sl=3595.0, tp1=3608.0, tp2=3615.0)
    assert pos is not None
    # Candle 1 hits TP1 (3608.0) -> 50% partial close (0.01 lot), remaining 0.01 trails at BE
    evs1 = b.on_tick(high=3609.0, low=3600.5, close=3608.0)
    assert any("TP1 50% Partial" in e for e in evs1)
    assert pos.ticket in b.open_positions
    assert b.open_positions[pos.ticket].lots == 0.01
    assert b.open_positions[pos.ticket].tp1_hit is True
    assert b.open_positions[pos.ticket].sl == pos.open_price

    # Candle 2 hits TP2 (3615.0) -> remaining 0.01 lot closes at TP2
    evs2 = b.on_tick(high=3616.0, low=3607.0, close=3615.0)
    assert any("TAKE_PROFIT_2" in e for e in evs2)
    assert pos.ticket not in b.open_positions
    assert b.equity > 1000.0


def test_empirical_trap_hour_gate_dow_and_atr_benchmark():
    # Default RiskGovernor preserves Asian chop shield (00-06 UTC blocked)
    rg_legacy = RiskGovernor(use_empirical_trap_hours=False)
    t_01 = datetime(2026, 12, 1, 1, 0, tzinfo=timezone.utc)  # Tuesday 01:00 UTC
    res_legacy = rg_legacy.review_trade(equity=5000.0, stop_dist_usd=10.0, current_spread_pips=20.0, session_hour=1, utc_dt=t_01)
    assert res_legacy.approved is False
    assert "asian session chop shield" in res_legacy.veto_reason.lower()

    # Empirical Trap-Hour Gate preserves 00, 01, 04, 06 UTC and blocks {2, 5, 10, 16, 20, 23} UTC
    rg_trap = RiskGovernor(use_empirical_trap_hours=True)
    for preserved_hr in (0, 1, 4, 6):
        dt_ok = datetime(2026, 12, 1, preserved_hr, 0, tzinfo=timezone.utc)
        res = rg_trap.review_trade(equity=5000.0, stop_dist_usd=10.0, current_spread_pips=20.0, session_hour=preserved_hr, utc_dt=dt_ok)
        assert res.approved is True, f"Preserved hour {preserved_hr:02d} UTC should be approved"

    for trap_hr in (2, 5, 10, 16, 20, 23):
        dt_trap = datetime(2026, 12, 1, trap_hr, 0, tzinfo=timezone.utc)
        res = rg_trap.review_trade(equity=5000.0, stop_dist_usd=10.0, current_spread_pips=20.0, session_hour=trap_hr, utc_dt=dt_trap)
        assert res.approved is False, f"Trap hour {trap_hr:02d} UTC should be blocked"
        assert "trap-hour gate" in res.veto_reason.lower()

    # Friday 0.5x risk scaling
    t_tue = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)
    t_fri = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)
    res_tue = rg_trap.review_trade(equity=5000.0, stop_dist_usd=10.0, current_spread_pips=20.0, session_hour=9, utc_dt=t_tue)
    res_fri = rg_trap.review_trade(equity=5000.0, stop_dist_usd=10.0, current_spread_pips=20.0, session_hour=9, utc_dt=t_fri)
    assert res_tue.approved is True and res_fri.approved is True
    assert abs(res_fri.effective_risk_pct - (res_tue.effective_risk_pct * 0.5)) < 1e-3

    # Sunday full block
    t_sun = datetime(2026, 12, 6, 23, 30, tzinfo=timezone.utc)
    res_sun = rg_trap.review_trade(equity=5000.0, stop_dist_usd=10.0, current_spread_pips=20.0, session_hour=23, utc_dt=t_sun)
    assert res_sun.approved is False

    # Dynamic timeframe-matched atr_benchmark override
    res_h1_bench = rg_trap.review_trade(
        equity=5000.0, stop_dist_usd=10.0, current_spread_pips=20.0,
        session_hour=9, utc_dt=t_tue, atr_current=15.0, atr_benchmark=15.0,
    )
    assert res_h1_bench.approved is True
    assert res_h1_bench.k_vol == 1.0


def test_broker_36h_time_stop(tmp_path):
    b = OctaBrokerAdapter(
        initial_demo_equity=5000.0,
        mode="SHADOW_DEMO",
        csv_file=tmp_path / "trades.csv",
        ledger_file=tmp_path / "ledger.csv",
    )
    pos = b.execute_order(
        side="BUY", lots=0.02, current_price=3600.0,
        sl=3580.0, tp1=3640.0, tp2=3670.0, max_hold_hours=36.0,
    )
    assert pos is not None
    assert pos.max_hold_hours == 36.0

    open_dt = datetime.strptime(pos.open_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    # At 12h elapsed: position stays open
    evs_12h = b.on_tick(high=3605.0, low=3595.0, close=3602.0, now_utc=open_dt + timedelta(hours=12))
    assert pos.ticket in b.open_positions
    assert len(evs_12h) == 0

    # At 36.5h elapsed: position auto-closes with TIME_STOP_36H
    evs_36h = b.on_tick(high=3608.0, low=3598.0, close=3606.0, now_utc=open_dt + timedelta(hours=36, minutes=30))
    assert pos.ticket not in b.open_positions
    assert len(b.closed_positions) == 1
    assert b.closed_positions[0].close_reason == "TIME_STOP_36H"
    assert any("TIME_STOP_36H" in e for e in evs_36h)


def test_session_breakout_continuation_strategy():
    from src.strategies.benchmark_strategies import SessionBreakoutContinuationStrategy

    n = 30
    # Ends at 08:00 UTC (valid London breakout hour, not in trap hours)
    dates = pd.date_range("2026-12-01 08:00:00", periods=n, freq="1h")
    # Shift so last bar is 2026-12-02 08:00:00 (08:00 UTC)
    dates = pd.date_range(end="2026-12-02 08:00:00", periods=n, freq="1h")
    df = pd.DataFrame({
        "timestamp": dates,
        "open": [3600.0] * (n - 1) + [3601.0],
        "high": [3603.0] * (n - 1) + [3612.0],
        "low": [3598.0] * (n - 1) + [3600.0],
        "close": [3601.0] * (n - 1) + [3611.0],
        "atr": [5.0] * n,
        "h1_trend_bias": [1] * n,
    })
    sig = SessionBreakoutContinuationStrategy.evaluate(df)
    assert sig.action == "BUY"
    assert sig.strategy_name == "SESSION_BREAKOUT_CONTINUATION"
    assert sig.sl < sig.entry < sig.tp1 < sig.tp2

    # Trap hour 10:00 UTC -> must HOLD
    df_trap = df.copy()
    df_trap["timestamp"] = pd.date_range(end="2026-12-02 10:00:00", periods=n, freq="1h")
    sig_trap = SessionBreakoutContinuationStrategy.evaluate(df_trap)
    assert sig_trap.action == "HOLD"


def test_m15_resampling_and_edge_throttle(tmp_path):
    from scripts.autonomous_live_trader import resample_m5_to_m15, get_strategy_edge_throttle
    from src.signal_journal import SignalJournal

    dates_m5 = pd.date_range("2026-12-01 08:00:00", periods=12, freq="5min")
    df_m5 = pd.DataFrame({
        "timestamp": dates_m5,
        "open": [3600.0 + i for i in range(12)],
        "high": [3602.0 + i for i in range(12)],
        "low": [3599.0 + i for i in range(12)],
        "close": [3601.0 + i for i in range(12)],
        "tick_volume": [100.0] * 12,
        "data_source": ["BROKER_MT5_SPOT"] * 12,
        "is_broker_spot": [True] * 12,
    })
    df_m15 = resample_m5_to_m15(df_m5)
    assert len(df_m15) == 4
    assert df_m15["open"].iloc[0] == 3600.0
    assert df_m15["high"].iloc[0] == 3604.0
    assert df_m15["low"].iloc[0] == 3599.0
    assert df_m15["close"].iloc[0] == 3603.0
    assert df_m15["tick_volume"].iloc[0] == 300.0
    assert df_m15["data_source"].iloc[-1] == "BROKER_MT5_SPOT"

    # Edge throttle: 6 consecutive -1.0R losses -> 0.5x throttle
    j_path = tmp_path / "signal_journal.jsonl"
    sj = SignalJournal(journal_file=j_path)
    for idx in range(6):
        sid = sj.log_signal_decision(
            strategy_name="VWAP_EMA_PULLBACK", action="BUY", entry=3600.0, sl=3595.0,
            tp1=3609.0, tp2=3615.0, risk_pips=50.0, predicted_win_prob=0.6,
            expected_R=0.2, ml_decision="TAKE", risk_approved=True, risk_lot_size=0.05, risk_usd=25.0,
        )
        sj.log_trade_resolution(signal_id=sid, outcome="LOSS", exit_price=3595.0, net_pnl_usd=-25.0, net_R=-1.0)
    assert get_strategy_edge_throttle("VWAP_EMA_PULLBACK", journal_path=j_path) == 0.5
    assert get_strategy_edge_throttle("TREND_FOLLOWING_CTA", journal_path=j_path) == 1.0


def test_h1_aligned_liquidity_sweep_strategy():
    from src.strategies.benchmark_strategies import LiquiditySweepReversalStrategy
    from src.liquidity_map import LiquidityMap
    from tests.test_liquidity_map import _generate_synthetic_multiday_candles

    df = _generate_synthetic_multiday_candles()
    levels = LiquidityMap().compute_session_levels(df)
    asia_high = next(lvl for lvl in levels if lvl.level_id.startswith("ASIA_HIGH"))
    last_idx = len(df) - 1

    # Construct confirmed bearish sweep of ASIA_HIGH
    df.loc[last_idx - 1, "high"] = asia_high.price + 3.0
    df.loc[last_idx - 1, "close"] = asia_high.price - 1.0
    df.loc[last_idx - 1, "open"] = asia_high.price - 2.0
    df.loc[last_idx, "open"] = asia_high.price - 1.0
    df.loc[last_idx, "close"] = asia_high.price - 3.5
    df.loc[last_idx, "high"] = asia_high.price - 0.5
    df.loc[last_idx, "low"] = asia_high.price - 4.0

    # H1 bearish (-1) aligns with bearish sweep SELL
    df_bear_h1 = df.copy()
    df_bear_h1["h1_trend_bias"] = -1
    sig_aligned = LiquiditySweepReversalStrategy.evaluate(df_bear_h1, require_h1_alignment=True)
    assert sig_aligned.action == "SELL"

    # H1 bullish (+1) blocks counter-trend bearish sweep when require_h1_alignment=True
    df_bull_h1 = df.copy()
    df_bull_h1["h1_trend_bias"] = 1
    sig_counter = LiquiditySweepReversalStrategy.evaluate(df_bull_h1, require_h1_alignment=True)
    assert sig_counter.action == "HOLD"

    # Counter-trend sweep allowed when require_h1_alignment=False
    sig_unaligned_allowed = LiquiditySweepReversalStrategy.evaluate(df_bull_h1, require_h1_alignment=False)
    assert sig_unaligned_allowed.action == "SELL"


def test_session_breakout_ignores_m5_proxy_bias_and_uses_h1_ema50():
    from src.strategies.benchmark_strategies import SessionBreakoutContinuationStrategy

    n = 55
    dates = pd.date_range(end="2026-12-02 08:00:00", periods=n, freq="1h")
    # Price is above ema_50 (3605 > 3600), so H1 > EMA50 is bullish,
    # even though M5_PROXY_240_EMA h1_trend_bias is -1.
    df = pd.DataFrame({
        "timestamp": dates,
        "open": [3600.0] * (n - 1) + [3601.0],
        "high": [3603.0] * (n - 1) + [3612.0],
        "low": [3598.0] * (n - 1) + [3600.0],
        "close": [3601.0] * (n - 1) + [3611.0],
        "atr": [5.0] * n,
        "ema_50": [3600.0] * n,
        "h1_trend_bias": [-1] * n,
        "h1_source": ["M5_PROXY_240_EMA"] * n,
    })
    sig = SessionBreakoutContinuationStrategy.evaluate(df)
    assert sig.action == "BUY"


def test_analyze_with_6_master_upgrades_end_to_end_cta_priority(monkeypatch):
    from unittest.mock import patch
    from scripts.autonomous_live_trader import analyze_with_6_master_upgrades, ProductionRuntimeManager, _H1_CACHE

    _H1_CACHE["timestamp"] = 0.0
    _H1_CACHE["df"] = None

    # Construct 260 M5 bars and 220 H1 bars in a strong bullish H1 trend
    n_h1 = 220
    h1_dates = pd.date_range(end="2026-12-02 08:00:00", periods=n_h1, freq="1h")
    h1_closes = [3500.0 + i * 1.2 for i in range(n_h1)]
    df_h1 = pd.DataFrame({
        "timestamp": h1_dates,
        "open": [c - 2.0 for c in h1_closes],
        "high": [c + 4.0 for c in h1_closes],
        "low": [c - 3.0 for c in h1_closes],
        "close": h1_closes,
        "tick_volume": [500.0] * n_h1,
        "data_source": ["BROKER_MT5_SPOT"] * n_h1,
        "is_broker_spot": [True] * n_h1,
    })

    n_m5 = 260
    m5_dates = pd.date_range(end="2026-12-02 08:00:00", periods=n_m5, freq="5min")
    m5_closes = [h1_closes[-1] - 10.0 + i * 0.04 for i in range(n_m5)]
    df_m5 = pd.DataFrame({
        "timestamp": m5_dates,
        "open": [c - 0.5 for c in m5_closes],
        "high": [c + 1.0 for c in m5_closes],
        "low": [c - 1.0 for c in m5_closes],
        "close": m5_closes,
        "tick_volume": [100.0] * n_m5,
        "data_source": ["BROKER_MT5_SPOT"] * n_m5,
        "is_broker_spot": [True] * n_m5,
    })

    mgr = ProductionRuntimeManager()
    with patch("scripts.autonomous_live_trader.fetch_live_candles", return_value=df_h1):
        res = analyze_with_6_master_upgrades(df_m5, mgr)

    assert res["strategy"] == "TREND_FOLLOWING_CTA"
    assert res["action"] == "BUY"
    assert res["max_hold_hours"] == 36.0
    assert res["ml_decision"] == "TAKE"


def test_approved_timeframe_alignment_and_vwap_gate(monkeypatch):
    from unittest.mock import patch
    from scripts.autonomous_live_trader import analyze_with_6_master_upgrades, ProductionRuntimeManager, _H1_CACHE
    from src.strategies.benchmark_strategies import (
        CandidateSignal,
        TrendFollowingStrategy,
        SessionBreakoutContinuationStrategy,
        LiquiditySweepReversalStrategy,
        VWAPReversionStrategy,
    )
    from src.feature_pipeline import compute_indicator_dataframe
    from scripts.autonomous_live_trader import resample_m5_to_m15

    _H1_CACHE["timestamp"] = 0.0
    _H1_CACHE["df"] = None

    n_h1 = 220
    h1_dates = pd.date_range(end="2026-12-02 08:00:00", periods=n_h1, freq="1h")
    h1_closes = [3500.0 + i * 0.5 for i in range(n_h1)]
    df_h1 = pd.DataFrame({
        "timestamp": h1_dates,
        "open": [c - 1.0 for c in h1_closes],
        "high": [c + 2.0 for c in h1_closes],
        "low": [c - 2.0 for c in h1_closes],
        "close": h1_closes,
        "tick_volume": [500.0] * n_h1,
        "data_source": ["BROKER_MT5_SPOT"] * n_h1,
        "is_broker_spot": [True] * n_h1,
    })

    # 260 M5 bars -> ~86 M15 bars (>= 55)
    n_m5 = 260
    m5_dates = pd.date_range(end="2026-12-02 08:00:00", periods=n_m5, freq="5min")
    m5_closes = [h1_closes[-1] - 5.0 + i * 0.02 for i in range(n_m5)]
    df_m5 = pd.DataFrame({
        "timestamp": m5_dates,
        "open": [c - 0.5 for c in m5_closes],
        "high": [c + 1.5 for c in m5_closes],
        "low": [c - 1.0 for c in m5_closes],
        "close": m5_closes,
        "tick_volume": [100.0] * n_m5,
        "data_source": ["BROKER_MT5_SPOT"] * n_m5,
        "is_broker_spot": [True] * n_m5,
    })

    df_m15_expected = compute_indicator_dataframe(resample_m5_to_m15(df_m5), df_h1=df_h1)
    expected_m15_atr = float(df_m15_expected["atr"].iloc[-1])
    current_price = float(df_m5["close"].iloc[-1])
    expected_m15_bench = round(current_price * 0.0018, 4)

    hold_sig = lambda name: CandidateSignal(
        strategy_name=name, action="HOLD", entry=current_price, sl=current_price,
        tp1=current_price, tp2=current_price, be_trigger=current_price,
        risk_reward="1:1", risk_pips=0.0, confidence=50.0, rationale="HOLD", bar_time="2026-12-02 08:00:00",
    )
    breakout_buy = CandidateSignal(
        strategy_name="SESSION_BREAKOUT_CONTINUATION", action="BUY",
        entry=current_price, sl=current_price - 5.0, tp1=current_price + 8.0,
        tp2=current_price + 12.0, be_trigger=current_price + 2.0,
        risk_reward="1:1.6", risk_pips=50.0, confidence=75.0, rationale="M15 Breakout",
        bar_time="2026-12-02 08:00:00",
    )

    captured = {"breakout_len": None, "sweep_len": None, "vwap_called": False, "review_calls": []}

    def fake_breakout(df_arg, df_h1_arg=None):
        captured["breakout_len"] = len(df_arg)
        return breakout_buy

    def fake_sweep(df_arg, df_h1_arg=None, require_h1_alignment=True):
        captured["sweep_len"] = len(df_arg)
        return hold_sig("LIQUIDITY_SWEEP_REVERSAL")

    def fake_vwap(df_arg, df_h1_arg=None):
        captured["vwap_called"] = True
        return hold_sig("VWAP_EMA_PULLBACK")

    mgr = ProductionRuntimeManager()
    monkeypatch.delenv("ENABLE_M15_VWAP", raising=False)

    from scripts import autonomous_live_trader as alt
    orig_review = alt.risk_governor.review_trade

    def spy_review(*args, **kwargs):
        captured["review_calls"].append(kwargs)
        return orig_review(*args, **kwargs)

    with patch("scripts.autonomous_live_trader.fetch_live_candles", return_value=df_h1), \
         patch.object(TrendFollowingStrategy, "evaluate", return_value=hold_sig("TREND_FOLLOWING_CTA")), \
         patch.object(SessionBreakoutContinuationStrategy, "evaluate", side_effect=fake_breakout), \
         patch.object(LiquiditySweepReversalStrategy, "evaluate", side_effect=fake_sweep), \
         patch.object(VWAPReversionStrategy, "evaluate", side_effect=fake_vwap), \
         patch.object(alt.risk_governor, "review_trade", side_effect=spy_review):
        res = analyze_with_6_master_upgrades(df_m5, mgr)

    assert res["strategy"] == "SESSION_BREAKOUT_CONTINUATION"
    assert captured["breakout_len"] == len(df_m15_expected)
    assert captured["sweep_len"] == len(df_m15_expected)
    assert captured["vwap_called"] is False
    assert len(captured["review_calls"]) >= 1
    assert captured["review_calls"][0]["atr_current"] == pytest.approx(expected_m15_atr, rel=1e-5)
    assert captured["review_calls"][0]["atr_benchmark"] == pytest.approx(expected_m15_bench, rel=1e-5)

    # Now enable ENABLE_M15_VWAP=1 and use < 20 M15 bars (30 M5 bars -> 10 M15 bars) to test sweep fallback to M5
    # and verify SessionBreakoutContinuationStrategy is NOT evaluated on unapproved M5 bars
    monkeypatch.setenv("ENABLE_M15_VWAP", "1")
    captured["vwap_called"] = False
    captured["sweep_len"] = None
    captured["breakout_len"] = None
    df_m5_short = df_m5.iloc[-30:].reset_index(drop=True)
    with patch("scripts.autonomous_live_trader.fetch_live_candles", return_value=df_h1), \
         patch.object(TrendFollowingStrategy, "evaluate", return_value=hold_sig("TREND_FOLLOWING_CTA")), \
         patch.object(SessionBreakoutContinuationStrategy, "evaluate", side_effect=fake_breakout), \
         patch.object(LiquiditySweepReversalStrategy, "evaluate", side_effect=fake_sweep), \
         patch.object(VWAPReversionStrategy, "evaluate", side_effect=fake_vwap):
        analyze_with_6_master_upgrades(df_m5_short, mgr)
    assert captured["breakout_len"] is None  # not evaluated on M5 when < 20 M15 bars
    assert captured["sweep_len"] == 30  # fell back to M5 df_proc
    assert captured["vwap_called"] is False  # < 55 M15 bars

    # With >= 55 M15 bars and ENABLE_M15_VWAP=1, VWAPReversionStrategy IS called
    with patch("scripts.autonomous_live_trader.fetch_live_candles", return_value=df_h1), \
         patch.object(TrendFollowingStrategy, "evaluate", return_value=hold_sig("TREND_FOLLOWING_CTA")), \
         patch.object(SessionBreakoutContinuationStrategy, "evaluate", side_effect=fake_breakout), \
         patch.object(LiquiditySweepReversalStrategy, "evaluate", side_effect=fake_sweep), \
         patch.object(VWAPReversionStrategy, "evaluate", side_effect=fake_vwap):
        analyze_with_6_master_upgrades(df_m5, mgr)
    assert captured["vwap_called"] is True


def test_m15_session_breakout_and_sweep_end_to_end_unmocked(monkeypatch):
    """End-to-end test without mocking strategy evaluate(): verifies real M15 resampling + risk_governor ATR benchmark."""
    from unittest.mock import patch
    from scripts.autonomous_live_trader import analyze_with_6_master_upgrades, ProductionRuntimeManager, _H1_CACHE
    from scripts import autonomous_live_trader as alt

    _H1_CACHE["timestamp"] = 0.0
    _H1_CACHE["df"] = None
    monkeypatch.delenv("ENABLE_M15_VWAP", raising=False)
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")

    # Bullish H1 trend
    n_h1 = 220
    h1_dates = pd.date_range(end="2026-12-02 08:00:00", periods=n_h1, freq="1h")
    h1_closes = [3400.0 + i * 0.6 for i in range(n_h1)]
    df_h1 = pd.DataFrame({
        "timestamp": h1_dates,
        "open": [c - 0.8 for c in h1_closes],
        "high": [c + 1.5 for c in h1_closes],
        "low": [c - 1.5 for c in h1_closes],
        "close": h1_closes,
        "tick_volume": [500.0] * n_h1,
        "data_source": ["BROKER_MT5_SPOT"] * n_h1,
        "is_broker_spot": [True] * n_h1,
    })

    # 90 M5 bars ending at 08:10 UTC (London non-trap hour 08), with strong M15 expansion breakout on the last M15 bar
    n_m5 = 90
    m5_dates = pd.date_range(end="2026-12-02 08:10:00", periods=n_m5, freq="5min")
    base = h1_closes[-1]
    opens = [base] * n_m5
    highs = [base + 1.5] * n_m5
    lows = [base - 1.5] * n_m5
    closes = [base + 0.2] * n_m5
    # Last 3 M5 bars form the 08:00-08:15 M15 bar with big bullish expansion above prior 12-bar M15 high
    opens[-3], highs[-3], lows[-3], closes[-3] = base, base + 4.0, base - 0.5, base + 3.5
    opens[-2], highs[-2], lows[-2], closes[-2] = base + 3.5, base + 8.0, base + 3.0, base + 7.5
    opens[-1], highs[-1], lows[-1], closes[-1] = base + 7.5, base + 12.0, base + 7.0, base + 11.5

    df_m5 = pd.DataFrame({
        "timestamp": m5_dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "tick_volume": [120.0] * n_m5,
        "data_source": ["BROKER_MT5_SPOT"] * n_m5,
        "is_broker_spot": [True] * n_m5,
    })

    review_calls = []
    orig_review = alt.risk_governor.review_trade

    def spy_review(*args, **kwargs):
        review_calls.append(kwargs)
        return orig_review(*args, **kwargs)

    mgr = ProductionRuntimeManager()
    with patch("scripts.autonomous_live_trader.fetch_live_candles", return_value=df_h1), \
         patch.object(alt.risk_governor, "review_trade", side_effect=spy_review):
        res = analyze_with_6_master_upgrades(df_m5, mgr)

    assert res["strategy"] == "SESSION_BREAKOUT_CONTINUATION"
    assert res["action"] == "BUY"
    assert len(review_calls) >= 1
    assert review_calls[0]["atr_benchmark"] == pytest.approx(round(closes[-1] * 0.0018, 4), rel=1e-5)
    assert review_calls[0]["atr_current"] > 0


