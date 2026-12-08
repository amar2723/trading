from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from src.live_data import fetch_live_tick
from src.mt5_gateway import (
    calc_mt5_loss_per_lot_usd,
    calc_mt5_volume_for_risk,
    compute_server_utc_offset,
    discover_xauusd_symbol,
    get_mt5_account_and_symbol_spec,
)
from src.realtime.mt5_executor import ALERTS_ONLY_ERROR, MT5Executor
from src.shadow_store import ShadowStore
from src.signal_tracker import SignalTracker
from src.strategies.blueprint_strategies import (
    BLUEPRINT_STRATEGIES,
    S04_EqualHighLowSweepStrategy,
    S08_SupportResistanceRejectionStrategy,
    S10_FVGRetestStrategy,
    S11_OrderBlockRetestStrategy,
    S12_FibonacciPullbackStrategy,
)


def _make_base_df(n: int = 50, base_price: float = 2650.0, bias: int = 1) -> pd.DataFrame:
    ts = pd.date_range("2026-12-08 08:00", periods=n, freq="5min")
    closes = base_price + np.linspace(0.0, 5.0 if bias == 1 else -5.0, n)
    opens = closes - (0.3 if bias == 1 else -0.3)
    highs = np.maximum(opens, closes) + 0.5
    lows = np.minimum(opens, closes) - 0.5
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "tick_volume": np.full(n, 150.0),
            "h1_trend_bias": np.full(n, bias, dtype=int),
            "atr": np.full(n, 2.0),
        }
    )


def test_alerts_only_lock_prevents_order_send():
    ex = MT5Executor()
    assert ex.alerts_only is True
    with pytest.raises(RuntimeError, match="ALERTS_ONLY_MODE"):
        ex.execute_market_order("XAUUSD", "BUY", 0.01, sl=2640.0, tp=2660.0)
    with pytest.raises(RuntimeError, match="ALERTS_ONLY_MODE"):
        ex.modify_sl_to_breakeven(12345, "XAUUSD", 2650.0)
    with pytest.raises(RuntimeError, match="ALERTS_ONLY_MODE"):
        ex.close_partial_position(12345, "XAUUSD", 0.5)
    with pytest.raises(RuntimeError, match="ALERTS_ONLY_MODE"):
        ex.emergency_close_all("XAUUSD")
    assert "mt5.order_send" in ALERTS_ONLY_ERROR


def test_mt5_gateway_discovery_spec_and_profit_calc():
    selected = []

    class FakeMT5:
        @staticmethod
        def symbol_info(name):
            if name == "XAUUSD.m":
                return SimpleNamespace(
                    digits=2,
                    point=0.01,
                    trade_tick_size=0.01,
                    trade_tick_value=1.0,
                    trade_contract_size=100.0,
                    volume_min=0.01,
                    volume_max=50.0,
                    volume_step=0.01,
                    spread=35,
                )
            return None

        @staticmethod
        def symbols_get():
            return [SimpleNamespace(name="EURUSD"), SimpleNamespace(name="XAUUSD.m")]

        @staticmethod
        def symbol_select(name, flag):
            selected.append((name, flag))
            return True

        @staticmethod
        def account_info():
            return SimpleNamespace(currency="USD", equity=1000.0, balance=1000.0, leverage=500)

        @staticmethod
        def order_calc_profit(order_type, symbol, volume, price_open, price_close):
            assert symbol == "XAUUSD.m"
            assert volume == 1.0
            diff = (price_close - price_open) if order_type == 0 else (price_open - price_close)
            return diff * 100.0

        @staticmethod
        def symbol_info_tick(symbol):
            return SimpleNamespace(time=1700007200)

    resolved = discover_xauusd_symbol(FakeMT5, "XAUUSD")
    assert resolved == "XAUUSD.m"
    assert ("XAUUSD.m", True) in selected

    spec = get_mt5_account_and_symbol_spec(FakeMT5, "XAUUSD", expected_currency="USD")
    assert spec is not None
    assert spec.symbol == "XAUUSD.m"
    assert spec.account_currency == "USD"
    assert spec.account_equity == 1000.0
    assert spec.trade_contract_size == 100.0

    loss_buy = calc_mt5_loss_per_lot_usd(FakeMT5, "XAUUSD.m", "BUY", 2650.0, 2645.0)
    loss_sell = calc_mt5_loss_per_lot_usd(FakeMT5, "XAUUSD.m", "SELL", 2650.0, 2655.0)
    assert loss_buy == pytest.approx(500.0)
    assert loss_sell == pytest.approx(500.0)

    offset = compute_server_utc_offset(FakeMT5, "XAUUSD.m", 1700000000.0)
    assert offset == 7200


def test_fetch_live_tick_refuses_web_when_broker_only(monkeypatch):
    monkeypatch.setenv("USE_MT5", "0")
    monkeypatch.setenv("BROKER_ONLY_SIGNALS", "1")
    with pytest.raises(RuntimeError, match="BROKER_ONLY_SIGNALS"):
        fetch_live_tick("XAUUSD", require_broker_spot=True)


def test_blueprint_strategies_produce_valid_candidate_signals():
    # S04: Equal Lows Sweep & Reclaim BUY
    df_s04 = _make_base_df(45, bias=1)
    df_s04.loc[20, "low"] = 2645.00
    df_s04.loc[30, "low"] = 2645.05
    df_s04.loc[44, "open"] = 2645.20
    df_s04.loc[44, "low"] = 2644.10
    df_s04.loc[44, "close"] = 2646.50
    sig04 = S04_EqualHighLowSweepStrategy.evaluate(df_s04)
    assert sig04.action == "BUY"
    assert sig04.tp1 > sig04.entry > sig04.sl

    # S08: Multi-Touch Support Rejection BUY
    df_s08 = _make_base_df(45, bias=1)
    df_s08.loc[15:35, "low"] = 2648.0
    df_s08.loc[44, "open"] = 2649.8
    df_s08.loc[44, "high"] = 2650.3
    df_s08.loc[44, "low"] = 2647.5
    df_s08.loc[44, "close"] = 2650.1
    sig08 = S08_SupportResistanceRejectionStrategy.evaluate(df_s08)
    assert sig08.action == "BUY"
    assert sig08.tp1 > sig08.entry > sig08.sl

    # S10: Bullish FVG Retest BUY
    df_s10 = _make_base_df(35, bias=1)
    df_s10.loc[28, "high"] = 2650.0
    df_s10.loc[29, "open"] = 2650.2
    df_s10.loc[29, "close"] = 2653.5
    df_s10.loc[29, "high"] = 2654.0
    df_s10.loc[30, "low"] = 2652.0
    df_s10.loc[30, "high"] = 2655.0
    df_s10.loc[34, "open"] = 2651.2
    df_s10.loc[34, "low"] = 2650.8
    df_s10.loc[34, "close"] = 2652.6
    sig10 = S10_FVGRetestStrategy.evaluate(df_s10)
    assert sig10.action == "BUY"
    assert sig10.tp1 > sig10.entry > sig10.sl

    # S11: Bullish Order Block Retest BUY
    df_s11 = _make_base_df(35, bias=1)
    df_s11.loc[25, "open"] = 2651.0
    df_s11.loc[25, "close"] = 2650.2
    df_s11.loc[25, "high"] = 2651.4
    df_s11.loc[25, "low"] = 2649.8
    df_s11.loc[26, "open"] = 2650.2
    df_s11.loc[26, "close"] = 2656.5
    df_s11.loc[26, "high"] = 2656.8
    df_s11.loc[34, "open"] = 2650.8
    df_s11.loc[34, "low"] = 2650.5
    df_s11.loc[34, "close"] = 2652.0
    sig11 = S11_OrderBlockRetestStrategy.evaluate(df_s11)
    assert sig11.action == "BUY"
    assert sig11.tp1 > sig11.entry > sig11.sl

    # S12: Fibonacci 0.50-0.786 Golden Pocket Pullback BUY
    df_s12 = _make_base_df(45, bias=1)
    df_s12.loc[10, "low"] = 2640.0
    df_s12.loc[30, "high"] = 2660.0
    df_s12.loc[44, "open"] = 2648.0
    df_s12.loc[44, "low"] = 2646.5
    df_s12.loc[44, "close"] = 2651.0
    sig12 = S12_FibonacciPullbackStrategy.evaluate(df_s12)
    assert sig12.action == "BUY"
    assert sig12.tp1 > sig12.entry > sig12.sl

    assert len(BLUEPRINT_STRATEGIES) == 5


def test_shadow_store_bars_and_decisions(tmp_path):
    db_path = tmp_path / "shadow_test.db"
    store = ShadowStore(db_path=db_path)
    df = _make_base_df(10)
    df["data_source"] = "BROKER_MT5_SPOT"

    inserted = store.record_bars(df, "XAUUSD.m", "M5")
    assert inserted == 10
    # Idempotent duplicate insert
    assert store.record_bars(df, "XAUUSD.m", "M5") == 0

    loaded = store.load_bars("XAUUSD.m", "M5", limit=10)
    assert len(loaded) == 10

    row_id = store.record_decision(
        bar_time_utc="2026-12-08 08:45:00",
        symbol="XAUUSD.m",
        timeframe="M5",
        strategy_name="S10_FVG_RETEST",
        action="BUY",
        entry=2652.6,
        sl=2649.6,
        tp1=2658.6,
        tp2=2661.6,
        spread_usd=0.35,
        risk_usd=10.0,
        lot_size=0.03,
        confirmed=True,
        veto_code=None,
        gate_trace=[{"gate": "GATE_0_FEED", "passed": True}],
        data_source="BROKER_MT5_SPOT",
    )
    assert row_id >= 1
    decisions = store.get_recent_decisions(limit=5)
    assert len(decisions) == 1
    assert decisions[0]["strategy_name"] == "S10_FVG_RETEST"
    summary = store.get_strategy_summary()
    assert summary[0]["confirmed_signals"] == 1


def test_calc_mt5_volume_for_risk_steps():
    class FakeMT5:
        @staticmethod
        def order_calc_profit(order_type, symbol, volume, price_open, price_close):
            diff = (price_close - price_open) if order_type == 0 else (price_open - price_close)
            return diff * 100.0 * volume

    # Risk budget = $50.00 (1% of $5000), SL = $5.00 -> $500/lot -> max 0.10 lot
    vol, total_loss = calc_mt5_volume_for_risk(
        FakeMT5, "XAUUSD.m", "BUY", 2650.0, 2645.0, risk_budget_usd=50.0
    )
    assert vol == pytest.approx(0.10)
    assert total_loss == pytest.approx(50.0)

    # Undercapitalized ($3.00 budget vs $5.00/0.01 lot) -> 0.0 (never bumps to min_lot)
    vol_low, _ = calc_mt5_volume_for_risk(
        FakeMT5, "XAUUSD.m", "BUY", 2650.0, 2645.0, risk_budget_usd=3.0
    )
    assert vol_low == 0.0


def test_signal_tracker_lifecycle_and_dedup(tmp_path):
    db_path = tmp_path / "tracker_test.db"
    tracker = SignalTracker(db_path=db_path)

    assert tracker.register_signal(
        signal_id="SIG-001",
        symbol="XAUUSD.m",
        direction="BUY",
        strategy_name="S10_FVG_RETEST",
        entry=2650.0,
        sl=2645.0,
        tp1=2655.0,
        tp2=2660.0,
        opened_bar_time="2026-12-08 08:00:00",
    )

    # Bar 1: activates entry and reaches TP1
    tr1 = tracker.evaluate_bar(
        bar_high=2655.5, bar_low=2649.8, bar_close=2655.2, bar_time_utc="2026-12-08 08:05:00"
    )
    assert [t.transition for t in tr1] == ["ENTRY_ACTIVE", "TP1_REACHED"]
    assert "ALERT ONLY" in tr1[0].telegram_text

    # Same bar re-evaluated after restart -> deduplicated (no duplicate messages)
    tracker_restarted = SignalTracker(db_path=db_path)
    tr_dup = tracker_restarted.evaluate_bar(
        bar_high=2655.5, bar_low=2649.8, bar_close=2655.2, bar_time_utc="2026-12-08 08:05:00"
    )
    assert tr_dup == []

    # Bar 2: hits TP2 -> closes tracking
    tr2 = tracker_restarted.evaluate_bar(
        bar_high=2660.5, bar_low=2654.0, bar_close=2660.2, bar_time_utc="2026-12-08 08:10:00"
    )
    assert [t.transition for t in tr2] == ["TP2_REACHED"]
    assert tracker_restarted.get_active_signals() == []

    # Expiry check for unactivated signal
    tracker_restarted.register_signal(
        signal_id="SIG-EXP",
        symbol="XAUUSD.m",
        direction="SELL",
        strategy_name="S04_EQUAL_HIGH_LOW_SWEEP",
        entry=2670.0,
        sl=2675.0,
        tp1=2665.0,
        tp2=2660.0,
        opened_bar_time="2026-12-08 08:10:00",
        expires_after_bars=2,
    )
    assert tracker_restarted.evaluate_bar(
        bar_high=2668.0, bar_low=2665.0, bar_close=2666.0, bar_time_utc="2026-12-08 08:15:00"
    ) == []
    tr_exp = tracker_restarted.evaluate_bar(
        bar_high=2668.0, bar_low=2665.0, bar_close=2666.0, bar_time_utc="2026-12-08 08:20:00"
    )
    assert [t.transition for t in tr_exp] == ["EXPIRED"]
