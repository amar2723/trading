from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

import scripts.autonomous_live_trader as alt
from src.broker_adapter import BrokerPosition, OctaBrokerAdapter
from src.ml_meta_filter import FilterDecision
from src.realtime.economic_calendar import NewsStatus
from src.risk_governor import RiskGovernor
from src.signal_journal import SignalJournal
from src.strategies.benchmark_strategies import CandidateSignal, TrendFollowingStrategy


def _make_h1_spot_df(n_bars: int = 220, end_ts: str = "2026-12-02 14:00:00", base: float = 3500.0) -> pd.DataFrame:
    dates = pd.date_range(end=end_ts, periods=n_bars, freq="1h")
    closes = [base + i * 0.5 for i in range(n_bars)]
    return pd.DataFrame({
        "timestamp": dates,
        "open": [c - 1.0 for c in closes],
        "high": [c + 2.0 for c in closes],
        "low": [c - 2.0 for c in closes],
        "close": closes,
        "tick_volume": [500.0] * n_bars,
        "data_source": ["YAHOO_XAUUSD_SPOT_WEB"] * n_bars,
        "is_broker_spot": [False] * n_bars,
        "is_futures_proxy": [False] * n_bars,
    })


def _make_m5_web_spot_df(n_bars: int = 120, end_ts: str = "2026-12-02 14:00:00", base: float = 3600.0) -> pd.DataFrame:
    dates = pd.date_range(end=end_ts, periods=n_bars, freq="5min")
    closes = [base + i * 0.05 for i in range(n_bars)]
    return pd.DataFrame({
        "timestamp": dates,
        "open": [c - 0.5 for c in closes],
        "high": [c + 1.5 for c in closes],
        "low": [c - 1.5 for c in closes],
        "close": closes,
        "tick_volume": [120.0] * n_bars,
        "data_source": ["YAHOO_XAUUSD_SPOT_WEB"] * n_bars,
        "is_broker_spot": [False] * n_bars,
        "is_futures_proxy": [False] * n_bars,
    })


def _make_isolated_mgr(tmp_path: Path, name: str = "state.json") -> alt.ProductionRuntimeManager:
    mgr = alt.ProductionRuntimeManager(state_file=tmp_path / name)
    mgr.save_state()
    return mgr


def _make_isolated_brokers(tmp_path: Path, live_eq: float = 40.68, shadow_eq: float = 5000.0):
    live_b = OctaBrokerAdapter(
        initial_demo_equity=live_eq,
        mode="AUTO",
        csv_file=tmp_path / "live_trades.csv",
        ledger_file=tmp_path / "live_ledger.csv",
        partial_tp1=True,
    )
    shadow_b = OctaBrokerAdapter(
        initial_demo_equity=shadow_eq,
        mode="SHADOW_DEMO",
        csv_file=tmp_path / "shadow_trades.csv",
        ledger_file=tmp_path / "shadow_ledger.csv",
        partial_tp1=True,
    )
    return live_b, shadow_b


def _patch_clean_env_for_cycle(monkeypatch, df_h1: pd.DataFrame, sig: CandidateSignal, now_dt: datetime):
    alt._H1_CACHE["timestamp"] = 0.0
    alt._H1_CACHE["df"] = None
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)
    monkeypatch.setattr(alt.news_filter, "get_news_status", lambda *a, **kw: NewsStatus(
        is_locked=False, active_event=None, minutes_to_event=None,
        reason="CLEAR", summary="CLEAR", upcoming_events_today=[],
    ))
    monkeypatch.setattr(TrendFollowingStrategy, "evaluate", lambda *a, **kw: sig)
    monkeypatch.setattr(alt.meta_filter, "evaluate_candidate", lambda *a, **kw: FilterDecision(
        decision="TAKE", predicted_win_prob=0.68, expected_R=0.35, confidence_pct=68.0, filter_reason="OK",
    ))
    monkeypatch.setattr(alt, "log_audit_record", lambda *a, **kw: None)


# ---------------------------------------------------------------------------
# F1: Capital Alignment & Safe Sizing
# ---------------------------------------------------------------------------


def test_f1_shadow_execution_never_touches_live_4068_ledger(tmp_path, monkeypatch):
    mgr = _make_isolated_mgr(tmp_path)
    live_b, shadow_b = _make_isolated_brokers(tmp_path, live_eq=40.68, shadow_eq=5000.0)
    journal = SignalJournal(journal_file=tmp_path / "journal.jsonl")
    rg = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0, use_empirical_trap_hours=True)

    now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)
    df_h1 = _make_h1_spot_df(end_ts="2026-12-02 14:00:00")
    df_m5 = _make_m5_web_spot_df(end_ts="2026-12-02 14:00:00")
    sig = CandidateSignal(
        strategy_name="TREND_FOLLOWING_CTA",
        action="BUY",
        entry=3606.0,
        sl=3601.0,
        tp1=3614.0,
        tp2=3620.0,
        be_trigger=3610.0,
        risk_reward="1:1.6",
        risk_pips=50.0,
        confidence=75.0,
        rationale="Test CTA",
        bar_time="2026-12-02 14:00:00",
    )
    _patch_clean_env_for_cycle(monkeypatch, df_h1, sig, now_dt)

    res = alt.process_scanner_cycle(
        df=df_m5,
        mgr=mgr,
        broker_inst=live_b,
        shadow_broker_inst=shadow_b,
        risk_gov=rg,
        journal=journal,
        now_utc=now_dt,
        send_notifications=False,
    )

    assert res["status"] == "OK"
    assert res["is_live_actionable"] is False
    assert res["is_shadow_actionable"] is True
    assert res["executed_pos"] is not None
    # Live $40.68 broker must have ZERO open positions and unchanged equity
    assert len(live_b.open_positions) == 0
    assert live_b.equity == 40.68
    assert len(live_b.get_ledger_history()) == 1
    # Shadow $5000 broker holds the executed position sized for $5000
    assert len(shadow_b.open_positions) == 1
    pos = res["executed_pos"]
    assert pos.ticket in shadow_b.open_positions
    assert pos.lots >= 0.05


def test_f1_shadow_sizing_tracks_actual_shadow_equity_no_silent_reset(tmp_path, monkeypatch):
    mgr = _make_isolated_mgr(tmp_path)
    live_b, shadow_b = _make_isolated_brokers(tmp_path, live_eq=40.68, shadow_eq=2500.0)
    # Even if SHADOW_DEMO_EQUITY env is 5000.0, sizing must use shadow_b.equity ($2500 -> ~0.04 lot, not $5000 -> 0.09 lot)
    monkeypatch.setenv("SHADOW_DEMO_EQUITY", "5000.0")
    rg = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0, use_empirical_trap_hours=True)

    now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)
    df_h1 = _make_h1_spot_df(end_ts="2026-12-02 14:00:00")
    df_m5 = _make_m5_web_spot_df(end_ts="2026-12-02 14:00:00")
    sig = CandidateSignal(
        strategy_name="TREND_FOLLOWING_CTA",
        action="BUY",
        entry=3606.0,
        sl=3601.0,
        tp1=3614.0,
        tp2=3620.0,
        be_trigger=3610.0,
        risk_reward="1:1.6",
        risk_pips=50.0,
        confidence=75.0,
        rationale="Test CTA",
        bar_time="2026-12-02 14:00:00",
    )
    _patch_clean_env_for_cycle(monkeypatch, df_h1, sig, now_dt)

    setup = alt.analyze_with_6_master_upgrades(
        df_m5, mgr, broker_inst=live_b, shadow_broker_inst=shadow_b, risk_gov=rg,
        journal_path=tmp_path / "j.jsonl", now_utc=now_dt,
    )
    ps = setup["predictive_signal"]
    assert ps is not None
    assert ps["risk_approved"] is True
    assert ps["risk_usd"] <= 25.00  # 1% of $2500, NOT $50

    # When shadow_broker only has $40.68, RiskGovernor must veto undercapitalized trade
    _, shadow_small = _make_isolated_brokers(tmp_path / "small", live_eq=40.68, shadow_eq=40.68)
    setup_small = alt.analyze_with_6_master_upgrades(
        df_m5, mgr, broker_inst=live_b, shadow_broker_inst=shadow_small, risk_gov=rg,
        journal_path=tmp_path / "j.jsonl", now_utc=now_dt,
    )
    assert setup_small["predictive_signal"]["risk_approved"] is False
    assert setup_small["predictive_signal"]["lot_size"] == 0.0
    assert "undercapitalized" in setup_small["predictive_signal"]["risk_veto"].lower()


def test_f1_capital_guard_blocks_oversized_lot_and_status_label_not_real_verified(tmp_path, monkeypatch):
    live_b, shadow_b = _make_isolated_brokers(tmp_path, live_eq=40.68, shadow_eq=5000.0)
    rg = RiskGovernor(max_risk_pct=1.0)
    ok, reason = alt._is_order_within_broker_capital(live_b, lots=0.09, entry=3600.0, sl=3595.0, risk_gov=rg)
    assert ok is False
    assert "exceeds" in reason

    ok_shadow, _ = alt._is_order_within_broker_capital(shadow_b, lots=0.09, entry=3600.0, sl=3595.0, risk_gov=rg)
    assert ok_shadow is True

    # /status must NOT claim "(Octa Real Verified)" when is_mt5_live is False
    mgr = _make_isolated_mgr(tmp_path)
    sent: list[str] = []
    monkeypatch.setattr(alt, "get_fast_m5", lambda: pd.DataFrame({"close": [3600.0]}))
    monkeypatch.setattr(alt, "analyze_with_6_master_upgrades", lambda df, m: {
        "price": 3600.0, "action": "HOLD", "session": "NY", "regime": "TREND",
        "buyer_pct": 55.0, "seller_pct": 45.0, "macro_snapshot": None, "news_status": None,
    })
    monkeypatch.setattr(alt, "robust_send_telegram", lambda tok, cid, txt, **kw: sent.append(txt) or True)

    subs = {"111"}
    alt.handle_telegram_update(
        {"update_id": 1, "message": {"chat": {"id": 111}, "text": "/status"}},
        token="tok", mgr=mgr, subscribers=subs, allowed_chat_ids={"111"},
        broker_inst=live_b, shadow_broker_inst=shadow_b,
    )
    assert len(sent) == 1
    assert "Octa Real Verified" not in sent[0]
    assert "Octa Shadow Demo - Paper Simulation" in sent[0]
    assert "$5000.00" in sent[0]

    # When is_mt5_live is True, show Octa MT5 Live Verified
    live_b.is_mt5_live = True
    alt.handle_telegram_update(
        {"update_id": 2, "message": {"chat": {"id": 111}, "text": "/status"}},
        token="tok", mgr=mgr, subscribers=subs, allowed_chat_ids={"111"},
        broker_inst=live_b, shadow_broker_inst=shadow_b,
    )
    assert "Octa MT5 Live Verified" in sent[1]


# ---------------------------------------------------------------------------
# F2: Risk Breakers Wiring & Persistence
# ---------------------------------------------------------------------------


def test_f2_daily_loss_r_and_consecutive_loss_breakers_veto_both_paths_and_persist(tmp_path, monkeypatch):
    mgr = _make_isolated_mgr(tmp_path)
    live_b, shadow_b = _make_isolated_brokers(tmp_path, live_eq=5000.0, shadow_eq=5000.0)
    rg = RiskGovernor(max_risk_pct=1.0, max_daily_losses_R=2.0, consecutive_loss_limit=3, use_empirical_trap_hours=True)

    now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)
    df_h1 = _make_h1_spot_df(end_ts="2026-12-02 14:00:00")
    df_m5 = _make_m5_web_spot_df(end_ts="2026-12-02 14:00:00")
    # Mark df_m5 as BROKER_MT5_SPOT so BOTH live and shadow review_trade paths are exercised with non-HOLD
    df_h1["data_source"] = "BROKER_MT5_SPOT"
    df_h1["is_broker_spot"] = True
    df_m5["data_source"] = "BROKER_MT5_SPOT"
    df_m5["is_broker_spot"] = True

    sig = CandidateSignal(
        strategy_name="TREND_FOLLOWING_CTA", action="BUY",
        entry=3606.0, sl=3601.0, tp1=3614.0, tp2=3620.0, be_trigger=3610.0,
        risk_reward="1:1.6", risk_pips=50.0, confidence=75.0, rationale="Test CTA", bar_time="2026-12-02 14:00:00",
    )
    _patch_clean_env_for_cycle(monkeypatch, df_h1, sig, now_dt)

    # 1. Record 2 losing positions (each -1.05R) -> daily_loss_R = 2.10R >= 2.0R
    p1 = BrokerPosition("T1", "XAUUSD", "BUY", 0.05, 3600.0, "2026-12-02 12:00:00", 3595.0, 3610.0, 3615.0, False, "CLOSED", 3594.95, "2026-12-02 12:30:00", "STOP_LOSS", -25.25, -50.5, -1.05)
    p2 = BrokerPosition("T2", "XAUUSD", "BUY", 0.05, 3600.0, "2026-12-02 13:00:00", 3595.0, 3610.0, 3615.0, False, "CLOSED", 3594.95, "2026-12-02 13:30:00", "STOP_LOSS", -25.25, -50.5, -1.05)
    alt.record_closed_position_risk(p1, mgr, rg, now_utc=now_dt)
    alt.record_closed_position_risk(p2, mgr, rg, now_utc=now_dt)

    assert mgr.state["daily_loss_R"] == pytest.approx(2.10, abs=1e-3)
    assert mgr.state["consecutive_losses"] == 2
    assert rg.consecutive_losses == 2

    # Simulate restart: reload state from disk
    mgr2 = alt.ProductionRuntimeManager(state_file=tmp_path / "state.json")
    assert mgr2.state["daily_loss_R"] == pytest.approx(2.10, abs=1e-3)
    assert mgr2.state["consecutive_losses"] == 2

    setup = alt.analyze_with_6_master_upgrades(
        df_m5, mgr2, broker_inst=live_b, shadow_broker_inst=shadow_b, risk_gov=RiskGovernor(use_empirical_trap_hours=True),
        journal_path=tmp_path / "j.jsonl", now_utc=now_dt,
    )
    assert setup["risk_approved"] is False
    assert "Daily loss limit" in setup["risk_veto"]
    assert setup["predictive_signal"]["risk_approved"] is False
    assert "Daily loss limit" in setup["predictive_signal"]["risk_veto"]

    # 2. Next UTC day rollover: daily_loss_R resets to 0.0, but if 3 consecutive losses occurred, cooldown still vetoes
    next_day = now_dt + timedelta(days=1)
    p3 = BrokerPosition("T3", "XAUUSD", "BUY", 0.05, 3600.0, "2026-12-02 13:40:00", 3595.0, 3610.0, 3615.0, False, "CLOSED", 3594.95, "2026-12-02 13:55:00", "STOP_LOSS", -25.25, -50.5, -1.05)
    alt.record_closed_position_risk(p3, mgr2, rg, now_utc=now_dt)
    assert mgr2.state["consecutive_losses"] == 3

    setup_next_day = alt.analyze_with_6_master_upgrades(
        df_m5, mgr2, broker_inst=live_b, shadow_broker_inst=shadow_b, risk_gov=RiskGovernor(use_empirical_trap_hours=True),
        journal_path=tmp_path / "j.jsonl", now_utc=next_day,
    )
    assert setup_next_day["risk_approved"] is False
    assert "Consecutive loss cooldown" in setup_next_day["risk_veto"]
    assert setup_next_day["predictive_signal"]["risk_approved"] is False
    assert "Consecutive loss cooldown" in setup_next_day["predictive_signal"]["risk_veto"]


def test_f2_be_runner_after_partial_tp1_does_not_count_as_loss_and_startup_reconstructs(tmp_path):
    mgr = _make_isolated_mgr(tmp_path)
    rg = RiskGovernor(max_risk_pct=1.0, consecutive_loss_limit=3)
    now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)

    # 2 prior losses
    p1 = BrokerPosition("L1", "XAUUSD", "BUY", 0.02, 3600.0, "2026-12-02 10:00:00", 3595.0, 3608.0, 3615.0, False, "CLOSED", 3594.95, "2026-12-02 10:30:00", "STOP_LOSS", -10.10, -50.5, -1.01)
    p2 = BrokerPosition("L2", "XAUUSD", "BUY", 0.02, 3600.0, "2026-12-02 11:00:00", 3595.0, 3608.0, 3615.0, False, "CLOSED", 3594.95, "2026-12-02 11:30:00", "STOP_LOSS", -10.10, -50.5, -1.01)
    alt.record_closed_position_risk(p1, mgr, rg, now_utc=now_dt)
    alt.record_closed_position_risk(p2, mgr, rg, now_utc=now_dt)
    assert rg.consecutive_losses == 2
    assert mgr.state["daily_loss_R"] == pytest.approx(2.02, abs=1e-3)

    # 3rd trade hit TP1 partial (+profit) then runner closed at BREAK_EVEN with -$0.05 exit slippage
    p_be = BrokerPosition("BE1", "XAUUSD", "BUY", 0.01, 3600.0, "2026-12-02 12:00:00", 3600.0, 3608.0, 3615.0, True, "CLOSED", 3599.95, "2026-12-02 12:30:00", "BREAK_EVEN", -0.05, -0.5, -0.01, tp1_hit=True)
    alt.record_closed_position_risk(p_be, mgr, rg, now_utc=now_dt)
    assert rg.consecutive_losses == 0
    assert mgr.state["consecutive_losses"] == 0
    assert mgr.state["daily_loss_R"] == pytest.approx(2.02, abs=1e-3)

    # Startup reconstruction from closed_positions:
    # Yesterday had 1 WIN then 1 LOSS (-1.01R); today had 2 LOSSES (-1.01R each).
    # Today's daily_loss_R must equal 2.02R (yesterday excluded), while consecutive_losses carries across midnight = 3.
    _, shadow_b = _make_isolated_brokers(tmp_path)
    p_win_yest = BrokerPosition("W_YEST", "XAUUSD", "BUY", 0.02, 3600.0, "2026-12-01 08:00:00", 3595.0, 3608.0, 3615.0, False, "CLOSED", 3608.0, "2026-12-01 09:00:00", "TAKE_PROFIT_1", 15.90, 80.0, 1.59)
    p_loss_yest = BrokerPosition("L_YEST", "XAUUSD", "BUY", 0.02, 3600.0, "2026-12-01 10:00:00", 3595.0, 3608.0, 3615.0, False, "CLOSED", 3594.95, "2026-12-01 10:30:00", "STOP_LOSS", -10.10, -50.5, -1.01)
    shadow_b.closed_positions = [p_win_yest, p_loss_yest, p1, p2]
    mgr_fresh = _make_isolated_mgr(tmp_path, "fresh_state.json")
    rg_fresh = RiskGovernor()
    daily_r, consec = alt.sync_risk_breakers_on_startup(mgr_fresh, shadow_b, rg_fresh, now_utc=now_dt)
    assert daily_r == pytest.approx(2.02, abs=1e-3)
    assert consec == 3
    assert rg_fresh.consecutive_losses == 3


def test_f2_f3_multi_closure_single_tick_processes_all_closed_positions(tmp_path, monkeypatch):
    mgr = _make_isolated_mgr(tmp_path)
    live_b, shadow_b = _make_isolated_brokers(tmp_path, live_eq=40.68, shadow_eq=5000.0)
    journal = SignalJournal(journal_file=tmp_path / "journal.jsonl")
    rg = RiskGovernor(max_risk_pct=1.0, consecutive_loss_limit=5, max_daily_losses_R=5.0, use_empirical_trap_hours=True)

    # Open 2 shadow positions on an earlier candle
    shadow_b.execute_order(
        "BUY", 0.02, 3600.0, sl=3595.0, tp1=3610.0, tp2=3615.0,
        signal_id="sig_multi_1", strategy_name="TREND_FOLLOWING_CTA", candle_time="2026-12-02 13:50:00",
    )
    shadow_b.execute_order(
        "BUY", 0.02, 3600.0, sl=3595.0, tp1=3610.0, tp2=3615.0,
        signal_id="sig_multi_2", strategy_name="SESSION_BREAKOUT_CONTINUATION", candle_time="2026-12-02 13:55:00",
    )
    assert len(shadow_b.open_positions) == 2

    now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)
    df_h1 = _make_h1_spot_df(end_ts="2026-12-02 14:00:00")
    df_m5 = _make_m5_web_spot_df(end_ts="2026-12-02 14:00:00")
    df_m5.loc[df_m5.index[-1], "low"] = 3594.0
    df_m5.loc[df_m5.index[-1], "close"] = 3594.5
    hold_sig = CandidateSignal(
        strategy_name="TREND_FOLLOWING_CTA", action="HOLD",
        entry=3594.5, sl=3594.5, tp1=3594.5, tp2=3594.5, be_trigger=3594.5,
        risk_reward="1:1", risk_pips=0.0, confidence=50.0, rationale="HOLD", bar_time="2026-12-02 14:00:00",
    )
    _patch_clean_env_for_cycle(monkeypatch, df_h1, hold_sig, now_dt)

    res = alt.process_scanner_cycle(
        df=df_m5, mgr=mgr, broker_inst=live_b, shadow_broker_inst=shadow_b,
        risk_gov=rg, journal=journal, now_utc=now_dt, send_notifications=False,
    )
    assert len(res["closed_positions"]) == 2
    assert rg.consecutive_losses == 2
    assert mgr.state["consecutive_losses"] == 2
    assert mgr.state["daily_loss_R"] > 1.9
    resolved = [
        json.loads(line) for line in journal.journal_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("event") == "TRADE_RESOLVED"
    ]
    assert {r["signal_id"] for r in resolved} == {"sig_multi_1", "sig_multi_2"}
    assert {r["strategy_name"] for r in resolved} == {"TREND_FOLLOWING_CTA", "SESSION_BREAKOUT_CONTINUATION"}


# ---------------------------------------------------------------------------
# F3: SignalJournal Correlation & Shadow Logging
# ---------------------------------------------------------------------------


def test_f3_shadow_signal_journal_correlation_and_edge_throttle(tmp_path, monkeypatch):
    mgr = _make_isolated_mgr(tmp_path)
    live_b, shadow_b = _make_isolated_brokers(tmp_path, live_eq=40.68, shadow_eq=5000.0)
    journal = SignalJournal(journal_file=tmp_path / "signal_journal.jsonl")
    rg = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0, consecutive_loss_limit=20, max_daily_losses_R=20.0, use_empirical_trap_hours=True)

    now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)
    df_h1 = _make_h1_spot_df(end_ts="2026-12-02 14:00:00")
    df_m5 = _make_m5_web_spot_df(end_ts="2026-12-02 14:00:00")
    sig = CandidateSignal(
        strategy_name="TREND_FOLLOWING_CTA", action="BUY",
        entry=3606.0, sl=3601.0, tp1=3614.0, tp2=3620.0, be_trigger=3610.0,
        risk_reward="1:1.6", risk_pips=50.0, confidence=75.0, rationale="Test CTA", bar_time="2026-12-02 14:00:00",
    )
    _patch_clean_env_for_cycle(monkeypatch, df_h1, sig, now_dt)

    # Cycle 1: Shadow order opens and SignalJournal logs TRADE / PENDING with real strategy
    res1 = alt.process_scanner_cycle(
        df=df_m5, mgr=mgr, broker_inst=live_b, shadow_broker_inst=shadow_b,
        risk_gov=rg, journal=journal, now_utc=now_dt, send_notifications=False,
    )
    pos = res1["executed_pos"]
    assert pos is not None
    assert pos.signal_id == res1["signal_id"]
    assert pos.strategy_name == "TREND_FOLLOWING_CTA"

    records1 = [json.loads(line) for line in journal.journal_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records1) == 1
    assert records1[0]["final_action"] == "TRADE"
    assert records1[0]["resolution_status"] == "PENDING"
    assert records1[0]["strategy_name"] == "TREND_FOLLOWING_CTA"
    assert records1[0]["signal_id"] == pos.signal_id

    # Cycle 2 (next M5 candle): Price drops below SL -> closes shadow position and logs real TRADE_RESOLVED
    next_dt = now_dt + timedelta(minutes=5)
    df_m5_next = _make_m5_web_spot_df(end_ts="2026-12-02 14:05:00")
    df_m5_next.loc[df_m5_next.index[-1], "low"] = 3598.0
    df_m5_next.loc[df_m5_next.index[-1], "close"] = 3599.0

    res2 = alt.process_scanner_cycle(
        df=df_m5_next, mgr=mgr, broker_inst=live_b, shadow_broker_inst=shadow_b,
        risk_gov=rg, journal=journal, now_utc=next_dt, send_notifications=False,
    )
    assert len(res2["closed_positions"]) == 1
    records2 = [json.loads(line) for line in journal.journal_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    resolved = [r for r in records2 if r.get("event") == "TRADE_RESOLVED"]
    assert len(resolved) == 1
    assert resolved[0]["signal_id"] == pos.signal_id
    assert resolved[0]["strategy_name"] == "TREND_FOLLOWING_CTA"
    assert resolved[0]["outcome"] == "LOSS"
    assert resolved[0]["exit_price"] == pytest.approx(3600.95, abs=1e-2)
    assert resolved[0]["net_pnl_usd"] < 0
    assert resolved[0]["net_R"] < -0.5

    # Log 4 more negative-R resolutions via journal -> get_strategy_edge_throttle activates 0.5x
    for i in range(4):
        sid = journal.log_signal_decision(
            "TREND_FOLLOWING_CTA", "BUY", 3606.0, 3601.0, 3614.0, 3620.0,
            50.0, 0.65, 0.25, "TAKE", True, 0.05, 25.0,
        )
        journal.log_trade_resolution(sid, "LOSS", 3601.0, -25.0, -1.0, strategy_name="TREND_FOLLOWING_CTA")
    assert alt.get_strategy_edge_throttle("TREND_FOLLOWING_CTA", journal_path=journal.journal_file) == 0.5


# ---------------------------------------------------------------------------
# F4: BrokerPosition Persistence, R-Multiple Integrity & SELL Ledger Fix
# ---------------------------------------------------------------------------


def test_f4_tp1_hit_initial_risk_dist_persistence_and_r_multiple_integrity(tmp_path):
    trades_csv = tmp_path / "trades.csv"
    ledger_csv = tmp_path / "ledger.csv"

    b1 = OctaBrokerAdapter(
        initial_demo_equity=1000.0,
        mode="SHADOW_DEMO",
        csv_file=trades_csv,
        ledger_file=ledger_csv,
        partial_tp1=True,
    )
    pos = b1.execute_order(
        side="BUY",
        lots=0.02,
        current_price=3600.00,
        sl=3595.00,
        tp1=3608.00,
        tp2=3615.00,
        signal_id="sig_f4_1",
        strategy_name="SESSION_BREAKOUT_CONTINUATION",
        candle_time="2026-12-02 10:00:00",
    )
    assert pos is not None
    assert pos.initial_lots == 0.02
    assert pos.initial_risk_dist == pytest.approx(pos.open_price - 3595.00, abs=1e-4)

    # Candle 1 hits TP1 -> 50% partial close, sl moves to open_price, tp1_hit=True
    b1.on_tick(high=3609.00, low=3600.00, close=3608.00, candle_time="2026-12-02 10:05:00")
    assert b1.open_positions[pos.ticket].tp1_hit is True
    assert b1.open_positions[pos.ticket].sl == pos.open_price
    assert b1.open_positions[pos.ticket].lots == 0.01

    # Restart adapter from disk -> verify all F4 fields survive
    b2 = OctaBrokerAdapter(
        initial_demo_equity=1000.0,
        mode="SHADOW_DEMO",
        csv_file=trades_csv,
        ledger_file=ledger_csv,
        partial_tp1=True,
    )
    restored = b2.open_positions[pos.ticket]
    assert restored.tp1_hit is True
    assert restored.initial_risk_dist == pytest.approx(pos.initial_risk_dist, abs=1e-4)
    assert restored.initial_lots == 0.02
    assert restored.signal_id == "sig_f4_1"
    assert restored.strategy_name == "SESSION_BREAKOUT_CONTINUATION"
    assert restored.open_candle_time == "2026-12-02 10:00:00"
    assert restored.be_candle_time == "2026-12-02 10:05:00"

    # Candle 2 hits TP2 -> pnl_R must use initial_risk_dist (~2.79R), NOT 0.50 floor (~29R)
    b2.on_tick(high=3616.00, low=3607.00, close=3615.00, candle_time="2026-12-02 10:10:00")
    assert len(b2.last_closed_positions) == 1
    closed = b2.last_closed_positions[0]
    assert closed.close_reason == "TAKE_PROFIT_2"
    expected_one_r = pos.initial_risk_dist * 0.01 * 100.0
    expected_pnl_r = round(closed.pnl_usd / expected_one_r, 3)
    assert closed.pnl_R == pytest.approx(expected_pnl_r, abs=1e-3)
    assert 2.0 < closed.pnl_R < 4.0


def test_f4_sell_partial_tp1_ledger_logs_sell_and_legacy_csv_backward_compat(tmp_path):
    trades_csv = tmp_path / "sell_trades.csv"
    ledger_csv = tmp_path / "sell_ledger.csv"

    b = OctaBrokerAdapter(
        initial_demo_equity=1000.0,
        mode="SHADOW_DEMO",
        csv_file=trades_csv,
        ledger_file=ledger_csv,
        partial_tp1=True,
    )
    pos = b.execute_order(
        side="SELL", lots=0.02, current_price=3600.00, sl=3605.00, tp1=3592.00, tp2=3585.00,
    )
    assert pos is not None
    b.on_tick(high=3600.00, low=3591.00, close=3592.00)
    partial_rows = [r for r in b.get_ledger_history() if r["event_type"] == "PARTIAL_TP1"]
    assert len(partial_rows) == 1
    assert "SELL" in partial_rows[0]["description"]
    assert "BUY" not in partial_rows[0]["description"]

    # Legacy 13-col open_positions CSV loads without quarantine
    leg_trades = tmp_path / "legacy_trades.csv"
    leg_open = tmp_path / "legacy_trades_open_positions.csv"
    with open(leg_open, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "ticket", "symbol", "side", "lots", "open_price", "open_time",
            "sl", "tp1", "tp2", "be_active", "status", "execution_type", "max_hold_hours",
        ])
        w.writerow([
            "OCTA_LEGACY_1", "XAUUSD", "BUY", "0.01", "3600.00", "2026-12-01 10:00:00",
            "3595.00", "3608.00", "3615.00", "False", "OPEN", "PAPER_SIMULATION", "",
        ])
    b_leg = OctaBrokerAdapter(initial_demo_equity=1000.0, mode="SHADOW_DEMO", csv_file=leg_trades)
    assert b_leg.is_positions_corrupted is False
    assert "OCTA_LEGACY_1" in b_leg.open_positions
    assert b_leg.open_positions["OCTA_LEGACY_1"].initial_risk_dist == pytest.approx(5.0, abs=1e-4)


# ---------------------------------------------------------------------------
# F5: on_tick Candle Deduplication
# ---------------------------------------------------------------------------


def test_f5_on_tick_candle_dedup_and_same_candle_be_protection(tmp_path):
    trades_csv = tmp_path / "dedup_trades.csv"
    b = OctaBrokerAdapter(initial_demo_equity=1000.0, mode="SHADOW_DEMO", csv_file=trades_csv, partial_tp1=False)

    pos = b.execute_order(
        side="BUY", lots=0.01, current_price=2600.00, sl=2595.50, tp1=2620.00, tp2=2630.00,
        signal_id="sig_dedup", strategy_name="TREND_FOLLOWING_CTA", candle_time="2026-12-04 10:00:00",
    )
    assert pos is not None

    # Same opening candle -> position MUST NOT be evaluated or stopped out
    evs_open = b.on_tick(high=2605.00, low=2590.00, close=2592.00, candle_time="2026-12-04 10:00:00")
    assert evs_open == []
    assert pos.ticket in b.open_positions

    # Next candle T1 triggers BE
    evs_t1 = b.on_tick(high=2605.00, low=2599.50, close=2601.00, candle_time="2026-12-04 10:05:00")
    assert len(evs_t1) == 1
    assert b.open_positions[pos.ticket].be_active is True
    assert b.open_positions[pos.ticket].sl == pos.open_price

    # Polling T1 again (in-memory AND after simulated restart) MUST NOT trigger BE exit on T1
    evs_t1_dup = b.on_tick(high=2605.00, low=2599.50, close=2601.00, candle_time="2026-12-04 10:05:00")
    assert evs_t1_dup == []
    assert b.last_closed_positions == []

    b_restart = OctaBrokerAdapter(initial_demo_equity=1000.0, mode="SHADOW_DEMO", csv_file=trades_csv, partial_tp1=False)
    evs_t1_restart = b_restart.on_tick(high=2605.00, low=2599.50, close=2601.00, candle_time="2026-12-04 10:05:00")
    assert evs_t1_restart == []
    assert pos.ticket in b_restart.open_positions

    # Next candle T2 with low < open_price closes at BREAK_EVEN
    evs_t2 = b_restart.on_tick(high=2601.00, low=2599.50, close=2600.00, candle_time="2026-12-04 10:10:00")
    assert len(evs_t2) == 1
    assert len(b_restart.last_closed_positions) == 1
    assert b_restart.last_closed_positions[0].close_reason == "BREAK_EVEN"
    assert b_restart.last_closed_positions[0].signal_id == "sig_dedup"


def test_f5_scanner_cycle_deduplicates_on_tick_and_update_from_candle(tmp_path, monkeypatch):
    mgr = _make_isolated_mgr(tmp_path)
    live_b, shadow_b = _make_isolated_brokers(tmp_path, live_eq=40.68, shadow_eq=5000.0)
    journal = SignalJournal(journal_file=tmp_path / "journal.jsonl")
    rg = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0, use_empirical_trap_hours=True)

    now_dt = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)
    df_h1 = _make_h1_spot_df(end_ts="2026-12-02 14:00:00")
    df_m5 = _make_m5_web_spot_df(end_ts="2026-12-02 14:00:00")
    sig = CandidateSignal(
        strategy_name="TREND_FOLLOWING_CTA", action="BUY",
        entry=3606.0, sl=3601.0, tp1=3614.0, tp2=3620.0, be_trigger=3610.0,
        risk_reward="1:1.6", risk_pips=50.0, confidence=75.0, rationale="Test CTA", bar_time="2026-12-02 14:00:00",
    )
    _patch_clean_env_for_cycle(monkeypatch, df_h1, sig, now_dt)

    tick_calls = {"shadow": 0, "mgr": 0}
    orig_shadow_tick = shadow_b.on_tick
    orig_mgr_update = mgr.update_from_candle

    def spy_shadow_tick(*a, **kw):
        tick_calls["shadow"] += 1
        return orig_shadow_tick(*a, **kw)

    def spy_mgr_update(*a, **kw):
        tick_calls["mgr"] += 1
        return orig_mgr_update(*a, **kw)

    monkeypatch.setattr(shadow_b, "on_tick", spy_shadow_tick)
    monkeypatch.setattr(mgr, "update_from_candle", spy_mgr_update)

    # First poll on 14:00:00 ticks once and opens shadow position
    res1 = alt.process_scanner_cycle(
        df=df_m5, mgr=mgr, broker_inst=live_b, shadow_broker_inst=shadow_b,
        risk_gov=rg, journal=journal, now_utc=now_dt, send_notifications=False,
    )
    assert res1["ticked"] is True
    assert res1["executed_pos"] is not None
    assert tick_calls == {"shadow": 1, "mgr": 1}

    # Repeated 28s polls on the same 14:00:00 bar (even with SL-breaching low) must NOT re-tick!
    df_m5_poll2 = df_m5.copy()
    df_m5_poll2.loc[df_m5_poll2.index[-1], "low"] = 3590.0
    for _ in range(3):
        res_dup = alt.process_scanner_cycle(
            df=df_m5_poll2, mgr=mgr, broker_inst=live_b, shadow_broker_inst=shadow_b,
            risk_gov=rg, journal=journal, now_utc=now_dt + timedelta(seconds=28), send_notifications=False,
        )
        assert res_dup["ticked"] is False
    assert tick_calls == {"shadow": 1, "mgr": 1}
    assert len(shadow_b.open_positions) == 1


# ---------------------------------------------------------------------------
# M1 Iteration 2 Regression Tests (Challenger r1 Bugs #1, #2, #3)
# ---------------------------------------------------------------------------


def test_f2_f4_same_bar_conservative_be_tp2_preserves_risk_breakers(tmp_path):
    # 1. BUY runner after PARTIAL_TP1 hits both BE SL and TP2 on same bar
    b_buy = OctaBrokerAdapter(
        initial_demo_equity=1000.0,
        mode="SHADOW_DEMO",
        csv_file=tmp_path / "buy_cons.csv",
        ledger_file=tmp_path / "buy_cons_ledger.csv",
        partial_tp1=True,
    )
    pos_buy = b_buy.execute_order(
        side="BUY", lots=0.02, current_price=2650.00, sl=2645.00, tp1=2657.50, tp2=2665.00,
        signal_id="sig_cons_buy", strategy_name="TREND_FOLLOWING_CTA", candle_time="2026-12-02 10:00:00",
    )
    assert pos_buy is not None
    b_buy.on_tick(high=2658.00, low=2650.00, close=2657.50, candle_time="2026-12-02 10:05:00")
    assert b_buy.open_positions[pos_buy.ticket].be_active is True
    assert b_buy.open_positions[pos_buy.ticket].sl == pos_buy.open_price

    # Wide candle touches both BE SL (open_price) and TP2 (2665.00)
    b_buy.on_tick(high=2666.00, low=2649.00, close=2660.00, candle_time="2026-12-02 10:10:00")
    assert len(b_buy.last_closed_positions) == 1
    closed_buy = b_buy.last_closed_positions[0]
    assert closed_buy.close_reason == "BREAK_EVEN (Conservative)"
    assert closed_buy.pnl_usd == pytest.approx(-0.05, abs=1e-2)

    mgr = _make_isolated_mgr(tmp_path, "cons_state.json")
    rg = RiskGovernor(max_risk_pct=1.0, consecutive_loss_limit=3)
    now_dt = datetime(2026, 12, 2, 10, 10, tzinfo=timezone.utc)
    rg.consecutive_losses = 2
    mgr.state["consecutive_losses"] = 2
    mgr.state["risk_breaker_date_utc"] = now_dt.strftime("%Y-%m-%d")

    alt.record_closed_position_risk(closed_buy, mgr, rg, now_utc=now_dt)
    assert rg.consecutive_losses == 0
    assert mgr.state["consecutive_losses"] == 0
    assert mgr.state["daily_loss_R"] == 0.0

    recon_daily, recon_consec = alt.reconstruct_risk_breakers_from_positions([closed_buy], now_utc=now_dt)
    assert recon_daily == 0.0
    assert recon_consec == 0

    # 2. SELL runner after PARTIAL_TP1 hits both BE SL and TP2 on same bar
    b_sell = OctaBrokerAdapter(
        initial_demo_equity=1000.0,
        mode="SHADOW_DEMO",
        csv_file=tmp_path / "sell_cons.csv",
        ledger_file=tmp_path / "sell_cons_ledger.csv",
        partial_tp1=True,
    )
    pos_sell = b_sell.execute_order(
        side="SELL", lots=0.02, current_price=2650.00, sl=2655.00, tp1=2642.50, tp2=2635.00,
        signal_id="sig_cons_sell", strategy_name="TREND_FOLLOWING_CTA", candle_time="2026-12-02 11:00:00",
    )
    assert pos_sell is not None
    b_sell.on_tick(high=2650.00, low=2642.00, close=2642.50, candle_time="2026-12-02 11:05:00")
    assert b_sell.open_positions[pos_sell.ticket].be_active is True
    assert b_sell.open_positions[pos_sell.ticket].sl == pos_sell.open_price

    b_sell.on_tick(high=2651.00, low=2634.00, close=2640.00, candle_time="2026-12-02 11:10:00")
    assert len(b_sell.last_closed_positions) == 1
    closed_sell = b_sell.last_closed_positions[0]
    assert closed_sell.close_reason == "BREAK_EVEN (Conservative)"
    assert closed_sell.pnl_usd == pytest.approx(-0.05, abs=1e-2)
    recon_s_daily, recon_s_consec = alt.reconstruct_risk_breakers_from_positions([closed_sell], now_utc=now_dt)
    assert recon_s_daily == 0.0
    assert recon_s_consec == 0


def test_f4_legacy_16col_closed_csv_lazy_migration_and_reports_untouched(tmp_path):
    from src.broker_adapter import DEMO_TRADES_CSV

    # Instantiating OctaBrokerAdapter with default reports/octa_demo_trades.csv must NOT mutate it
    before_bytes = DEMO_TRADES_CSV.read_bytes() if DEMO_TRADES_CSV.exists() else None
    ro_adapter = OctaBrokerAdapter(initial_demo_equity=40.68, mode="SHADOW_DEMO")
    assert ro_adapter is not None
    if before_bytes is not None:
        assert DEMO_TRADES_CSV.read_bytes() == before_bytes

    # Seed legacy 16-col closed CSV and legacy 13-col open CSV
    trades_csv = tmp_path / "trades.csv"
    open_csv = tmp_path / "trades_open_positions.csv"
    with open(trades_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "ticket", "open_time", "close_time", "symbol", "side", "lots",
            "open_price", "close_price", "sl", "tp1", "tp2",
            "pnl_usd", "pnl_pips", "pnl_R", "close_reason", "account_equity",
        ])
        w.writerow([
            "OCTA_OLD_1", "2026-11-17 04:00:00", "2026-11-17 04:20:00", "XAUUSD", "BUY", "0.01",
            "3875.00", "3870.00", "3870.05", "3882.00", "3888.00",
            "-5.00", "-50.0", "-1.0", "STOP_LOSS", "35.68",
        ])
    with open(open_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "ticket", "symbol", "side", "lots", "open_price", "open_time",
            "sl", "tp1", "tp2", "be_active", "status", "execution_type", "max_hold_hours",
        ])
        w.writerow([
            "OCTA_OPEN_LEG", "XAUUSD", "BUY", "0.02", "2650.00", "2026-12-01 10:00:00",
            "2645.00", "2657.50", "2665.00", "False", "OPEN", "PAPER_SIMULATION", "",
        ])

    b1 = OctaBrokerAdapter(initial_demo_equity=1000.0, mode="SHADOW_DEMO", csv_file=trades_csv, partial_tp1=True)
    # Read-only __init__ must NOT rewrite trades_csv yet
    with open(trades_csv, "r", encoding="utf-8") as f:
        assert len(next(csv.reader(f))) == 16

    # Also open a full 21-col tracked order so signal_id & strategy_name are tested across restart
    pos2 = b1.execute_order(
        side="BUY", lots=0.02, current_price=2650.00, sl=2645.00, tp1=2657.50, tp2=2665.00,
        signal_id="sig_leg_2", strategy_name="VWAP_REVERSION", candle_time="2026-12-02 10:00:00",
    )
    assert pos2 is not None

    # Close both positions on next candle -> triggers lazy CSV schema migration before appending
    b1.on_tick(high=2651.00, low=2644.00, close=2644.50, candle_time="2026-12-02 10:05:00")
    assert len(b1.open_positions) == 0

    with open(trades_csv, "r", encoding="utf-8") as f:
        header = next(csv.reader(f))
        assert len(header) == 21

    # Restart adapter and verify all fields survived
    b2 = OctaBrokerAdapter(initial_demo_equity=1000.0, mode="SHADOW_DEMO", csv_file=trades_csv, partial_tp1=True)
    assert len(b2.closed_positions) == 3

    legacy_closed = b2.closed_positions[0]
    assert legacy_closed.ticket == "OCTA_OLD_1"
    assert legacy_closed.execution_type == "PAPER_SIMULATION"
    assert legacy_closed.initial_lots == pytest.approx(0.01, abs=1e-4)
    assert legacy_closed.initial_risk_dist == pytest.approx(0.0, abs=1e-4)

    migrated_open_closed = b2.closed_positions[1]
    assert migrated_open_closed.ticket == "OCTA_OPEN_LEG"
    assert migrated_open_closed.initial_risk_dist == pytest.approx(5.0, abs=1e-4)
    assert migrated_open_closed.initial_lots == pytest.approx(0.02, abs=1e-4)
    assert migrated_open_closed.execution_type == "PAPER_SIMULATION"

    new_closed = b2.closed_positions[2]
    assert new_closed.ticket == pos2.ticket
    assert new_closed.signal_id == "sig_leg_2"
    assert new_closed.strategy_name == "VWAP_REVERSION"
    assert new_closed.initial_lots == pytest.approx(0.02, abs=1e-4)
    assert new_closed.initial_risk_dist == pytest.approx(pos2.initial_risk_dist, abs=1e-4)
    assert new_closed.execution_type == "PAPER_SIMULATION"


def test_f1_parse_positive_float_env_rejects_non_finite_and_invalid(monkeypatch):
    for bad in ("inf", "-inf", "Infinity", "nan", "NaN", "-5.0", "0", "0.0", "abc", ""):
        monkeypatch.setenv("TEST_POS_FLOAT_ENV", bad)
        assert alt._parse_positive_float_env("TEST_POS_FLOAT_ENV", 40.68) == pytest.approx(40.68)

    monkeypatch.setenv("TEST_POS_FLOAT_ENV", "250.75")
    assert alt._parse_positive_float_env("TEST_POS_FLOAT_ENV", 40.68) == pytest.approx(250.75)
