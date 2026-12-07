from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import pytest

from src import live_data
from src.broker_adapter import OctaBrokerAdapter
from src.feature_pipeline import FEATURE_COLUMNS
from src.ml_meta_filter import MLMetaFilter
from src.risk_governor import RiskGovernor
from tests_e2e.conftest import (
    FakeHTTPResponse,
    FakeTelegramRouter,
    StopServiceLoop,
    build_constant_prob_ensemble,
    freeze_alt_now,
    install_fake_time,
    make_h1_candles,
    make_m5_for_m15_breakout_candles,
    make_m5_pullback_candles,
    make_training_dataset,
)


@pytest.mark.tier4
def test_t4_scenario1_full_shadow_to_close_lifecycle_on_aligned_account(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    sb = isolated_e2e_env["shadow_broker"]

    # 1. On $40.68 live broker (and $40.68 shadow check), verify $5000 shadow lot cannot land on $40.68 ledger
    ens = build_constant_prob_ensemble(tmp_path / "models/t4_s1.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", MLMetaFilter(model_path=ens, require_calibration=True))
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5_t0 = make_m5_pullback_candles(300, 2650.0, "BUY", end_time=datetime(2026, 12, 2, 8, 35, 0), data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5_t0)

    s_40 = alt.analyze_with_6_master_upgrades(df_m5_t0, alt.ProductionRuntimeManager())
    assert s_40["risk_approved"] is False
    assert broker.equity == pytest.approx(40.68, abs=0.01)

    # 2. Run multi-poll shadow lifecycle on isolated $5000 shadow_broker while $40.68 live broker stays untouched
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    # Poll 1 (08:35): opens BUY trade on shadow_broker
    # Poll 2 (08:35): same bar -> deduplicated on_tick (even with extreme low spike)
    # Poll 3 (08:40): next bar -> reaches BE threshold (+8.0) and stays open
    # Poll 4 (08:45): next bar -> hits TP1 (~2659.85) partial close
    # Poll 5 (08:50): next bar -> hits TP2 (~2668.30) and closes runner
    df_m5_t0_dup = df_m5_t0.copy()
    df_m5_t0_dup.loc[df_m5_t0_dup.index[-1], "low"] = 2600.0

    df_m5_t1 = df_m5_t0.copy()
    df_m5_t1["timestamp"] = df_m5_t1["timestamp"] + timedelta(minutes=5)
    df_m5_t1.loc[df_m5_t1.index[-1], "high"] = 2657.0
    df_m5_t1.loc[df_m5_t1.index[-1], "low"] = 2649.5
    df_m5_t1.loc[df_m5_t1.index[-1], "close"] = 2656.0

    df_m5_t2 = df_m5_t1.copy()
    df_m5_t2["timestamp"] = df_m5_t2["timestamp"] + timedelta(minutes=5)
    df_m5_t2.loc[df_m5_t2.index[-1], "high"] = 2665.0
    df_m5_t2.loc[df_m5_t2.index[-1], "low"] = 2655.0
    df_m5_t2.loc[df_m5_t2.index[-1], "close"] = 2664.0

    df_m5_t3 = df_m5_t2.copy()
    df_m5_t3["timestamp"] = df_m5_t3["timestamp"] + timedelta(minutes=5)
    df_m5_t3.loc[df_m5_t3.index[-1], "high"] = 2675.0
    df_m5_t3.loc[df_m5_t3.index[-1], "low"] = 2662.0
    df_m5_t3.loc[df_m5_t3.index[-1], "close"] = 2674.0

    m5_sequence = [df_m5_t0, df_m5_t0_dup, df_m5_t1, df_m5_t2, df_m5_t3]
    idx = {"i": 0}

    def _fetch(sym, tf="M5", bars=100, **kw):
        if tf == "H1":
            return df_h1
        pos_i = min(idx["i"], len(m5_sequence) - 1)
        idx["i"] += 1
        return m5_sequence[pos_i]

    monkeypatch.setattr(alt, "fetch_live_candles", _fetch)
    router = FakeTelegramRouter(stop_after_empty=5)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=5, step_sec=30.0)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert len(broker.open_positions) == 0
    assert broker.equity == pytest.approx(40.68, abs=0.01)
    assert len(sb.open_positions) == 0
    assert len(sb.closed_positions) == 1
    closed = sb.closed_positions[0]
    assert closed.pnl_usd > 0
    assert 0.5 <= closed.pnl_R <= 3.0  # Real R-multiple from initial_risk_dist (not 0.50 fallback)
    assert alt.risk_governor.consecutive_losses == 0

    jrecords = [json.loads(l) for l in isolated_e2e_env["journal"].journal_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    decs = [r for r in jrecords if r.get("final_action") == "TRADE"]
    ress = [r for r in jrecords if r.get("event") == "TRADE_RESOLVED"]
    assert len(decs) >= 1
    assert len(ress) == 1
    assert ress[0]["signal_id"] == decs[0]["signal_id"]
    assert ress[0]["net_pnl_usd"] == pytest.approx(closed.pnl_usd, abs=0.01)
    assert ress[0]["net_R"] == pytest.approx(closed.pnl_R, abs=0.001)

    # Restart reconciliation on shadow_broker
    sb_restart = OctaBrokerAdapter(initial_demo_equity=5000.0, mode="SHADOW_DEMO", csv_file=sb.csv_file, ledger_file=sb.ledger_file)
    ok, bal, _ = sb_restart.reconcile_ledger()
    assert ok is True
    assert bal == pytest.approx(sb.equity, abs=0.01)


@pytest.mark.tier4
def test_t4_scenario2_consecutive_losses_and_2R_daily_breaker_across_restart(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(1959.32, "Seed 2000")

    ens = build_constant_prob_ensemble(tmp_path / "models/t4_s2.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", MLMetaFilter(model_path=ens, require_calibration=True))
    today = datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc)
    freeze_alt_now(monkeypatch, alt, today)

    # Close 3 losing trades today -> triggers both 2R daily loss breaker and 3-loss cooldown
    for k in range(3):
        sid = isolated_e2e_env["journal"].log_signal_decision(
            "H1_TREND_M5_PULLBACK", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.72, 0.30, "TAKE", True, 0.01, 10.0
        )
        pos = broker.execute_order(
            "BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0,
            signal_id=sid, strategy_name="H1_TREND_M5_PULLBACK", candle_time=f"2026-12-02 08:{10 + k*5:02d}:00",
        )
        assert pos is not None
        broker.on_tick(2650.5, 2635.0, 2636.0, now_utc=today, candle_time=f"2026-12-02 08:{15 + k*5:02d}:00")
        closed = broker.closed_positions[-1]
        alt.risk_governor.record_trade_result(closed.pnl_usd)
        isolated_e2e_env["journal"].log_trade_resolution(sid, "SL_LOSS", closed.close_price, closed.pnl_usd, closed.pnl_R, strategy_name=closed.strategy_name)

    # Simulate process restart: fresh OctaBrokerAdapter + fresh RiskGovernor + fresh RuntimeManager
    b2 = OctaBrokerAdapter(initial_demo_equity=40.68, partial_tp1=True, csv_file=broker.csv_file, ledger_file=broker.ledger_file)
    g2 = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0, use_empirical_trap_hours=True)
    monkeypatch.setattr(alt, "broker", b2)
    monkeypatch.setattr(alt, "risk_governor", g2)

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    setup = alt.analyze_with_6_master_upgrades(df_m5, alt.ProductionRuntimeManager())
    assert setup["risk_approved"] is False
    assert setup["predictive_signal"]["risk_approved"] is False


@pytest.mark.tier4
def test_t4_scenario3_web_fallback_sub3000_m15_resampling_to_m15_ml_gating(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(1959.32, "Seed 2000")

    ens = build_constant_prob_ensemble(tmp_path / "models/t4_s3.pkl", prob=0.62)
    flt = MLMetaFilter(model_path=ens, require_calibration=True)
    eval_calls = []
    orig_eval = flt.evaluate_candidate

    def _spy_eval(*args, **kwargs):
        df_arg = kwargs.get("df_m5") if "df_m5" in kwargs else args[2]
        eval_calls.append((kwargs.get("strategy_name", ""), df_arg.copy(), kwargs.get("reward_to_risk")))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(flt, "evaluate_candidate", _spy_eval)
    monkeypatch.setattr(alt, "meta_filter", flt)
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 40, 0, tzinfo=timezone.utc))

    # Build H1 (range=1mo) Yahoo HTTP stub + M5 web feed at $2650 with 2 trailing incomplete bars
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    h1_ts = [now_h - timedelta(hours=i) for i in range(150, 0, -1)]
    h1_epochs = [int(t.replace(tzinfo=timezone.utc).timestamp()) for t in h1_ts]
    h1_closes = [round(2600.0 + i * 0.4, 2) for i in range(150)]
    h1_payload = {
        "chart": {"result": [{"meta": {"regularMarketPrice": 2655.0, "regularMarketTime": h1_epochs[-1]}, "timestamp": h1_epochs, "indicators": {"quote": [{"open": h1_closes, "high": [c + 1.0 for c in h1_closes], "low": [c - 1.0 for c in h1_closes], "close": h1_closes, "volume": [500.0] * 150}]}}]}
    }

    urls = []

    class _Sess:
        def get(self, url, timeout=5, **kw):
            urls.append(url)
            if "yahoo" in url:
                return FakeHTTPResponse(h1_payload, 200)
            if "swissquote" in url:
                return FakeHTTPResponse([{"spreadProfilePrices": [{"bid": 2655.8, "ask": 2656.2}]}], 200)
            return FakeHTTPResponse({}, 404)

    monkeypatch.setattr(live_data, "get_web_session", lambda: _Sess())
    df_h1_live = live_data.fetch_live_candles("XAUUSD", "H1", bars=220)
    assert any("range=1mo" in u for u in urls)
    assert not df_h1_live.empty

    df_m5_base = make_m5_for_m15_breakout_candles(100, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    last_ts = pd.to_datetime(df_m5_base["timestamp"].iloc[-1])
    trailing_incomplete = df_m5_base.iloc[-2:].copy()
    trailing_incomplete["timestamp"] = [last_ts + timedelta(minutes=5), last_ts + timedelta(minutes=10)]
    df_m5_full = pd.concat([df_m5_base, trailing_incomplete], ignore_index=True)

    # Align H1 timestamps with synthetic M5 for clean merge_asof
    df_h1_aligned = make_h1_candles(120, 2650.0, "bull", end_time=datetime(2026, 12, 2, 8, 0, 0), data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1_aligned)

    setup = alt.analyze_with_6_master_upgrades(df_m5_full, alt.ProductionRuntimeManager())
    ps = setup["predictive_signal"]
    assert ps is not None
    assert ps["strategy"] == "SESSION_BREAKOUT_CONTINUATION"
    assert ps["action"] == "BUY"
    assert setup["price"] < 3000.0
    # Verify M15 completeness (100 bars, trailing 2-bar incomplete bucket dropped) and M15 dispatch to ML filter
    m15_calls = [c for c in eval_calls if c[0] == "SESSION_BREAKOUT_CONTINUATION"]
    assert len(m15_calls) == 1
    strat_name, passed_df, rr = m15_calls[0]
    assert strat_name == "SESSION_BREAKOUT_CONTINUATION"
    assert len(passed_df) == 100
    assert rr == pytest.approx(1.8, abs=0.05)


@pytest.mark.tier4
def test_t4_scenario4_hermetic_ml_training_calibration_to_live_inference_pipeline(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)

    metrics = tmm.train_and_deploy()
    ens_path = tmp_path / "models/xauusd_master_ensemble.pkl"
    rep_path = tmp_path / "reports/master_ensemble_production_report.json"
    assert ens_path.exists() and rep_path.exists()

    pkg = joblib.load(ens_path)
    assert pkg["feature_cols"] == FEATURE_COLUMNS
    assert pkg["xgb_model"].get_params()["scale_pos_weight"] > 0
    assert pkg["lgb_model"].get_params()["scale_pos_weight"] > 0
    assert metrics["test_samples"] > 0

    trained_filter = MLMetaFilter(model_path=ens_path, require_calibration=True)
    monkeypatch.setattr(alt, "meta_filter", trained_filter)
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))

    df_h1_live = make_h1_candles(120, 2650.0, "bull", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5_live = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1_live)

    setup = alt.analyze_with_6_master_upgrades(df_m5_live, alt.ProductionRuntimeManager())
    assert setup["ml_decision"] in ("TAKE", "ABSTAIN")
    assert 0.0 <= setup["ml_win_prob"] <= 1.0


@pytest.mark.tier4
def test_t4_scenario5_multi_chat_telegram_control_bot_and_live_scanner_security(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tcb = isolated_e2e_env["tcb"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    # Part A: Live Scanner Security
    updates_live = [[
        {"update_id": 1, "message": {"chat": {"id": 999999}, "text": "/end"}},
        {"update_id": 2, "callback_query": {"id": "cb_bad", "data": "cmd_pnl", "message": {"chat": {"id": 999999}}}},
        {"update_id": 3, "message": {"chat": {"id": 222}, "text": "/status"}},
        {"update_id": 4, "message": {"chat": {"id": 222}, "text": "/signal"}},
        {"update_id": 5, "callback_query": {"id": "cb_ok", "data": "cmd_pnl", "message": {"chat": {"id": 222}}}},
    ]]
    router_live = FakeTelegramRouter(updates_batches=updates_live, stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router_live.get)
    monkeypatch.setattr(alt.requests, "post", router_live.post)
    install_fake_time(monkeypatch, alt, timestamps=[0.0, 0.0, 0.0], max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert not any(str(m["chat_id"]) == "999999" for m in router_live.sent_messages)
    assert alt.ProductionRuntimeManager().is_alerts_enabled() is True
    msgs_222 = [m["text"] for m in router_live.sent_messages if str(m["chat_id"]) == "222"]
    assert len(msgs_222) >= 3
    status_msg = [m for m in msgs_222 if "ENGINE STATUS" in m][0]
    assert "Octa Real Verified" not in status_msg

    # Part B: Standalone Control Bot Security
    updates_ctrl = [[
        {"update_id": 10, "message": {"chat": {"id": 888888}, "text": "/start"}},
        {"update_id": 11, "callback_query": {"id": "cb_ctrl_ok", "data": "cmd_pnl", "message": {"chat": {"id": 222}}}},
    ]]
    router_ctrl = FakeTelegramRouter(updates_batches=updates_ctrl, stop_after_empty=0)
    monkeypatch.setattr(tcb.requests, "get", router_ctrl.get)
    monkeypatch.setattr(tcb.requests, "post", router_ctrl.post)
    monkeypatch.setattr(alt.requests, "get", router_ctrl.get)
    monkeypatch.setattr(alt.requests, "post", router_ctrl.post)

    with pytest.raises(StopServiceLoop):
        tcb.run_telegram_vip_bot()

    assert not any(str(m["chat_id"]) == "888888" for m in router_ctrl.sent_messages)
    assert any(str(m["chat_id"]) == "222" for m in router_ctrl.sent_messages)


@pytest.mark.tier4
def test_t4_scenario6_partial_tp1_sell_restart_recovery_be_close_and_edge_throttle(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    broker = isolated_e2e_env["broker"]
    journal = isolated_e2e_env["journal"]
    broker.record_deposit(1959.32, "Seed 2000")

    sid = journal.log_signal_decision(
        "LIQUIDITY_SWEEP_REVERSAL", "SELL", 2650.0, 2660.0, 2640.0, 2620.0, 100.0, 0.72, 0.55, "TAKE", True, 0.04, 40.0
    )
    pos = broker.execute_order(
        "SELL",
        0.04,
        2650.0,
        sl=2660.0,
        tp1=2640.0,
        tp2=2620.0,
        signal_id=sid,
        strategy_name="LIQUIDITY_SWEEP_REVERSAL",
        candle_time="2026-12-02 08:30:00",
    )
    assert pos is not None
    init_dist = pos.initial_risk_dist

    # Same-candle tick skipped
    assert broker.on_tick(2665.0, 2635.0, 2640.0, candle_time="2026-12-02 08:30:00") == []

    # Candle T1 hits TP1 -> 0.02 partial close with SELL ledger entry, tp1_hit=True, sl=open_price
    ev1 = broker.on_tick(2650.5, 2639.0, 2640.0, candle_time="2026-12-02 08:35:00")
    assert any("Partial" in e for e in ev1)
    partial_rows = [r for r in broker.get_ledger_history() if r["event_type"] == "PARTIAL_TP1"]
    assert len(partial_rows) == 1
    assert "SELL" in partial_rows[0]["description"]
    assert "BUY" not in partial_rows[0]["description"]

    # Restart broker from disk
    b2 = OctaBrokerAdapter(initial_demo_equity=40.68, partial_tp1=True, csv_file=broker.csv_file, ledger_file=broker.ledger_file)
    restored = b2.open_positions[pos.ticket]
    assert restored.tp1_hit is True
    assert restored.be_active is True
    assert restored.lots == 0.02
    assert restored.initial_risk_dist == pytest.approx(init_dist, abs=1e-4)

    # Candle T2 hits BE -> closes remaining 0.02 at BREAK_EVEN with R calculated from initial_risk_dist
    ev2 = b2.on_tick(restored.open_price + 1.0, restored.open_price - 1.0, restored.open_price, candle_time="2026-12-02 08:40:00")
    assert any("BREAK_EVEN" in e for e in ev2)
    closed = b2.closed_positions[-1]
    assert closed.close_reason == "BREAK_EVEN"
    assert abs(closed.pnl_R) <= 0.02

    journal.log_trade_resolution(closed.signal_id, "BE_EXIT", closed.close_price, closed.pnl_usd, closed.pnl_R, strategy_name=closed.strategy_name)
    # 1 BE trade should not throttle (and >= 5 wins/BE keeps throttle at 1.0)
    assert alt.get_strategy_edge_throttle("LIQUIDITY_SWEEP_REVERSAL", journal_path=journal.journal_file) == 1.0
