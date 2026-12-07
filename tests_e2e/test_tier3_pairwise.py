from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src import live_data
from src.broker_adapter import OctaBrokerAdapter
from src.feature_pipeline import compute_indicator_dataframe
from src.ml_meta_filter import MLMetaFilter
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


@pytest.mark.tier3
def test_t3_f1_x_f2_capital_sizing_with_daily_loss_and_consecutive_losses(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed 1000")
    sb_1000 = OctaBrokerAdapter(
        initial_demo_equity=1000.0,
        mode="SHADOW_DEMO",
        partial_tp1=True,
        csv_file=tmp_path / "t3_sb1000.csv",
        ledger_file=tmp_path / "t3_sbl1000.csv",
    )
    monkeypatch.setattr(alt, "shadow_broker", sb_1000)

    ens = build_constant_prob_ensemble(tmp_path / "models/t3_12.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", MLMetaFilter(model_path=ens, require_calibration=True))
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)
    mgr = alt.ProductionRuntimeManager()

    # Under 2 consecutive losses: still approved, sized to $1000 aligned shadow equity
    alt.risk_governor.consecutive_losses = 2
    s_ok = alt.analyze_with_6_master_upgrades(df_m5, mgr)
    assert s_ok["predictive_signal"]["risk_approved"] is True
    assert s_ok["predictive_signal"]["risk_usd"] <= 10.0

    # At 3 consecutive losses: shadow setup vetoed
    alt.risk_governor.consecutive_losses = 3
    s_veto = alt.analyze_with_6_master_upgrades(df_m5, mgr)
    assert s_veto["predictive_signal"]["risk_approved"] is False


@pytest.mark.tier3
def test_t3_f1_x_f3_aligned_shadow_order_logs_consistent_lot_and_risk_to_journal(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    sb = isolated_e2e_env["shadow_broker"]
    assert broker.equity == pytest.approx(40.68, abs=0.01)

    ens = build_constant_prob_ensemble(tmp_path / "models/t3_13.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", MLMetaFilter(model_path=ens, require_calibration=True))
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    router = FakeTelegramRouter(stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert len(broker.open_positions) == 0
    assert len(sb.open_positions) == 1
    pos = next(iter(sb.open_positions.values()))
    records = [json.loads(l) for l in isolated_e2e_env["journal"].journal_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    dec = records[0]
    assert dec["final_action"] == "TRADE"
    assert dec["approved_lot_size"] == pos.lots
    assert dec["risk_usd"] <= sb.equity * 0.01 + 0.01


@pytest.mark.tier3
def test_t3_f2_x_f4_broker_stop_loss_close_feeds_risk_governor_and_persists(isolated_e2e_env):
    broker = isolated_e2e_env["broker"]
    gov = isolated_e2e_env["risk_governor"]
    broker.record_deposit(959.32, "Seed")

    pos = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2670.0, tp2=2690.0, signal_id="sig_24", strategy_name="H1_TREND_M5_PULLBACK")
    assert pos is not None
    broker.on_tick(pos.open_price + 9.0, pos.open_price + 0.5, pos.open_price + 8.0)  # BE triggers (sl=open_price)
    # Manually simulate SL before BE or hit BE -> negative slippage -0.05 -> still negative pnl_usd!
    broker.on_tick(pos.open_price + 1.0, pos.open_price - 0.5, pos.open_price - 0.1)
    closed = broker.closed_positions[-1]
    assert closed.pnl_usd < 0
    assert abs(closed.pnl_R) < 0.02  # initial_risk_dist preserved!
    gov.record_trade_result(closed.pnl_usd)
    assert gov.consecutive_losses == 1

    reloaded = OctaBrokerAdapter(initial_demo_equity=40.68, csv_file=broker.csv_file, ledger_file=broker.ledger_file)
    assert len(reloaded.closed_positions) == 1
    assert reloaded.closed_positions[0].pnl_usd == pytest.approx(closed.pnl_usd, abs=0.01)


@pytest.mark.tier3
def test_t3_f3_x_f4_broker_position_signal_id_correlates_to_journal_resolution_and_throttle(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    broker = isolated_e2e_env["broker"]
    journal = isolated_e2e_env["journal"]
    broker.record_deposit(1959.32, "Seed")

    for idx in range(5):
        sid = journal.log_signal_decision("H1_TREND_M5_PULLBACK", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.70, 0.30, "TAKE", True, 0.01, 10.0)
        pos = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0, signal_id=sid, strategy_name="H1_TREND_M5_PULLBACK")
        assert pos is not None
        broker.on_tick(2651.0, 2635.0, 2636.0)
        closed = broker.closed_positions[-1]
        assert closed.signal_id == sid
        journal.log_trade_resolution(closed.signal_id, "SL_LOSS", closed.close_price, closed.pnl_usd, closed.pnl_R, strategy_name=closed.strategy_name)

    assert alt.get_strategy_edge_throttle("H1_TREND_M5_PULLBACK", journal_path=journal.journal_file) == 0.5


@pytest.mark.tier3
def test_t3_f4_x_f5_same_candle_open_and_be_dedup_preserve_initial_risk_dist(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=False, csv_file=tmp_path / "t345.csv", ledger_file=tmp_path / "t345l.csv")
    pos = b.execute_order("BUY", 0.02, 2650.0, sl=2640.0, tp1=2670.0, tp2=2690.0, candle_time="2026-12-02 08:30:00")
    assert pos is not None
    init_dist = pos.initial_risk_dist

    # T0 skipped
    assert b.on_tick(2675.0, 2635.0, 2670.0, candle_time="2026-12-02 08:30:00") == []
    # T1 triggers BE, second T1 poll deduped (does not close)
    ev1 = b.on_tick(pos.open_price + 9.0, pos.open_price + 0.5, pos.open_price + 8.0, candle_time="2026-12-02 08:35:00")
    assert any("Break-Even" in e for e in ev1)
    assert b.on_tick(pos.open_price + 9.0, pos.open_price - 1.0, pos.open_price, candle_time="2026-12-02 08:35:00") == []
    # T2 hits TP1 -> R computed from init_dist
    ev2 = b.on_tick(2671.0, pos.open_price + 1.0, 2670.0, candle_time="2026-12-02 08:40:00")
    assert any("TAKE_PROFIT_1" in e for e in ev2)
    closed = b.closed_positions[-1]
    assert closed.pnl_R == pytest.approx(round(closed.pnl_usd / (init_dist * 0.02 * 100.0), 3), abs=0.02)


@pytest.mark.tier3
def test_t3_f2_x_f5_deduped_on_tick_prevents_double_consecutive_loss_recording(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0, signal_id="sig_dedup", strategy_name="H1_TREND_M5_PULLBACK")
    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", end_time=datetime(2026, 12, 2, 8, 35, 0), data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5.loc[df_m5.index[-1], "low"] = 2635.0
    df_m5.loc[df_m5.index[-1], "close"] = 2636.0
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    router = FakeTelegramRouter(stop_after_empty=2)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=2, step_sec=30.0)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert alt.risk_governor.consecutive_losses == 1


@pytest.mark.tier3
def test_t3_f6_x_f11_incomplete_m15_dropped_before_m15_96bar_vwap_and_strategy(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    df_m5 = make_m5_for_m15_breakout_candles(n_m15=100, base_price=2650.0, side="BUY")
    # Append 2 forming M5 bars of an incomplete 15m bucket with wild spike price 2999.0
    last_ts = pd.to_datetime(df_m5["timestamp"].iloc[-1])
    extra = pd.DataFrame(
        {
            "timestamp": [last_ts + timedelta(minutes=5), last_ts + timedelta(minutes=10)],
            "open": [2990.0, 2995.0],
            "high": [3005.0, 3010.0],
            "low": [2985.0, 2990.0],
            "close": [2999.0, 3002.0],
            "volume": [900.0, 900.0],
            "tick_volume": [900.0, 900.0],
        }
    )
    df_with_incomplete = pd.concat([df_m5, extra], ignore_index=True)
    m15 = alt.resample_m5_to_m15(df_with_incomplete)
    assert len(m15) == 100
    m15_proc = compute_indicator_dataframe(m15, timeframe="M15")
    assert m15_proc["close"].iloc[-1] < 2700.0
    assert abs(m15_proc["session_vwap"].iloc[-1] - 2650.0) < 10.0


@pytest.mark.tier3
def test_t3_f7_x_f11_h1_range_1mo_feeds_causal_merge_asof_and_h1_cta(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    h1_ts = [now_h - timedelta(hours=i) for i in range(150, 0, -1)]
    epochs = [int(t.replace(tzinfo=timezone.utc).timestamp()) for t in h1_ts]
    # Strong steady uptrend so EMA50 > EMA200 and 12-bar momentum positive
    closes = [round(2580.0 + i * 0.6, 2) for i in range(150)]
    opens = [round(c - 0.3, 2) for c in closes]
    highs = [round(c + 1.5, 2) for c in closes]
    lows = [round(o - 1.5, 2) for o in opens]
    payload = {
        "chart": {"result": [{"meta": {"regularMarketPrice": closes[-1], "regularMarketTime": epochs[-1]}, "timestamp": epochs, "indicators": {"quote": [{"open": opens, "high": highs, "low": lows, "close": closes, "volume": [500.0] * 150}]}}]}
    }

    urls_seen = []

    class _Sess:
        def get(self, url, timeout=5, **kw):
            urls_seen.append(url)
            if "yahoo" in url:
                return FakeHTTPResponse(payload, 200)
            return FakeHTTPResponse([], 503)

    monkeypatch.setattr(live_data, "get_web_session", lambda: _Sess())
    df_h1 = live_data.fetch_live_candles("XAUUSD", "H1", bars=220)
    assert any("range=1mo" in u for u in urls_seen)
    assert len(df_h1) >= 55

    df_m5 = make_m5_pullback_candles(300, closes[-1], "BUY", end_time=h1_ts[-1] + timedelta(minutes=55), data_source="YAHOO_GC_F_FUTURES_PROXY", is_broker_spot=False, is_futures_proxy=True)
    proc_m5 = compute_indicator_dataframe(df_m5, df_h1=df_h1, timeframe="M5")
    assert proc_m5["h1_source"].iloc[-1] == "FUTURES_H1_MERGE_ASOF"
    assert int(proc_m5["h1_trend_bias"].iloc[-1]) == 1


@pytest.mark.tier3
def test_t3_f8_x_f6_sub_3000_gold_resamples_and_executes_in_service_loop(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 40, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_for_m15_breakout_candles(100, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    assert float(df_m5["close"].iloc[-1]) < 3000.0
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    router = FakeTelegramRouter(stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert isolated_e2e_env["journal"].journal_file.exists()


@pytest.mark.tier3
def test_t3_f8_x_f9_whitelisted_telegram_signal_command_serves_2650_gold_card(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    updates = [[{"update_id": 1, "message": {"chat": {"id": 222}, "text": "/signal"}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, timestamps=[0.0, 0.0, 0.0], max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    msgs_222 = [m["text"] for m in router.sent_messages if str(m["chat_id"]) == "222"]
    assert msgs_222
    assert "$2650" in msgs_222[0] or "265" in msgs_222[0]


@pytest.mark.tier3
def test_t3_f9_x_f1_unauthorized_telegram_cannot_trigger_trade_or_alter_alerts(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    broker = isolated_e2e_env["broker"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    updates = [[
        {"update_id": 1, "message": {"chat": {"id": 999999}, "text": "/end"}},
        {"update_id": 2, "callback_query": {"id": "cb_bad", "data": "cmd_signal", "message": {"chat": {"id": 999999}}}},
    ]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, timestamps=[0.0, 0.0, 0.0], max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert not any(str(m["chat_id"]) == "999999" for m in router.sent_messages)
    assert len(broker.open_positions) == 0
    assert alt.ProductionRuntimeManager().is_alerts_enabled() is True


@pytest.mark.tier3
def test_t3_f10_x_f11_m15_strategy_dispatches_df_m15_proc_with_0_52_drag_and_1_8R_payoff(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    ens = build_constant_prob_ensemble(tmp_path / "models/t3_1011.pkl", prob=0.55)
    flt = MLMetaFilter(model_path=ens, require_calibration=True)

    captured = []
    orig_eval = flt.evaluate_candidate

    def _spy(*args, **kwargs):
        captured.append((kwargs.get("df_m5"), kwargs.get("reward_to_risk"), orig_eval(*args, **kwargs)))
        return captured[-1][2]

    monkeypatch.setattr(flt, "evaluate_candidate", _spy)
    monkeypatch.setattr(alt, "meta_filter", flt)
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 40, 0, tzinfo=timezone.utc))

    df_h1 = make_h1_candles(120, 2650.0, "bull", end_time=datetime(2026, 12, 2, 8, 0, 0), data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_for_m15_breakout_candles(100, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    setup = alt.analyze_with_6_master_upgrades(df_m5, alt.ProductionRuntimeManager())
    assert setup["strategy"] == "SESSION_BREAKOUT_CONTINUATION"
    df_passed, rr, dec = captured[0]
    assert len(df_passed) == 100
    assert rr == pytest.approx(1.8, abs=0.05)
    # Check exact $0.52 cost drag applied
    risk_usd = max(1.0, setup["risk_pips"] / 10.0)
    expected_R = round((0.55 * rr) - 0.45 - (0.52 / risk_usd), 3)
    assert dec.expected_R == pytest.approx(expected_R, abs=0.01)


@pytest.mark.tier3
def test_t3_f10_x_f12_retrained_matched_scale_pos_weight_model_gates_with_0_52_drag(isolated_e2e_env):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)
    metrics = tmm.train_and_deploy()
    assert metrics["test_samples"] > 0

    flt = MLMetaFilter(model_path=tmp_path / "models/xauusd_master_ensemble.pkl", require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"), timeframe="M5")
    dec = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.2, risk_usd=4.50, reward_to_risk=1.5)
    expected = round((dec.predicted_win_prob * 1.5) - (1.0 - dec.predicted_win_prob) - (0.52 / 4.50), 3)
    assert dec.expected_R == pytest.approx(expected, abs=1e-3)


@pytest.mark.tier3
def test_t3_f1_x_f10_aligned_equity_risk_usd_drives_ml_cost_drag_hurdle(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_1_10.pkl", prob=0.50)
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"))

    # Tight stop ($3.50 risk at 0.01 lot): cost_drag_R = 0.52 / 3.50 = 0.149 -> exp_R = 0.25 - 0.149 = 0.101 (< 0.15 ABSTAIN)
    d_tight = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.1, risk_usd=3.50, min_expected_R=0.15, reward_to_risk=1.5)
    # Wider risk ($8.50 risk): cost_drag_R = 0.52 / 8.50 = 0.061 -> exp_R = 0.25 - 0.061 = 0.189 (>= 0.15 TAKE)
    d_wide = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.1, risk_usd=8.50, min_expected_R=0.15, reward_to_risk=1.5)
    assert d_tight.decision == "ABSTAIN"
    assert d_wide.decision == "TAKE"
