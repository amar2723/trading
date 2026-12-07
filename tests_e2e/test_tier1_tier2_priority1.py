from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.broker_adapter import BrokerPosition, OctaBrokerAdapter
from src.risk_governor import RiskGovernor
from src.signal_journal import SignalJournal
from tests_e2e.conftest import (
    FakeTelegramRouter,
    StopServiceLoop,
    build_constant_prob_ensemble,
    freeze_alt_now,
    install_fake_time,
    make_h1_candles,
    make_m5_pullback_candles,
)


# =============================================================================
# F1: Capital Alignment & Safe Sizing (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f1_t1_shadow_sizing_aligned_with_1000_broker_equity(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Align Capital 1000")
    assert broker.equity == pytest.approx(1000.0, abs=0.01)

    sb_1000 = OctaBrokerAdapter(
        initial_demo_equity=1000.0,
        mode="SHADOW_DEMO",
        partial_tp1=True,
        csv_file=tmp_path / "sb1000.csv",
        ledger_file=tmp_path / "sbl1000.csv",
    )
    monkeypatch.setattr(alt, "shadow_broker", sb_1000)

    ens = build_constant_prob_ensemble(tmp_path / "models/f1_ens.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    mgr = alt.ProductionRuntimeManager()
    setup = alt.analyze_with_6_master_upgrades(df_m5, mgr)
    ps = setup["predictive_signal"]

    assert ps is not None
    assert ps["action"] == "BUY"
    assert ps["risk_approved"] is True
    # 1% of $1000 is $10.00; $5000 shadow sizing would produce ~$49-$50 risk and ~0.07 lots
    assert ps["risk_usd"] <= 10.0
    assert ps["lot_size"] == 0.01


@pytest.mark.tier1
def test_f1_t1_40_68_ledger_blocks_5000_shadow_lot_execution(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    shadow_broker = isolated_e2e_env["shadow_broker"]
    assert broker.equity == pytest.approx(40.68, abs=0.01)

    ens = build_constant_prob_ensemble(tmp_path / "models/f1_4068.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)

    def _fake_fetch(symbol, timeframe="M5", bars=100, **kw):
        return df_h1 if timeframe == "H1" else df_m5

    monkeypatch.setattr(alt, "fetch_live_candles", _fake_fetch)
    router = FakeTelegramRouter(stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    # $5000-sized shadow order must NEVER land on a $40.68 ledger; it executes on shadow_broker instead
    assert len(broker.open_positions) == 0
    assert broker.equity == pytest.approx(40.68, abs=0.01)
    assert len(broker.get_ledger_history()) == 1
    assert len(shadow_broker.open_positions) == 1

    jpath = isolated_e2e_env["journal"].journal_file
    records = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(r.get("intended_side") == "BUY" and r.get("final_action") == "TRADE" for r in records)


@pytest.mark.tier1
def test_f1_t1_status_command_does_not_mislabel_shadow_as_real_verified(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    broker = isolated_e2e_env["broker"]
    assert broker.is_mt5_live is False

    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    updates = [[{"update_id": 1, "message": {"chat": {"id": 111222}, "text": "/status"}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, timestamps=[0.0, 0.0, 0.0, 0.0], max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    status_msgs = [m["text"] for m in router.sent_messages if "ENGINE STATUS" in m["text"]]
    assert status_msgs, "Expected /status response message"
    assert "Octa Real Verified" not in status_msgs[0]
    assert any(tok in status_msgs[0].lower() for tok in ("shadow", "paper", "demo"))


@pytest.mark.tier1
def test_f1_t1_broker_equity_persists_across_deposit_and_restart_no_silent_reset(tmp_path):
    csv_f = tmp_path / "trades.csv"
    ledger_f = tmp_path / "ledger.csv"
    b1 = OctaBrokerAdapter(initial_demo_equity=40.68, csv_file=csv_f, ledger_file=ledger_f)
    assert b1.get_account_equity() == 40.68
    b1.record_deposit(500.0, "Seed capital")
    assert b1.get_account_equity() == 540.68

    # Restart with default initial_demo_equity=40.68 must NOT reset equity back to 40.68
    b2 = OctaBrokerAdapter(initial_demo_equity=40.68, csv_file=csv_f, ledger_file=ledger_f)
    assert b2.get_account_equity() == 540.68
    ok, bal, _ = b2.reconcile_ledger()
    assert ok is True
    assert bal == 540.68


@pytest.mark.tier1
def test_f1_t1_broker_execute_order_labels_paper_simulation(isolated_e2e_env):
    broker = isolated_e2e_env["broker"]
    pos = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0)
    assert pos is not None
    assert pos.execution_type == "PAPER_SIMULATION"
    assert pos.execution_type != "BROKER_DEMO_MT5"


@pytest.mark.tier2
def test_f1_t2_undercapitalized_40_68_no_auto_bump_to_min_lot():
    gov = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0)
    verdict = gov.review_trade(equity=40.68, stop_dist_usd=5.0, session_hour=8)
    assert verdict.approved is False
    assert verdict.lot_size == 0.0
    assert "undercapitalized" in (verdict.veto_reason or "").lower()


@pytest.mark.tier2
def test_f1_t2_shadow_demo_equity_env_override_cannot_force_oversized_lot_on_40_68_broker(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    assert broker.equity == pytest.approx(40.68, abs=0.01)

    sb40 = OctaBrokerAdapter(
        initial_demo_equity=40.68,
        mode="SHADOW_DEMO",
        partial_tp1=True,
        csv_file=tmp_path / "sb40.csv",
        ledger_file=tmp_path / "sbl40.csv",
    )
    monkeypatch.setattr(alt, "shadow_broker", sb40)

    ens = build_constant_prob_ensemble(tmp_path / "models/f1_env.pkl", prob=0.75)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("SHADOW_DEMO_EQUITY", "5000.0")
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

    # Even if SHADOW_DEMO_EQUITY=5000.0 is set in env, neither $40.68 broker nor $40.68 shadow_broker can execute oversized lots
    assert len(broker.open_positions) == 0
    assert len(sb40.open_positions) == 0
    jpath = isolated_e2e_env["journal"].journal_file
    records = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    buy_vetoes = [
        r for r in records
        if r.get("intended_side") == "BUY"
        and r.get("risk_governor_approved") is False
        and "undercapitalized" in (r.get("veto_reason") or "").lower()
    ]
    assert buy_vetoes, f"Expected undercapitalized BUY veto in SignalJournal, got {records}"


@pytest.mark.tier2
def test_f1_t2_equity_below_min_lot_cost_never_goes_negative_after_cycle(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]

    ens = build_constant_prob_ensemble(tmp_path / "models/f1_neg.pkl", prob=0.80)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5_1 = make_m5_pullback_candles(300, 2650.0, "BUY", end_time=datetime(2026, 12, 2, 8, 35, 0), data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5_2 = df_m5_1.copy()
    df_m5_2["timestamp"] = df_m5_2["timestamp"] + timedelta(minutes=5)
    df_m5_2.loc[df_m5_2.index[-1], "low"] = 2600.0
    df_m5_2.loc[df_m5_2.index[-1], "close"] = 2605.0

    calls = {"m5": 0}

    def _fetch(sym, tf="M5", bars=100, **kw):
        if tf == "H1":
            return df_h1
        calls["m5"] += 1
        return df_m5_1 if calls["m5"] == 1 else df_m5_2

    monkeypatch.setattr(alt, "fetch_live_candles", _fetch)
    router = FakeTelegramRouter(stop_after_empty=2)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=2)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert broker.equity > 0.0


@pytest.mark.tier2
def test_f1_t2_corrupted_ledger_blocks_order_and_sizing(tmp_path):
    csv_f = tmp_path / "trades.csv"
    ledger_f = tmp_path / "ledger.csv"
    OctaBrokerAdapter(initial_demo_equity=1000.0, csv_file=csv_f, ledger_file=ledger_f)
    # Tamper with balance continuity
    with open(ledger_f, "a", encoding="utf-8") as f:
        f.write("2026-12-02T00:00:00Z,tamper_1,DEPOSIT,100.00,9999.00,tampered\n")

    broken = OctaBrokerAdapter(initial_demo_equity=1000.0, csv_file=csv_f, ledger_file=ledger_f)
    assert broken.is_ledger_corrupted is True
    assert broken.execute_order("BUY", 0.01, 2650.0, 2640.0, 2665.0, 2680.0) is None
    ok, _, _ = broken.reconcile_ledger()
    assert ok is False


@pytest.mark.tier2
@pytest.mark.parametrize("equity", [600.0, 1000.0, 1555.55])
def test_f1_t2_lot_quantization_floor_never_exceeds_one_percent_ceiling(equity):
    gov = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0)
    verdict = gov.review_trade(equity=equity, stop_dist_usd=5.0, spread_price_usd=0.42, session_hour=8)
    assert verdict.approved is True
    assert verdict.risk_pct <= 1.0
    assert round(verdict.lot_size * 100) == pytest.approx(verdict.lot_size * 100, abs=1e-9)


# =============================================================================
# F2: Risk Breakers Wiring & Persistence (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f2_t1_review_trade_receives_daily_loss_R_and_consecutive_losses(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")

    ens = build_constant_prob_ensemble(tmp_path / "models/f2_spy.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    fixed_now = datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc)
    freeze_alt_now(monkeypatch, alt, fixed_now)

    # Record 3 consecutive losses in risk_governor & broker
    alt.risk_governor.record_trade_result(-10.0)
    alt.risk_governor.record_trade_result(-10.0)
    alt.risk_governor.record_trade_result(-10.0)

    captured_calls = []
    orig_review = alt.risk_governor.review_trade

    def _spy_review(*args, **kwargs):
        captured_calls.append(kwargs)
        return orig_review(*args, **kwargs)

    monkeypatch.setattr(alt.risk_governor, "review_trade", _spy_review)

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    mgr = alt.ProductionRuntimeManager()
    setup = alt.analyze_with_6_master_upgrades(df_m5, mgr)

    assert len(captured_calls) == 2  # live call + shadow call
    for kw in captured_calls:
        assert "daily_loss_R" in kw
        assert "consecutive_losses" in kw
        assert kw["consecutive_losses"] >= 3
    assert setup["risk_approved"] is False
    assert setup["predictive_signal"]["risk_approved"] is False


@pytest.mark.tier1
def test_f2_t1_record_trade_result_called_on_closed_trade_in_service_loop(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    # Pre-open a position from an earlier candle that will hit SL on next M5 tick
    pos = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0)
    assert pos is not None

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5.loc[df_m5.index[-1], "low"] = 2635.0
    df_m5.loc[df_m5.index[-1], "close"] = 2638.0
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    recorded = []
    orig_rec = alt.risk_governor.record_trade_result

    def _spy_rec(pnl_usd: float):
        recorded.append(pnl_usd)
        return orig_rec(pnl_usd)

    monkeypatch.setattr(alt.risk_governor, "record_trade_result", _spy_rec)

    router = FakeTelegramRouter(stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert len(recorded) == 1
    assert recorded[0] < 0
    assert alt.risk_governor.consecutive_losses == 1


@pytest.mark.tier1
def test_f2_t1_three_consecutive_losses_trigger_cooldown_veto():
    gov = RiskGovernor(max_risk_pct=1.0, consecutive_loss_limit=3)
    for _ in range(3):
        gov.record_trade_result(-8.0)
    veto = gov.review_trade(equity=1000.0, stop_dist_usd=5.0, session_hour=8)
    assert veto.approved is False
    assert "consecutive loss" in (veto.veto_reason or "").lower()

    gov.record_trade_result(12.0)
    ok = gov.review_trade(equity=1000.0, stop_dist_usd=5.0, session_hour=8)
    assert ok.approved is True


@pytest.mark.tier1
def test_f2_t1_daily_loss_2R_breaker_blocks_both_live_and_shadow_setups(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")

    ens = build_constant_prob_ensemble(tmp_path / "models/f2_2r.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    fixed_now = datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc)
    freeze_alt_now(monkeypatch, alt, fixed_now)

    # Realize 2 full -1.0R losses today via broker
    for i in range(2):
        p = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0)
        assert p is not None
        p.open_time = fixed_now.strftime("%Y-%m-%d %H:%M:%S")
        broker.on_tick(2650.0, 2635.0, 2636.0, now_utc=fixed_now)

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    mgr = alt.ProductionRuntimeManager()
    setup = alt.analyze_with_6_master_upgrades(df_m5, mgr)
    assert setup["risk_approved"] is False
    assert setup["predictive_signal"]["risk_approved"] is False
    assert "daily loss" in (setup["risk_veto"] or "").lower() or "circuit breaker" in (setup["risk_veto"] or "").lower()


@pytest.mark.tier1
def test_f2_t1_daily_loss_and_consecutive_losses_reconstructed_after_restart(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")

    ens = build_constant_prob_ensemble(tmp_path / "models/f2_restart.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    fixed_now = datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc)
    freeze_alt_now(monkeypatch, alt, fixed_now)

    # Create 3 consecutive losses today and persist to broker CSV
    for _ in range(3):
        p = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0)
        assert p is not None
        broker.on_tick(2650.0, 2635.0, 2636.0, now_utc=fixed_now)

    # Simulate fresh process restart: brand new broker & fresh RiskGovernor(consecutive_losses=0)
    restarted_broker = OctaBrokerAdapter(
        initial_demo_equity=40.68,
        partial_tp1=True,
        csv_file=broker.csv_file,
        ledger_file=broker.ledger_file,
    )
    restarted_gov = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0, use_empirical_trap_hours=True)
    monkeypatch.setattr(alt, "broker", restarted_broker)
    monkeypatch.setattr(alt, "risk_governor", restarted_gov)

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    mgr = alt.ProductionRuntimeManager()
    setup = alt.analyze_with_6_master_upgrades(df_m5, mgr)
    assert setup["risk_approved"] is False
    assert setup["predictive_signal"]["risk_approved"] is False


@pytest.mark.tier2
def test_f2_t2_daily_loss_boundary_1_99R_allowed_vs_2_00R_vetoed():
    gov = RiskGovernor(max_risk_pct=1.0, max_daily_losses_R=2.0)
    assert gov.review_trade(equity=1000.0, stop_dist_usd=5.0, daily_loss_R=1.99, session_hour=8).approved is True
    v = gov.review_trade(equity=1000.0, stop_dist_usd=5.0, daily_loss_R=2.00, session_hour=8)
    assert v.approved is False
    assert "daily loss" in (v.veto_reason or "").lower()


@pytest.mark.tier2
def test_f2_t2_consecutive_losses_boundary_2_allowed_vs_3_vetoed():
    gov = RiskGovernor(max_risk_pct=1.0, consecutive_loss_limit=3)
    assert gov.review_trade(equity=1000.0, stop_dist_usd=5.0, consecutive_losses=2, session_hour=8).approved is True
    v = gov.review_trade(equity=1000.0, stop_dist_usd=5.0, consecutive_losses=3, session_hour=8)
    assert v.approved is False
    assert "consecutive loss" in (v.veto_reason or "").lower()


@pytest.mark.tier2
def test_f2_t2_breakeven_zero_pnl_resets_consecutive_losses_without_adding_daily_loss():
    gov = RiskGovernor(max_risk_pct=1.0, consecutive_loss_limit=3)
    gov.record_trade_result(-5.0)
    gov.record_trade_result(-5.0)
    assert gov.consecutive_losses == 2
    gov.record_trade_result(0.0)
    assert gov.consecutive_losses == 0


@pytest.mark.tier2
def test_f2_t2_prior_day_losses_do_not_trip_today_daily_loss_breaker(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")

    ens = build_constant_prob_ensemble(tmp_path / "models/f2_prevday.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))

    yesterday = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc)
    today = datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc)

    # 2 losses closed YESTERDAY (should NOT trip today's 2R daily breaker)
    for _ in range(2):
        p = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0)
        assert p is not None
        broker.on_tick(2650.0, 2635.0, 2636.0, now_utc=yesterday)

    # Reset consecutive losses (simulating e.g. prior losses cleared or < limit 3) and test TODAY
    freeze_alt_now(monkeypatch, alt, today)
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    restarted_broker = OctaBrokerAdapter(
        initial_demo_equity=40.68,
        partial_tp1=True,
        csv_file=broker.csv_file,
        ledger_file=broker.ledger_file,
    )
    restarted_gov = RiskGovernor(max_risk_pct=1.0, max_spread_pips=35.0, consecutive_loss_limit=3, use_empirical_trap_hours=True)
    monkeypatch.setattr(alt, "broker", restarted_broker)
    monkeypatch.setattr(alt, "risk_governor", restarted_gov)

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    mgr = alt.ProductionRuntimeManager()
    setup = alt.analyze_with_6_master_upgrades(df_m5, mgr)
    assert setup["risk_approved"] is True


@pytest.mark.tier2
def test_f2_t2_partial_tp1_plus_be_or_loss_updates_consecutive_losses_accurately(isolated_e2e_env):
    broker = isolated_e2e_env["broker"]
    gov = isolated_e2e_env["risk_governor"]
    broker.record_deposit(959.32, "Seed")

    p1 = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0)
    assert p1 is not None
    broker.on_tick(2650.0, 2635.0, 2636.0)
    gov.record_trade_result(broker.closed_positions[-1].pnl_usd)
    assert gov.consecutive_losses == 1

    p2 = broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0)
    assert p2 is not None
    broker.on_tick(2670.0, 2650.0, 2668.0)
    gov.record_trade_result(broker.closed_positions[-1].pnl_usd)
    assert gov.consecutive_losses == 0


# =============================================================================
# F3: SignalJournal Correlation & Shadow Logging (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f3_t1_signal_decision_correlates_with_trade_resolution_via_signal_id(tmp_path):
    jpath = tmp_path / "journal.jsonl"
    j = SignalJournal(journal_file=jpath)
    sid = j.log_signal_decision(
        strategy_name="H1_TREND_M5_PULLBACK",
        action="BUY",
        entry=2650.0,
        sl=2643.5,
        tp1=2659.75,
        tp2=2668.2,
        risk_pips=65.0,
        predicted_win_prob=0.68,
        expected_R=0.58,
        ml_decision="TAKE",
        risk_approved=True,
        risk_lot_size=0.01,
        risk_usd=7.02,
        bar_timestamp="2026-12-02 08:35:00",
    )
    assert sid.startswith("sig_")
    j.log_trade_resolution(
        signal_id=sid,
        outcome="TP1_WIN",
        exit_price=2659.70,
        net_pnl_usd=9.44,
        net_R=1.45,
        strategy_name="H1_TREND_M5_PULLBACK",
    )

    lines = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["final_action"] == "TRADE"
    assert lines[0]["resolution_status"] == "PENDING"
    assert lines[1]["event"] == "TRADE_RESOLVED"
    assert lines[1]["signal_id"] == sid
    assert lines[1]["net_R"] == 1.45
    assert lines[1]["net_pnl_usd"] == 9.44


@pytest.mark.tier1
def test_f3_t1_run_24_7_service_logs_actionable_shadow_trade_not_hold(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")

    ens = build_constant_prob_ensemble(tmp_path / "models/f3_shadow.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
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

    jpath = isolated_e2e_env["journal"].journal_file
    records = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) >= 1
    dec = records[0]
    assert dec["final_action"] == "TRADE"
    assert dec["resolution_status"] == "PENDING"
    assert dec["intended_side"] in ("BUY", "SELL")
    assert "BLOCKED" not in dec["strategy_name"]


@pytest.mark.tier1
def test_f3_t1_run_24_7_service_logs_real_close_price_pnl_and_signal_id_on_close(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")

    ens = build_constant_prob_ensemble(tmp_path / "models/f3_close.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5_open = make_m5_pullback_candles(300, 2650.0, "BUY", end_time=datetime(2026, 12, 2, 8, 35, 0), data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5_sl = df_m5_open.copy()
    df_m5_sl["timestamp"] = df_m5_sl["timestamp"] + timedelta(minutes=5)
    df_m5_sl.loc[df_m5_sl.index[-1], "low"] = 2630.0
    df_m5_sl.loc[df_m5_sl.index[-1], "close"] = 2632.0

    calls = {"m5": 0}

    def _fetch(sym, tf="M5", bars=100, **kw):
        if tf == "H1":
            return df_h1
        calls["m5"] += 1
        return df_m5_open if calls["m5"] <= 1 else df_m5_sl

    monkeypatch.setattr(alt, "fetch_live_candles", _fetch)
    router = FakeTelegramRouter(stop_after_empty=2)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=2)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    jpath = isolated_e2e_env["journal"].journal_file
    records = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    decisions = [r for r in records if "final_action" in r]
    resolutions = [r for r in records if r.get("event") == "TRADE_RESOLVED"]
    assert len(decisions) >= 1
    assert len(resolutions) == 1
    res = resolutions[0]
    assert res["signal_id"] == decisions[0]["signal_id"]
    assert res["signal_id"].startswith("sig_")
    closed_pos = isolated_e2e_env["shadow_broker"].closed_positions[-1]
    assert res["exit_price"] == pytest.approx(closed_pos.close_price, abs=0.01)
    assert res["net_pnl_usd"] == pytest.approx(closed_pos.pnl_usd, abs=0.01)
    assert res["net_R"] == pytest.approx(closed_pos.pnl_R, abs=0.001)
    assert res["net_pnl_usd"] != 0.0
    assert res["net_R"] != 0.0


@pytest.mark.tier1
def test_f3_t1_edge_throttle_reads_correlated_resolutions_and_throttles_below_minus_0_10R(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    journal = isolated_e2e_env["journal"]
    for _ in range(5):
        sid = journal.log_signal_decision(
            "H1_TREND_M5_PULLBACK", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.65, 0.25, "TAKE", True, 0.01, 10.0
        )
        journal.log_trade_resolution(sid, "SL_LOSS", 2639.95, -10.31, -1.03)

    assert alt.get_strategy_edge_throttle("H1_TREND_M5_PULLBACK", journal_path=journal.journal_file) == 0.5


@pytest.mark.tier1
def test_f3_t1_non_executed_hold_or_vetoed_signal_logged_as_hold_not_executed(tmp_path):
    j = SignalJournal(journal_file=tmp_path / "j.jsonl")
    j.log_signal_decision("H1_TREND_M5_PULLBACK", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.45, -0.10, "ABSTAIN", False, 0.0, 0.0, veto_reason="ML_VETO")
    j.log_signal_decision("WAITING_FOR_PULLBACK", "HOLD", 2650.0, 2650.0, 2650.0, 2650.0, 0.0, 0.50, 0.0, "ABSTAIN", False, 0.0, 0.0)
    lines = [json.loads(line) for line in (tmp_path / "j.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["final_action"] == "HOLD" and r["resolution_status"] == "NOT_EXECUTED" for r in lines)


@pytest.mark.tier2
def test_f3_t2_edge_throttle_requires_at_least_5_resolved_trades(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    journal = isolated_e2e_env["journal"]
    for _ in range(4):
        sid = journal.log_signal_decision("DONCHIAN_BREAKOUT", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.65, 0.25, "TAKE", True, 0.01, 10.0)
        journal.log_trade_resolution(sid, "SL_LOSS", 2639.95, -10.0, -1.0)
    assert alt.get_strategy_edge_throttle("DONCHIAN_BREAKOUT", journal_path=journal.journal_file) == 1.0


@pytest.mark.tier2
def test_f3_t2_edge_throttle_boundary_minus_0_10R_not_throttled_vs_minus_0_11R(isolated_e2e_env, tmp_path):
    alt = isolated_e2e_env["alt"]
    j1 = SignalJournal(journal_file=tmp_path / "j_ok.jsonl")
    for _ in range(5):
        sid = j1.log_signal_decision("STRAT_A", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.65, 0.25, "TAKE", True, 0.01, 10.0)
        j1.log_trade_resolution(sid, "SL_LOSS", 2649.0, -1.0, -0.10)
    assert alt.get_strategy_edge_throttle("STRAT_A", journal_path=j1.journal_file) == 1.0

    j2 = SignalJournal(journal_file=tmp_path / "j_low.jsonl")
    for _ in range(5):
        sid = j2.log_signal_decision("STRAT_A", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.65, 0.25, "TAKE", True, 0.01, 10.0)
        j2.log_trade_resolution(sid, "SL_LOSS", 2648.9, -1.1, -0.11)
    assert alt.get_strategy_edge_throttle("STRAT_A", journal_path=j2.journal_file) == 0.5


@pytest.mark.tier2
def test_f3_t2_edge_throttle_ignores_other_strategies_and_malformed_jsonl_lines(isolated_e2e_env, tmp_path):
    alt = isolated_e2e_env["alt"]
    jp = tmp_path / "mixed.jsonl"
    j = SignalJournal(journal_file=jp)
    for _ in range(6):
        sid = j.log_signal_decision("OTHER_STRAT", "SELL", 2650.0, 2660.0, 2635.0, 2620.0, 100.0, 0.65, 0.25, "TAKE", True, 0.01, 10.0)
        j.log_trade_resolution(sid, "SL_LOSS", 2660.0, -10.0, -1.0)
    with open(jp, "a", encoding="utf-8") as f:
        f.write("{broken json line\n")
    assert alt.get_strategy_edge_throttle("SESSION_BREAKOUT_CONTINUATION", journal_path=jp) == 1.0


@pytest.mark.tier2
def test_f3_t2_edge_throttle_window_20_evicts_old_losses(isolated_e2e_env, tmp_path):
    alt = isolated_e2e_env["alt"]
    j = SignalJournal(journal_file=tmp_path / "win20.jsonl")
    for _ in range(10):
        sid = j.log_signal_decision("STRAT_W", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.65, 0.25, "TAKE", True, 0.01, 10.0)
        j.log_trade_resolution(sid, "SL_LOSS", 2640.0, -10.0, -1.0)
    for _ in range(20):
        sid = j.log_signal_decision("STRAT_W", "BUY", 2650.0, 2640.0, 2665.0, 2680.0, 100.0, 0.65, 0.25, "TAKE", True, 0.01, 10.0)
        j.log_trade_resolution(sid, "TP1_WIN", 2665.0, 5.0, 0.5)
    assert alt.get_strategy_edge_throttle("STRAT_W", journal_path=j.journal_file, window=20) == 1.0


@pytest.mark.tier2
def test_f3_t2_log_trade_resolution_accepts_strategy_name_and_matches_without_decision_line(isolated_e2e_env, tmp_path):
    alt = isolated_e2e_env["alt"]
    j = SignalJournal(journal_file=tmp_path / "res_only.jsonl")
    for idx in range(5):
        j.log_trade_resolution(
            signal_id=f"sig_orphan_{idx}",
            outcome="SL_LOSS",
            exit_price=2640.0,
            net_pnl_usd=-10.0,
            net_R=-1.0,
            strategy_name="LIQUIDITY_SWEEP_REVERSAL",
        )
    assert alt.get_strategy_edge_throttle("LIQUIDITY_SWEEP_REVERSAL", journal_path=j.journal_file) == 0.5


# =============================================================================
# F4: BrokerPosition Persistence & R-Multiple Integrity (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f4_t1_execute_order_sets_initial_risk_dist_lots_signal_strategy_and_persists(tmp_path):
    csv_f = tmp_path / "trades.csv"
    ledger_f = tmp_path / "ledger.csv"
    b1 = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    pos = b1.execute_order(
        "BUY",
        0.04,
        2650.0,
        sl=2640.0,
        tp1=2665.0,
        tp2=2680.0,
        signal_id="sig_f4_1",
        strategy_name="H1_TREND_M5_PULLBACK",
        candle_time="2026-12-02 08:35:00",
    )
    assert pos is not None
    expected_dist = round(abs(pos.open_price - 2640.0), 4)
    assert pos.initial_risk_dist == pytest.approx(expected_dist, abs=1e-4)
    assert pos.initial_lots == 0.04
    assert pos.signal_id == "sig_f4_1"
    assert pos.strategy_name == "H1_TREND_M5_PULLBACK"

    b2 = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    restored = b2.open_positions[pos.ticket]
    assert restored.initial_risk_dist == pytest.approx(expected_dist, abs=1e-4)
    assert restored.initial_lots == 0.04
    assert restored.signal_id == "sig_f4_1"
    assert restored.strategy_name == "H1_TREND_M5_PULLBACK"


@pytest.mark.tier1
def test_f4_t1_tp1_hit_persisted_across_restart_prevents_second_partial_tp1(tmp_path):
    csv_f = tmp_path / "trades.csv"
    ledger_f = tmp_path / "ledger.csv"
    b1 = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    pos = b1.execute_order("BUY", 0.04, 2650.0, sl=2640.0, tp1=2660.0, tp2=2680.0)
    assert pos is not None

    ev1 = b1.on_tick(2662.0, 2649.0, 2661.0)
    assert any("Partial" in e for e in ev1)
    assert b1.open_positions[pos.ticket].tp1_hit is True
    assert b1.open_positions[pos.ticket].lots == 0.02

    # Restart from disk: tp1_hit MUST still be True
    b2 = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    restored = b2.open_positions[pos.ticket]
    assert restored.tp1_hit is True
    assert restored.be_active is True
    assert restored.lots == 0.02

    # Subsequent tick hits TP2 -> closes full remaining 0.02 as TAKE_PROFIT_2 (no second PARTIAL_TP1)
    ev2 = b2.on_tick(2681.0, 2660.0, 2680.5)
    assert any("TAKE_PROFIT_2" in e for e in ev2)
    assert pos.ticket not in b2.open_positions


@pytest.mark.tier1
def test_f4_t1_r_multiple_uses_initial_risk_dist_after_be_move_and_tp1(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=False, csv_file=tmp_path / "t.csv", ledger_file=tmp_path / "l.csv")
    pos = b.execute_order("BUY", 0.02, 2650.0, sl=2640.0, tp1=2670.0, tp2=2690.0)
    assert pos is not None
    init_dist = abs(pos.open_price - 2640.0)

    # Candle 1 triggers BE (be_dist = max(init_dist * 0.75, 3.50) ~ 7.70)
    b.on_tick(pos.open_price + 9.0, pos.open_price + 0.5, pos.open_price + 8.0)
    assert pos.be_active is True
    assert pos.sl == pos.open_price

    # Candle 2 hits TP1 at 2670.0 -> fill 2669.95
    b.on_tick(2671.0, pos.open_price + 1.0, 2670.0)
    closed = b.closed_positions[-1]
    expected_one_R = init_dist * 0.02 * 100.0
    expected_R = round(closed.pnl_usd / expected_one_R, 3)
    # Without initial_risk_dist, abs(entry - sl) == 0 -> one_R clamps to 0.50 -> fake ~79R!
    assert closed.pnl_R == pytest.approx(expected_R, abs=0.02)
    assert closed.pnl_R < 5.0


@pytest.mark.tier1
def test_f4_t1_sell_partial_tp1_ledger_records_sell_side_not_buy(tmp_path):
    csv_f = tmp_path / "sell_trades.csv"
    ledger_f = tmp_path / "sell_ledger.csv"
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    pos = b.execute_order("SELL", 0.04, 2650.0, sl=2660.0, tp1=2640.0, tp2=2620.0)
    assert pos is not None

    b.on_tick(2651.0, 2639.0, 2640.0)
    partial_rows = [r for r in b.get_ledger_history() if r["event_type"] == "PARTIAL_TP1"]
    assert len(partial_rows) == 1
    desc = partial_rows[0]["description"]
    assert "SELL" in desc
    assert "BUY" not in desc


@pytest.mark.tier1
def test_f4_t1_on_tick_exposes_closed_position_metadata(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=False, csv_file=tmp_path / "m.csv", ledger_file=tmp_path / "ml.csv")
    pos = b.execute_order(
        "BUY",
        0.01,
        2650.0,
        sl=2640.0,
        tp1=2665.0,
        tp2=2680.0,
        signal_id="sig_meta_1",
        strategy_name="DONCHIAN_BREAKOUT",
    )
    assert pos is not None
    b.on_tick(2666.0, 2649.0, 2665.5)

    closed_list = getattr(b, "last_closed_positions", None) or b.closed_positions[-1:]
    assert len(closed_list) == 1
    c = closed_list[0]
    assert c.signal_id == "sig_meta_1"
    assert c.strategy_name == "DONCHIAN_BREAKOUT"
    assert c.close_price == pytest.approx(2664.95, abs=0.01)
    assert c.pnl_usd > 0
    assert c.pnl_R > 0


@pytest.mark.tier2
def test_f4_t2_legacy_open_positions_csv_without_new_columns_restores_safely(tmp_path):
    csv_f = tmp_path / "legacy.csv"
    ledger_f = tmp_path / "legacy_ledger.csv"
    open_f = tmp_path / "legacy_open_positions.csv"
    with open(open_f, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ticket", "symbol", "side", "lots", "open_price", "open_time", "sl", "tp1", "tp2", "be_active", "status", "execution_type", "max_hold_hours"])
        w.writerow(["OCTA_LEGACY_1", "XAUUSD", "BUY", "0.02", "2650.26", "2026-12-02 08:00:00", "2640.26", "2665.26", "2680.26", "False", "OPEN", "PAPER_SIMULATION", ""])

    b = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    assert b.is_positions_corrupted is False
    assert "OCTA_LEGACY_1" in b.open_positions
    restored = b.open_positions["OCTA_LEGACY_1"]
    assert restored.tp1_hit is False
    assert restored.lots == 0.02


@pytest.mark.tier2
def test_f4_t2_be_exit_after_be_move_computes_small_slippage_R_not_fake_huge_R(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=False, csv_file=tmp_path / "be.csv", ledger_file=tmp_path / "bel.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2670.0, tp2=2690.0)
    assert pos is not None

    b.on_tick(pos.open_price + 9.0, pos.open_price + 0.5, pos.open_price + 8.0)
    assert pos.be_active is True
    b.on_tick(pos.open_price + 1.0, pos.open_price - 0.5, pos.open_price - 0.2)

    closed = b.closed_positions[-1]
    assert closed.close_reason == "BREAK_EVEN"
    # -$0.05 slippage / ~$10 1R = -0.005R (NOT -0.10R from 0.50 fallback)
    assert abs(closed.pnl_R) <= 0.02


@pytest.mark.tier2
def test_f4_t2_corrupted_open_positions_csv_quarantines_adapter(tmp_path):
    csv_f = tmp_path / "bad.csv"
    open_f = tmp_path / "bad_open_positions.csv"
    with open(open_f, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ticket", "symbol", "side", "lots", "open_price", "open_time", "sl", "tp1", "tp2", "be_active", "status", "execution_type", "max_hold_hours"])
        w.writerow(["OCTA_BAD_1", "XAUUSD", "BUY", "0.02", "0.0", "2026-12-02 08:00:00", "2640.0", "2665.0", "2680.0", "False", "OPEN", "PAPER_SIMULATION", ""])

    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=csv_f, ledger_file=tmp_path / "bad_l.csv")
    assert b.is_positions_corrupted is True
    assert b.execute_order("BUY", 0.01, 2650.0, 2640.0, 2665.0, 2680.0) is None
    assert any("quarantined" in ev.lower() for ev in b.on_tick(2655.0, 2645.0, 2650.0))


@pytest.mark.tier2
def test_f4_t2_conservative_sl_and_tp_hit_same_candle_resolves_sl_first(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=tmp_path / "c.csv", ledger_file=tmp_path / "cl.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0)
    assert pos is not None
    ev = b.on_tick(2670.0, 2635.0, 2660.0)
    assert any("STOP_LOSS (Conservative)" in e for e in ev)


@pytest.mark.tier2
def test_f4_t2_min_lot_0_01_skips_partial_tp1_and_closes_full_position(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=tmp_path / "min.csv", ledger_file=tmp_path / "minl.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2660.0, tp2=2680.0)
    assert pos is not None
    ev = b.on_tick(2662.0, 2649.0, 2661.0)
    assert any("TAKE_PROFIT_1" in e for e in ev)
    assert len(b.open_positions) == 0


@pytest.mark.tier2
@pytest.mark.parametrize("bad_col", ["initial_risk_dist", "initial_lots"])
def test_f4_t2_corrupted_new_open_positions_columns_quarantines_adapter(tmp_path, bad_col):
    csv_f = tmp_path / f"corrupt_{bad_col}.csv"
    ledger_f = tmp_path / f"corrupt_{bad_col}_ledger.csv"
    open_f = tmp_path / f"corrupt_{bad_col}_open_positions.csv"
    headers = [
        "ticket", "symbol", "side", "lots", "open_price", "open_time", "sl", "tp1", "tp2",
        "be_active", "status", "execution_type", "max_hold_hours", "tp1_hit",
        "initial_risk_dist", "initial_lots", "signal_id", "strategy_name", "open_candle_time",
    ]
    row = {
        "ticket": "OCTA_CORRUPT_1",
        "symbol": "XAUUSD",
        "side": "BUY",
        "lots": "0.02",
        "open_price": "2650.0",
        "open_time": "2026-12-02 08:00:00",
        "sl": "2640.0",
        "tp1": "2665.0",
        "tp2": "2680.0",
        "be_active": "False",
        "status": "OPEN",
        "execution_type": "PAPER_SIMULATION",
        "max_hold_hours": "",
        "tp1_hit": "False",
        "initial_risk_dist": "10.0",
        "initial_lots": "0.02",
        "signal_id": "sig_c1",
        "strategy_name": "H1_TREND_M5_PULLBACK",
        "open_candle_time": "2026-12-02 08:00:00",
    }
    row[bad_col] = "bad_float"
    with open(open_f, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerow(row)

    b = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    assert b.is_positions_corrupted is True
    assert b.execute_order("BUY", 0.01, 2650.0, 2640.0, 2665.0, 2680.0) is None
    assert any("quarantined" in ev.lower() for ev in b.on_tick(2655.0, 2645.0, 2650.0))


@pytest.mark.tier2
def test_f4_t2_sell_partial_tp1_restart_and_tp2_close_computes_r_from_initial_risk_dist(tmp_path):
    csv_f = tmp_path / "sell_tp2.csv"
    ledger_f = tmp_path / "sell_tp2_ledger.csv"
    b1 = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    pos = b1.execute_order(
        "SELL",
        0.04,
        2650.0,
        sl=2660.0,
        tp1=2640.0,
        tp2=2620.0,
        signal_id="sig_sell_tp2",
        strategy_name="LIQUIDITY_SWEEP_REVERSAL",
        candle_time="2026-12-02 08:30:00",
    )
    assert pos is not None
    init_dist = pos.initial_risk_dist
    assert init_dist > 0

    # Candle 1 hits TP1 -> 0.02 partial close with SELL ledger entry, tp1_hit=True, sl=open_price
    ev1 = b1.on_tick(2650.5, 2639.0, 2640.0, candle_time="2026-12-02 08:35:00")
    assert any("Partial" in e for e in ev1)
    partial_rows = [r for r in b1.get_ledger_history() if r["event_type"] == "PARTIAL_TP1"]
    assert len(partial_rows) == 1
    assert "SELL" in partial_rows[0]["description"]
    assert "BUY" not in partial_rows[0]["description"]

    # Restart broker from disk -> tp1_hit, remaining lots, and initial_risk_dist preserved
    b2 = OctaBrokerAdapter(initial_demo_equity=2000.0, partial_tp1=True, csv_file=csv_f, ledger_file=ledger_f)
    restored = b2.open_positions[pos.ticket]
    assert restored.tp1_hit is True
    assert restored.be_active is True
    assert restored.lots == 0.02
    assert restored.initial_risk_dist == pytest.approx(init_dist, abs=1e-4)

    # Candle 2 hits TP2 -> closes remaining 0.02 as TAKE_PROFIT_2 (no second PARTIAL_TP1) and computes R from initial_risk_dist
    ev2 = b2.on_tick(2635.0, 2619.0, 2620.0, candle_time="2026-12-02 08:40:00")
    assert any("TAKE_PROFIT_2" in e for e in ev2)
    assert not any("Partial" in e for e in ev2)
    assert pos.ticket not in b2.open_positions
    assert len([r for r in b2.get_ledger_history() if r["event_type"] == "PARTIAL_TP1"]) == 1

    closed = b2.closed_positions[-1]
    assert closed.close_reason == "TAKE_PROFIT_2"
    expected_one_R = init_dist * 0.02 * 100.0
    expected_R = round(closed.pnl_usd / expected_one_R, 3)
    assert closed.pnl_R == pytest.approx(expected_R, abs=0.02)


# =============================================================================
# F5: on_tick Candle Deduplication (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f5_t1_on_tick_skips_position_opened_on_same_candle_time(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=tmp_path / "f5.csv", ledger_file=tmp_path / "f5l.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2660.0, tp2=2680.0, candle_time="2026-12-02 08:35:00")
    assert pos is not None

    # Same candle touches SL/TP: must be skipped
    events = b.on_tick(2670.0, 2630.0, 2635.0, candle_time="2026-12-02 08:35:00")
    assert events == []
    assert pos.ticket in b.open_positions
    assert b.open_positions[pos.ticket].status == "OPEN"


@pytest.mark.tier1
def test_f5_t1_on_tick_evaluates_position_on_next_candle_time(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=tmp_path / "f5n.csv", ledger_file=tmp_path / "f5nl.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2660.0, tp2=2680.0, candle_time="2026-12-02 08:35:00")
    assert pos is not None

    assert b.on_tick(2670.0, 2630.0, 2635.0, candle_time="2026-12-02 08:35:00") == []
    events = b.on_tick(2662.0, 2649.0, 2661.0, candle_time="2026-12-02 08:40:00")
    assert len(events) == 1
    assert pos.ticket not in b.open_positions


@pytest.mark.tier1
def test_f5_t1_on_tick_dedup_prevents_duplicate_processing_for_same_candle_time(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=tmp_path / "f5d.csv", ledger_file=tmp_path / "f5dl.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2670.0, tp2=2690.0, candle_time="2026-12-02 08:35:00")
    assert pos is not None

    # Next candle triggers BE move, then reverses to entry in same candle: second poll with same candle_time MUST NOT close at BE
    ev1 = b.on_tick(pos.open_price + 9.0, pos.open_price + 0.5, pos.open_price + 8.0, candle_time="2026-12-02 08:40:00")
    assert any("Break-Even" in e for e in ev1)
    ev2 = b.on_tick(pos.open_price + 9.0, pos.open_price - 1.0, pos.open_price - 0.5, candle_time="2026-12-02 08:40:00")
    assert ev2 == []
    assert pos.ticket in b.open_positions


@pytest.mark.tier1
def test_f5_t1_run_24_7_service_deduplicates_on_tick_across_28s_polls_of_same_m5_bar(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    broker.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2670.0, tp2=2690.0)

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", end_time=datetime(2026, 12, 2, 8, 35, 0), data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    on_tick_calls = []
    orig_on_tick = broker.on_tick

    def _spy_on_tick(*args, **kwargs):
        on_tick_calls.append((args, kwargs))
        return orig_on_tick(*args, **kwargs)

    monkeypatch.setattr(broker, "on_tick", _spy_on_tick)

    router = FakeTelegramRouter(stop_after_empty=2)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=2, step_sec=30.0)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert len(on_tick_calls) == 1


@pytest.mark.tier1
def test_f5_t1_on_tick_backward_compatible_when_candle_time_is_none(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=tmp_path / "bc.csv", ledger_file=tmp_path / "bcl.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2660.0, tp2=2680.0)
    assert pos is not None
    ev = b.on_tick(2662.0, 2649.0, 2661.0)
    assert len(ev) == 1
    assert pos.ticket not in b.open_positions


@pytest.mark.tier2
def test_f5_t2_be_activation_does_not_trigger_be_exit_on_same_candle(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=tmp_path / "be2.csv", ledger_file=tmp_path / "be2l.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2670.0, tp2=2690.0, candle_time="2026-12-02 08:30:00")
    assert pos is not None

    # Candle T2 hits BE threshold (+9.0) AND dips to entry: BE activates, NO exit on T2
    ev = b.on_tick(pos.open_price + 9.0, pos.open_price - 0.5, pos.open_price + 2.0, candle_time="2026-12-02 08:35:00")
    assert pos.be_active is True
    assert pos.ticket in b.open_positions
    assert not any("CLOSED" in e for e in ev)

    # Candle T3 dips to entry -> closes at BREAK_EVEN
    ev3 = b.on_tick(pos.open_price + 1.0, pos.open_price - 0.5, pos.open_price - 0.2, candle_time="2026-12-02 08:40:00")
    assert any("BREAK_EVEN" in e for e in ev3)
    assert pos.ticket not in b.open_positions


@pytest.mark.tier2
def test_f5_t2_same_candle_open_persists_open_candle_time_across_restart(tmp_path):
    csv_f = tmp_path / "f5r.csv"
    ledger_f = tmp_path / "f5rl.csv"
    b1 = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=csv_f, ledger_file=ledger_f)
    pos = b1.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2660.0, tp2=2680.0, candle_time="2026-12-02 08:35:00")
    assert pos is not None

    b2 = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=csv_f, ledger_file=ledger_f)
    assert b2.on_tick(2670.0, 2630.0, 2635.0, candle_time="2026-12-02 08:35:00") == []
    assert pos.ticket in b2.open_positions


@pytest.mark.tier2
def test_f5_t2_empty_or_whitespace_candle_time_handled_gracefully(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=tmp_path / "ws.csv", ledger_file=tmp_path / "wsl.csv")
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0, candle_time="2026-12-02 08:35:00")
    assert pos is not None
    ev = b.on_tick(2652.0, 2648.0, 2651.0, candle_time="  ")
    assert isinstance(ev, list)


@pytest.mark.tier2
def test_f5_t2_newly_opened_trade_in_run_24_7_service_not_ticked_until_next_m5_bar(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")

    ens = build_constant_prob_ensemble(tmp_path / "models/f5_svc.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5_1 = make_m5_pullback_candles(300, 2650.0, "BUY", end_time=datetime(2026, 12, 2, 8, 35, 0), data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    # Second poll on SAME candle_bar_time (08:35) with an extreme wick that would hit SL if not deduplicated
    df_m5_same = df_m5_1.copy()
    df_m5_same.loc[df_m5_same.index[-1], "low"] = 2600.0

    calls = {"m5": 0}

    def _fetch(sym, tf="M5", bars=100, **kw):
        if tf == "H1":
            return df_h1
        calls["m5"] += 1
        return df_m5_1 if calls["m5"] == 1 else df_m5_same

    monkeypatch.setattr(alt, "fetch_live_candles", _fetch)
    router = FakeTelegramRouter(stop_after_empty=2)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=2, step_sec=30.0)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    shadow_broker = isolated_e2e_env["shadow_broker"]
    assert len(shadow_broker.open_positions) == 1
    assert len(shadow_broker.closed_positions) == 0
    assert len(broker.open_positions) == 0


@pytest.mark.tier2
def test_f5_t2_time_expiration_checked_once_per_candle(tmp_path):
    b = OctaBrokerAdapter(initial_demo_equity=2000.0, csv_file=tmp_path / "exp.csv", ledger_file=tmp_path / "expl.csv")
    t0 = datetime(2026, 12, 2, 6, 0, 0, tzinfo=timezone.utc)
    pos = b.execute_order("BUY", 0.01, 2650.0, sl=2640.0, tp1=2665.0, tp2=2680.0, max_hold_hours=1.0, candle_time="2026-12-02 06:00:00")
    assert pos is not None
    pos.open_time = t0.strftime("%Y-%m-%d %H:%M:%S")
    b._save_open_positions()

    ev1 = b.on_tick(2652.0, 2648.0, 2651.0, now_utc=t0 + timedelta(hours=2), candle_time="2026-12-02 08:00:00")
    assert len(ev1) == 1 and "TIME_STOP_1H" in ev1[0]
    ev2 = b.on_tick(2652.0, 2648.0, 2651.0, now_utc=t0 + timedelta(hours=2), candle_time="2026-12-02 08:00:00")
    assert ev2 == []
