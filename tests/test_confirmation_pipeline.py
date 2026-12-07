from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd

from src.confirmation_pipeline import evaluate_8_gates
from src.realtime.economic_calendar import NewsCalendarFilter


def _sample_df(n: int = 60) -> pd.DataFrame:
    base = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        ts = base + timedelta(minutes=5 * i)
        rows.append({
            "timestamp": ts,
            "open": 3740.0,
            "high": 3742.5,
            "low": 3738.5,
            "close": 3741.0,
            "tick_volume": 100.0,
        })
    return pd.DataFrame(rows)


def test_tiered_news_blackout_fomc_and_nfp():
    nf = NewsCalendarFilter()
    fomc_dt = datetime(2026, 7, 29, 18, 0, tzinfo=timezone.utc)
    nf.cached_events = [{"date": fomc_dt.isoformat(), "title": "FOMC Statement", "country": "USD", "impact": "High"}]
    nf.last_fetch_time = fomc_dt

    # 50 minutes AFTER FOMC -> still locked under Tier 1A (+60m)
    st_after = nf.get_news_status(current_dt=fomc_dt + timedelta(minutes=50))
    assert st_after.is_locked is True
    assert st_after.tier == "TIER_1A"
    assert st_after.veto_reason_code == "NEWS_BLACKOUT_TIER1A_FOMC"

    # 65 minutes AFTER FOMC -> cleared
    st_clear = nf.get_news_status(current_dt=fomc_dt + timedelta(minutes=65))
    assert st_clear.is_locked is False


def test_8_gate_pipeline_confirmed_and_veto_codes():
    df = _sample_df(60)
    bar_ts = datetime(2026, 7, 15, 8, 35, tzinfo=timezone.utc)
    ml_take = SimpleNamespace(decision="TAKE", expected_R=0.30, predicted_win_prob=0.62, filter_reason="Approved")
    macro_ok = SimpleNamespace(concordance_score=0.35, is_live=True)
    news_ok = SimpleNamespace(is_locked=False, calendar_stale=False, veto_reason_code=None, reason="Clear")
    risk_ok = SimpleNamespace(approved=True, veto_reason="")

    res = evaluate_8_gates(
        is_live_mode=False,
        feed_valid=True,
        df_h1_available=True,
        timeframe_mismatch=False,
        timeframe_mismatch_reason="",
        is_broker_spot=False,
        is_futures_proxy=False,
        data_source="LIVE_WEB_SPOT_XAUUSD",
        spot_price=3741.2,
        bar_close=3741.0,
        atr_m5=4.0,
        bar_ts=bar_ts,
        utc_dt=bar_ts,
        strategy_name="LIQUIDITY_SWEEP_REVERSAL",
        action="BUY",
        sl=3736.0,
        bar_time_str=bar_ts.isoformat(),
        last_h1_cta_bar_time=None,
        h1_trend_bias=1,
        eval_df=df,
        eval_tf="M5",
        df_m5_proc=df,
        current_spread_usd=0.42,
        news_status=news_ok,
        live_news=None,
        forced_liq_tripped=False,
        macro_snap=macro_ok,
        ml_verdict=ml_take,
        cta_momentum_ok=True,
        risk_approval=risk_ok,
        open_positions_count=0,
        within_capital=True,
        capital_reason="OK",
        is_quarantined=False,
        kill_switch=False,
    )
    assert res["confirmed"] is True
    assert res["failed_gate"] is None
    assert len(res["gate_trace"]) == 8

    # Kill-switch fails Gate 7 cleanly
    res_kill = evaluate_8_gates(
        is_live_mode=False,
        feed_valid=True,
        df_h1_available=True,
        timeframe_mismatch=False,
        timeframe_mismatch_reason="",
        is_broker_spot=False,
        is_futures_proxy=False,
        data_source="LIVE_WEB_SPOT_XAUUSD",
        spot_price=3741.2,
        bar_close=3741.0,
        atr_m5=4.0,
        bar_ts=bar_ts,
        utc_dt=bar_ts,
        strategy_name="LIQUIDITY_SWEEP_REVERSAL",
        action="BUY",
        sl=3736.0,
        bar_time_str=bar_ts.isoformat(),
        last_h1_cta_bar_time=None,
        h1_trend_bias=1,
        eval_df=df,
        eval_tf="M5",
        df_m5_proc=df,
        current_spread_usd=0.42,
        news_status=news_ok,
        live_news=None,
        forced_liq_tripped=False,
        macro_snap=macro_ok,
        ml_verdict=ml_take,
        cta_momentum_ok=True,
        risk_approval=risk_ok,
        open_positions_count=0,
        within_capital=True,
        capital_reason="OK",
        is_quarantined=False,
        kill_switch=True,
    )
    assert res_kill["confirmed"] is False
    assert res_kill["failed_gate"] == "GATE_7_RISK"
    assert res_kill["veto_reason_code"] == "KILL_SWITCH_ACTIVE"


def test_gate5_opposing_news_bias_escalates_hurdle():
    from src.confirmation_pipeline import compute_gate5_min_exp_R

    macro_ok = SimpleNamespace(concordance_score=0.05, is_live=True)
    bearish_news = SimpleNamespace(gold_bias="BEARISH", risk_alert=False)
    bullish_news = SimpleNamespace(gold_bias="BULLISH", risk_alert=False)

    assert compute_gate5_min_exp_R("BUY", macro_ok, live_news=bullish_news) == 0.15
    assert compute_gate5_min_exp_R("BUY", macro_ok, live_news=bearish_news) == 0.30
    assert compute_gate5_min_exp_R("SELL", macro_ok, live_news=bullish_news) == 0.30
