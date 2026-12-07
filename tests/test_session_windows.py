from datetime import datetime, timezone

from src.session_windows import classify_session_window, nymo_utc_for_date, resolve_session_windows


def test_dst_regimes_and_nymo():
    # Winter (GMT+EST): NYMO = 05:00 UTC; 07:15 is W_JUDAS, 07:35 is unobstructed W_LDN_KZ
    winter_judas = datetime(2026, 1, 15, 7, 15, tzinfo=timezone.utc)
    assert nymo_utc_for_date(winter_judas).hour == 5
    res_j = classify_session_window(winter_judas, strategy_name="DONCHIAN_BREAKOUT")
    assert res_j["session_window"] == "W_JUDAS"
    assert res_j["allowed"] is False

    winter_ldn = datetime(2026, 1, 15, 7, 35, tzinfo=timezone.utc)
    res_w = classify_session_window(winter_ldn, strategy_name="DONCHIAN_BREAKOUT")
    assert res_w["session_window"] == "W_LDN_KZ"
    assert res_w["allowed"] is True

    # Spring mismatch (GMT+EDT, Mar 16 2026): NYMO = 04:00 UTC, 21:00 UTC is in CME rollover
    spring = datetime(2026, 3, 16, 21, 5, tzinfo=timezone.utc)
    assert nymo_utc_for_date(spring).hour == 4
    res_sp = classify_session_window(spring)
    assert res_sp["session_window"] == "W_ROLL_CME"
    assert res_sp["allowed"] is False

    # Summer (BST+EDT, Jul 15 2026): Hour 09:10 UTC is W_INTER_SESSION (strong London hour)
    summer_09 = datetime(2026, 7, 15, 9, 10, tzinfo=timezone.utc)
    res_su = classify_session_window(summer_09, strategy_name="DONCHIAN_BREAKOUT")
    assert res_su["session_window"] == "W_INTER_SESSION"
    assert res_su["allowed"] is True

    # Summer LBMA AM Fix (09:30 UTC): tightens spread_mult=0.80 & tau_spike_cap=2.00
    summer_fix = datetime(2026, 7, 15, 9, 30, tzinfo=timezone.utc)
    res_fix = classify_session_window(summer_fix, strategy_name="DONCHIAN_BREAKOUT")
    assert res_fix["session_window"] == "W_LBMA_AM"
    assert res_fix["spread_mult"] == 0.80
    assert res_fix["tau_spike_cap"] == 2.00


def test_priority_precedence_and_composable_lull():
    # NY Lull (18:10 UTC) blocks raw breakout but permits VWAP_EMA_PULLBACK with 0.25R floor
    lull_dt = datetime(2026, 7, 15, 18, 10, tzinfo=timezone.utc)
    res_brk = classify_session_window(lull_dt, strategy_name="DONCHIAN_BREAKOUT")
    assert res_brk["allowed"] is False
    assert res_brk["veto_reason_code"] == "NY_LULL_NO_BREAKOUT"

    res_vwap = classify_session_window(lull_dt, strategy_name="VWAP_EMA_PULLBACK")
    assert res_vwap["allowed"] is True
    assert res_vwap["min_caution_floor_R"] == 0.25

    # Weekend shield beats everything
    wknd = datetime(2026, 7, 18, 14, 0, tzinfo=timezone.utc)
    assert resolve_session_windows(wknd)["W_WKND"] is True
    assert classify_session_window(wknd)["veto_reason_code"] == "WEEKEND_GAP_SHIELD"
