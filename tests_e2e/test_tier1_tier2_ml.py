from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_pipeline import (
    FEATURE_COLUMNS,
    compute_indicator_dataframe,
    extract_features_from_row,
)
from src.ml_meta_filter import MLMetaFilter
from tests_e2e.conftest import (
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


# =============================================================================
# F10: $0.52 Cost Drag Unification (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f10_t1_ml_meta_filter_applies_0_52_cost_drag_formula(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_052.pkl", prob=0.60)
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_m5 = make_m5_pullback_candles(60, 2650.0, "BUY")
    df_proc = compute_indicator_dataframe(df_m5)

    decision = flt.evaluate_candidate(
        candidate_action="BUY",
        strategy_name="H1_TREND_M5_PULLBACK",
        df_m5=df_proc,
        h1_trend_bias=1,
        h1_dist_ema50=0.2,
        risk_usd=4.50,
        min_expected_R=0.15,
        reward_to_risk=1.5,
    )
    expected = round((0.60 * 1.5) - (0.40 * 1.0) - (0.52 / 4.50), 3)
    assert decision.predicted_win_prob == 0.60
    assert decision.expected_R == pytest.approx(expected, abs=1e-3)
    assert decision.decision == "TAKE"


@pytest.mark.tier1
def test_f10_t1_ml_meta_filter_gates_take_vs_abstain_around_0_15R_with_0_52_drag(tmp_path):
    # At win_prob=0.50, R=1.5, risk_usd=4.50:
    # - Old $0.35 drag -> +0.172R (wrongly TAKE)
    # - Unified $0.52 drag -> +0.134R < 0.15R (correctly ABSTAIN)
    ens_path = build_constant_prob_ensemble(tmp_path / "m_gate.pkl", prob=0.50)
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"))

    decision = flt.evaluate_candidate(
        candidate_action="BUY",
        strategy_name="H1_TREND_M5_PULLBACK",
        df_m5=df_proc,
        h1_trend_bias=1,
        h1_dist_ema50=0.1,
        risk_usd=4.50,
        min_expected_R=0.15,
        reward_to_risk=1.5,
    )
    assert decision.expected_R == pytest.approx(0.134, abs=1e-3)
    assert decision.decision == "ABSTAIN"


@pytest.mark.tier1
def test_f10_t1_ml_meta_filter_respects_custom_reward_to_risk_under_0_52_drag(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_rr.pkl", prob=0.50)
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"))

    decision = flt.evaluate_candidate(
        candidate_action="BUY",
        strategy_name="LIQUIDITY_SWEEP_REVERSAL",
        df_m5=df_proc,
        h1_trend_bias=1,
        h1_dist_ema50=0.1,
        risk_usd=4.50,
        min_expected_R=0.15,
        reward_to_risk=2.0,
    )
    expected = round((0.50 * 2.0) - 0.50 - (0.52 / 4.50), 3)
    assert decision.expected_R == pytest.approx(expected, abs=1e-3)
    assert decision.decision == "TAKE"


@pytest.mark.tier1
def test_f10_t1_train_master_model_total_friction_is_0_52_and_no_double_slippage_on_loss(isolated_e2e_env):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]
    assert tmm.TOTAL_FRICTION_USD == pytest.approx(0.52, abs=1e-6)

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)

    df_cand, _ = tmm.extract_candidate_dataset(df_m5, df_h1)
    losses = df_cand[df_cand["outcome"] == "LOSS"]
    assert not losses.empty
    # Verify SL exit does not double-subtract BENCHMARK_SLIPPAGE_USD (-0.10 beyond -initial_risk_usd)
    for _, row in losses.head(10).iterrows():
        double_slipped = round(-float(row["initial_risk_usd"]) - 0.10, 2)
        if row["net_pnl"] < -float(row["initial_risk_usd"]):
            assert row["net_pnl"] != pytest.approx(double_slipped, abs=0.005)


@pytest.mark.tier1
def test_f10_t1_train_master_model_uses_per_candidate_tp_mult_in_exp_R(isolated_e2e_env):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)

    df_cand, _ = tmm.extract_candidate_dataset(df_m5, df_h1)
    assert "tp_mult" in df_cand.columns
    assert set(df_cand["tp_mult"].unique()) - {1.5}, "Expected candidates with tp_mult != 1.5 (e.g. 2.0 or 1.8)"

    metrics = tmm.train_and_deploy()
    pkg = joblib.load(tmp_path / "models/xauusd_master_ensemble.pkl")

    split_idx = int(len(df_cand) * 0.80)
    df_test = df_cand.iloc[split_idx:].copy().reset_index(drop=True)
    X_test_sc = pkg["scaler"].transform(df_test[pkg["feature_cols"]])
    p_raw = (pkg["xgb_model"].predict_proba(X_test_sc)[:, 1] * 0.55) + (pkg["lgb_model"].predict_proba(X_test_sc)[:, 1] * 0.45)
    p_cal = pkg["calibrator"].predict(p_raw)
    cost_R = 0.52 / df_test["initial_risk_usd"].values
    expected_mean_R = round(float(np.mean((p_cal * df_test["tp_mult"].values) - (1.0 - p_cal) - cost_R)), 4)

    assert metrics["mean_expected_R"] == pytest.approx(expected_mean_R, abs=1e-3)


@pytest.mark.tier2
def test_f10_t2_risk_usd_floor_clamped_at_1_00_for_cost_drag(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_floor.pkl", prob=0.60)
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"))

    decision = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.0, risk_usd=0.25, reward_to_risk=1.5)
    expected = round((0.60 * 1.5) - 0.40 - (0.52 / 1.0), 3)
    assert decision.expected_R == pytest.approx(expected, abs=1e-3)


@pytest.mark.tier2
def test_f10_t2_large_risk_usd_100_reduces_cost_drag_proportionally(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_big.pkl", prob=0.60)
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"))

    decision = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.0, risk_usd=100.0, reward_to_risk=1.5)
    expected = round((0.60 * 1.5) - 0.40 - (0.52 / 100.0), 3)
    assert decision.expected_R == pytest.approx(expected, abs=1e-3)


@pytest.mark.tier2
def test_f10_t2_macro_headwind_raises_hurdle_to_0_40R_under_0_52_drag(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")  # Exercise M5 pullback through MLMetaFilter

    # With prob=0.59, R=1.5, risk_usd=6.5 -> exp_R = (0.59*1.5) - 0.41 - (0.52/6.5) = 0.395 (< 0.40 headwind hurdle -> ABSTAIN; legacy $0.35 drag -> 0.421 TAKE)
    ens = build_constant_prob_ensemble(tmp_path / "models/f10_macro.pkl", prob=0.59)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))

    monkeypatch.setattr(
        alt.macro_compass,
        "get_snapshot",
        lambda force_refresh=False: alt.MacroSnapshot(
            dxy_price=106.0, dxy_change_pct=0.8, us10y_yield=4.6, us10y_change_bps=6.0,
            concordance_score=-0.65, regime="BEARISH_HEADWIND", summary="Headwind",
            timestamp="2026-12-02T08:35:00Z", is_live=False,
        ),
    )
    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    setup = alt.analyze_with_6_master_upgrades(df_m5, alt.ProductionRuntimeManager())
    assert setup["ml_decision"] == "ABSTAIN"
    assert setup["ml_expected_R"] == pytest.approx(0.395, abs=1e-3)


@pytest.mark.tier2
def test_f10_t2_hold_action_returns_abstain_zero_expected_R(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_hold.pkl", prob=0.80)
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(30, 2650.0, "BUY"))
    dec = flt.evaluate_candidate("HOLD", "HOLD", df_proc)
    assert dec.decision == "ABSTAIN"
    assert dec.expected_R == 0.0


@pytest.mark.tier2
def test_f10_t2_missing_calibrator_with_require_calibration_abstains_with_minus_1R(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_nocal.pkl", prob=0.80)
    pkg = joblib.load(ens_path)
    pkg["calibrator"] = None
    joblib.dump(pkg, ens_path)

    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(30, 2650.0, "BUY"))
    dec = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.1)
    assert dec.decision == "ABSTAIN"
    assert dec.expected_R == -1.0


# =============================================================================
# F11: M5/M15 Feature Parity (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f11_t1_compute_indicator_dataframe_uses_96_bar_vwap_for_m15_and_288_for_m5():
    # Create 150 M15 bars: first 54 bars at 2500.0, last 96 bars at 2650.0.
    # A 96-bar rolling VWAP on the final bar equals ~2650.0 (excludes bars 0..53),
    # whereas a 288-bar rolling VWAP averages in the 54 bars at 2500.0 (~2596.0)!
    ts_m15 = pd.date_range("2026-12-01 00:00:00", periods=150, freq="15min")
    prices = np.array([2500.0] * 54 + [2650.0] * 96, dtype=float)
    df_m15 = pd.DataFrame(
        {
            "timestamp": ts_m15,
            "open": prices,
            "high": prices + 1.0,
            "low": prices - 1.0,
            "close": prices,
            "volume": np.full(150, 100.0),
        }
    )
    proc_m15 = compute_indicator_dataframe(df_m15, timeframe="M15")
    assert proc_m15["session_vwap"].iloc[-1] == pytest.approx(2650.0, abs=0.5)

    # Same data treated as M5 (288-bar VWAP) retains the older 2500.0 bars
    proc_m5 = compute_indicator_dataframe(df_m15, timeframe="M5")
    assert proc_m5["session_vwap"].iloc[-1] < 2610.0


@pytest.mark.tier1
@pytest.mark.parametrize(
    "strategy_name,exp_pull,exp_donch,exp_sweep",
    [
        ("H1_TREND_M5_PULLBACK", 1.0, 0.0, 0.0),
        ("DONCHIAN_BREAKOUT", 0.0, 1.0, 0.0),
        ("LIQUIDITY_SWEEP_REVERSAL", 0.0, 0.0, 1.0),
        ("SESSION_BREAKOUT_CONTINUATION", 0.0, 0.0, 0.0),
        ("VWAP_EMA_PULLBACK", 1.0, 0.0, 0.0),
    ],
)
def test_f11_t1_extract_features_from_row_maps_all_m5_and_m15_strategy_flags(strategy_name, exp_pull, exp_donch, exp_sweep):
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"))
    row = df_proc.iloc[-1].to_dict()
    feat = extract_features_from_row(row, "BUY", strategy_name)
    assert list(feat.columns) == FEATURE_COLUMNS
    assert feat["is_pullback"].iloc[0] == exp_pull
    assert feat["is_donchian"].iloc[0] == exp_donch
    assert feat["is_liquidity_sweep"].iloc[0] == exp_sweep
    assert not feat.isna().any().any()


@pytest.mark.tier1
def test_f11_t1_analyze_passes_df_m15_proc_to_ml_filter_for_m15_strategies(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 40, 0, tzinfo=timezone.utc))

    df_h1 = make_h1_candles(120, 2650.0, "bull", end_time=datetime(2026, 12, 2, 8, 0, 0), data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_for_m15_breakout_candles(n_m15=100, base_price=2650.0, side="BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")  # Let SessionBreakoutContinuationStrategy (M15) win priority

    received_dfs = []
    orig_eval = alt.meta_filter.evaluate_candidate

    def _spy_eval(*args, **kwargs):
        df_arg = kwargs.get("df_m5") if "df_m5" in kwargs else args[2]
        received_dfs.append((kwargs.get("strategy_name", args[1] if len(args) > 1 else ""), df_arg.copy()))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(alt.meta_filter, "evaluate_candidate", _spy_eval)

    setup = alt.analyze_with_6_master_upgrades(df_m5, alt.ProductionRuntimeManager())
    assert setup["strategy"] == "SESSION_BREAKOUT_CONTINUATION"
    assert len(received_dfs) >= 1
    for strat_name, passed_df in received_dfs:
        assert strat_name == "SESSION_BREAKOUT_CONTINUATION"
        # M15 resampled dataframe has ~100 rows (<= 1/3 of 300 M5 rows)
        assert len(passed_df) == 100
        assert len(passed_df) < len(df_m5)


@pytest.mark.tier1
def test_f11_t1_analyze_passes_df_m15_proc_for_vwap_ema_pullback_and_liquidity_sweep_m15(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")

    # Part A: VWAP_EMA_PULLBACK on M15 (ENABLE_M15_VWAP="1", outside 07-15 UTC breakout window)
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 18, 10, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("ENABLE_M15_VWAP", "1")
    df_h1_vwap = make_h1_candles(120, 2650.0, "bull", end_time=datetime(2026, 12, 2, 18, 0, 0), data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    ts_vwap = pd.date_range(end=datetime(2026, 12, 2, 18, 10, 0), periods=300, freq="5min")
    base_ramp = np.linspace(2630.0, 2660.0, 300)
    opens_v = base_ramp.copy()
    closes_v = base_ramp + 0.15
    highs_v = closes_v + 0.8
    lows_v = opens_v - 0.8
    # Final M15 bar (18:00, 18:05, 18:10): touch EMA50 (~2653) with >=40% lower wick & bullish close > VWAP & EMA200
    opens_v[-3:] = [2657.0, 2656.0, 2657.0]
    lows_v[-3:] = [2651.5, 2652.0, 2655.0]
    highs_v[-3:] = [2658.0, 2658.5, 2659.5]
    closes_v[-3:] = [2656.0, 2657.5, 2659.0]
    df_m5_vwap = pd.DataFrame(
        {
            "timestamp": ts_vwap,
            "open": np.round(opens_v, 2),
            "high": np.round(highs_v, 2),
            "low": np.round(lows_v, 2),
            "close": np.round(closes_v, 2),
            "volume": np.full(300, 300.0),
            "tick_volume": np.full(300, 300.0),
            "data_source": "BROKER_MT5_SPOT",
            "is_broker_spot": True,
            "is_futures_proxy": False,
        }
    )

    received_vwap = []
    orig_eval = alt.meta_filter.evaluate_candidate

    def _spy_vwap(*args, **kwargs):
        df_arg = kwargs.get("df_m5") if "df_m5" in kwargs else args[2]
        received_vwap.append((kwargs.get("strategy_name", args[1] if len(args) > 1 else ""), df_arg.copy()))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(alt.meta_filter, "evaluate_candidate", _spy_vwap)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1_vwap)
    alt._H1_CACHE["timestamp"] = 0.0
    setup_vwap = alt.analyze_with_6_master_upgrades(df_m5_vwap, alt.ProductionRuntimeManager())
    assert setup_vwap["strategy"] == "VWAP_EMA_PULLBACK"
    assert received_vwap and all(s == "VWAP_EMA_PULLBACK" and len(d) == 100 for s, d in received_vwap)

    # Part B: LIQUIDITY_SWEEP_REVERSAL on M15 (len(df_m15_proc) >= 20) vs M5 fallback (len(df_m15_proc) < 20)
    monkeypatch.setenv("ENABLE_M15_VWAP", "0")
    monkeypatch.setenv("SWEEP_ONLY_MODE", "1")
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 40, 0, tzinfo=timezone.utc))
    df_h1_sw = make_h1_candles(120, 2650.0, "bull", end_time=datetime(2026, 12, 2, 8, 0, 0), data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1_sw)

    ts_sw = pd.date_range(end=datetime(2026, 12, 2, 8, 40, 0), periods=300, freq="5min")
    o_sw = np.full(300, 2650.0)
    c_sw = np.full(300, 2650.5)
    h_sw = np.full(300, 2652.0)
    l_sw = np.full(300, 2648.5)
    # Prev M15 bar (-6:-3): sweeps below ASIA_LOW (2648.5) to 2646.5, closes back inside at 2649.5
    o_sw[-6:-3] = [2649.5, 2649.0, 2648.0]
    l_sw[-6:-3] = [2647.5, 2646.5, 2647.5]
    h_sw[-6:-3] = [2650.5, 2649.5, 2650.0]
    c_sw[-6:-3] = [2649.0, 2648.0, 2649.5]
    # Curr M15 bar (-3:): bullish confirmation close above prev_close
    o_sw[-3:] = [2649.5, 2650.5, 2651.5]
    l_sw[-3:] = [2649.0, 2650.0, 2651.0]
    h_sw[-3:] = [2651.0, 2652.0, 2653.0]
    c_sw[-3:] = [2650.5, 2651.5, 2652.5]
    df_m5_sw = pd.DataFrame(
        {
            "timestamp": ts_sw,
            "open": o_sw,
            "high": h_sw,
            "low": l_sw,
            "close": c_sw,
            "volume": np.full(300, 300.0),
            "tick_volume": np.full(300, 300.0),
            "data_source": "BROKER_MT5_SPOT",
            "is_broker_spot": True,
            "is_futures_proxy": False,
        }
    )
    received_sw = []

    def _spy_sw(*args, **kwargs):
        df_arg = kwargs.get("df_m5") if "df_m5" in kwargs else args[2]
        received_sw.append((kwargs.get("strategy_name", args[1] if len(args) > 1 else ""), df_arg.copy()))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(alt.meta_filter, "evaluate_candidate", _spy_sw)
    alt._H1_CACHE["timestamp"] = 0.0
    setup_sw_m15 = alt.analyze_with_6_master_upgrades(df_m5_sw, alt.ProductionRuntimeManager())
    assert setup_sw_m15["strategy"] == "LIQUIDITY_SWEEP_REVERSAL"
    assert received_sw and all(s == "LIQUIDITY_SWEEP_REVERSAL" and len(d) == 100 for s, d in received_sw)

    # M5 fallback when len(df_m15_proc) < 20 (54 M5 bars -> 18 M15 bars -> df_m15_proc is None)
    df_m5_short = df_m5_sw.iloc[-54:].copy().reset_index(drop=True)
    # Ensure prev M5 bar (-2) sweeps ASIA_LOW and last M5 bar (-1) confirms bullishly
    df_m5_short.loc[df_m5_short.index[-2], ["open", "high", "low", "close"]] = [2649.5, 2650.5, 2646.5, 2649.5]
    df_m5_short.loc[df_m5_short.index[-1], ["open", "high", "low", "close"]] = [2649.6, 2653.0, 2649.2, 2652.5]
    received_sw.clear()
    alt._H1_CACHE["timestamp"] = 0.0
    setup_sw_m5 = alt.analyze_with_6_master_upgrades(df_m5_short, alt.ProductionRuntimeManager())
    assert setup_sw_m5["strategy"] == "LIQUIDITY_SWEEP_REVERSAL"
    assert received_sw and all(s == "LIQUIDITY_SWEEP_REVERSAL" and len(d) == 54 for s, d in received_sw)


@pytest.mark.tier1
def test_f11_t1_get_fast_m5_and_run_24_7_service_fetch_at_least_288_m5_bars(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)

    requested_bars = []

    def _spy_fetch(symbol, timeframe="M5", bars=100, **kw):
        requested_bars.append((timeframe, bars))
        return df_h1 if timeframe == "H1" else df_m5

    monkeypatch.setattr(alt, "fetch_live_candles", _spy_fetch)
    alt.get_fast_m5()

    router = FakeTelegramRouter(stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    m5_requests = [b for tf, b in requested_bars if tf == "M5"]
    assert len(m5_requests) >= 2
    assert all(b >= 288 for b in m5_requests), f"Expected all M5 fetches >= 288 bars, got {m5_requests}"


@pytest.mark.tier1
def test_f11_t1_train_master_model_extracts_both_m5_and_m15_candidates_with_feature_parity(isolated_e2e_env):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)

    df_cand, _ = tmm.extract_candidate_dataset(df_m5, df_h1)
    assert not df_cand.empty
    for col in FEATURE_COLUMNS:
        assert col in df_cand.columns
        assert not df_cand[col].isna().any()
    # Expect both M5 strategies and M15 strategies represented (or timeframe column / M15 strategy names)
    strats = set(df_cand["strategy"].unique())
    m15_strats = {"SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK", "LIQUIDITY_SWEEP_M15", "LIQUIDITY_SWEEP_REVERSAL"}
    has_m15 = bool(strats & m15_strats) or ("timeframe" in df_cand.columns and "M15" in set(df_cand["timeframe"].unique()))
    assert has_m15, f"Expected M15 candidates in extract_candidate_dataset, got strategies={strats}"


@pytest.mark.tier2
def test_f11_t2_compute_indicator_dataframe_backward_compatible_without_timeframe_arg():
    df_m5 = make_m5_pullback_candles(60, 2650.0, "BUY")
    df_proc = compute_indicator_dataframe(df_m5)
    for col in ("ema_20", "ema_50", "ema_200", "atr", "rsi", "session_vwap", "dist_vwap_atr", "h1_trend_bias"):
        assert col in df_proc.columns


@pytest.mark.tier2
def test_f11_t2_compute_indicator_dataframe_h1_uses_24_bar_vwap():
    ts_h1 = pd.date_range("2026-12-01 00:00:00", periods=40, freq="1h")
    prices = np.array([2500.0] * 16 + [2650.0] * 24, dtype=float)
    df_h1 = pd.DataFrame(
        {
            "timestamp": ts_h1,
            "open": prices,
            "high": prices + 1.0,
            "low": prices - 1.0,
            "close": prices,
            "volume": np.full(40, 100.0),
        }
    )
    proc_h1 = compute_indicator_dataframe(df_h1, timeframe="H1")
    assert proc_h1["session_vwap"].iloc[-1] == pytest.approx(2650.0, abs=0.5)


@pytest.mark.tier2
def test_f11_t2_extract_features_from_row_handles_missing_keys_and_hold_side():
    feat = extract_features_from_row({}, "HOLD", "UNKNOWN")
    assert list(feat.columns) == FEATURE_COLUMNS
    assert feat["side_code"].iloc[0] == 0.0
    assert not feat.isna().any().any()


@pytest.mark.tier2
def test_f11_t2_analyze_passes_m5_df_proc_for_m5_pullback_strategy(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("ENABLE_H1_CTA_SIGNALS", "0")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="BROKER_MT5_SPOT", is_broker_spot=True)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    received_lens = []
    orig_eval = alt.meta_filter.evaluate_candidate

    def _spy_eval(*args, **kwargs):
        df_arg = kwargs.get("df_m5") if "df_m5" in kwargs else args[2]
        received_lens.append(len(df_arg))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(alt.meta_filter, "evaluate_candidate", _spy_eval)
    setup = alt.analyze_with_6_master_upgrades(df_m5, alt.ProductionRuntimeManager())
    assert setup["strategy"] == "H1_TREND_M5_PULLBACK"
    assert received_lens and all(n == 300 for n in received_lens)


@pytest.mark.tier2
def test_f11_t2_h1_merge_asof_strictly_causal_no_future_leakage():
    h1_ts = pd.date_range("2026-12-02 08:00:00", periods=4, freq="1h")
    # 10:00 H1 bar closes at 11:00 and jumps to 2900.0; M5 bar at 10:55 must NOT see 2900.0!
    df_h1 = pd.DataFrame(
        {
            "timestamp": h1_ts,
            "open": [2650.0, 2650.0, 2900.0, 2900.0],
            "high": [2652.0, 2652.0, 2905.0, 2905.0],
            "low": [2648.0, 2648.0, 2895.0, 2895.0],
            "close": [2650.0, 2650.0, 2900.0, 2900.0],
        }
    )
    m5_ts = pd.date_range("2026-12-02 09:30:00", "2026-12-02 11:05:00", freq="5min")
    df_m5 = pd.DataFrame(
        {
            "timestamp": m5_ts,
            "open": [2650.0] * len(m5_ts),
            "high": [2651.0] * len(m5_ts),
            "low": [2649.0] * len(m5_ts),
            "close": [2650.0] * len(m5_ts),
        }
    )
    proc = compute_indicator_dataframe(df_m5, df_h1=df_h1, timeframe="M5")
    row_1055 = proc[proc["timestamp"] == pd.Timestamp("2026-12-02 10:55:00")].iloc[0]
    row_1100 = proc[proc["timestamp"] == pd.Timestamp("2026-12-02 11:00:00")].iloc[0]
    assert row_1055["h1_close"] == 2650.0
    assert row_1100["h1_close"] == 2900.0


# =============================================================================
# F12: Matched scale_pos_weight & Retraining/Recalibration (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f12_t1_hermetic_train_and_deploy_produces_complete_ensemble_and_report(isolated_e2e_env):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)

    metrics = tmm.train_and_deploy()
    ens_file = tmp_path / "models/xauusd_master_ensemble.pkl"
    rep_file = tmp_path / "reports/master_ensemble_production_report.json"
    assert ens_file.exists()
    assert rep_file.exists()

    pkg = joblib.load(ens_file)
    for k in ("model_type", "xgb_model", "lgb_model", "calibrator", "scaler", "feature_cols", "metrics", "created_at", "train_samples", "data_sha256"):
        assert k in pkg
    assert pkg["feature_cols"] == FEATURE_COLUMNS
    report = json.loads(rep_file.read_text(encoding="utf-8"))
    assert report["test_roc_auc"] == metrics["test_roc_auc"]


@pytest.mark.tier1
def test_f12_t1_calibration_submodels_match_final_model_hyperparams_and_scale_pos_weight(isolated_e2e_env, monkeypatch):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)

    xgb_inits = []
    lgb_inits = []
    orig_xgb = tmm.xgb.XGBClassifier
    orig_lgb = tmm.lgb.LGBMClassifier

    def _spy_xgb(*args, **kwargs):
        xgb_inits.append(kwargs)
        return orig_xgb(*args, **kwargs)

    def _spy_lgb(*args, **kwargs):
        lgb_inits.append(kwargs)
        return orig_lgb(*args, **kwargs)

    monkeypatch.setattr(tmm.xgb, "XGBClassifier", _spy_xgb)
    monkeypatch.setattr(tmm.lgb, "LGBMClassifier", _spy_lgb)

    tmm.train_and_deploy()

    assert len(xgb_inits) == 2
    assert len(lgb_inits) == 2

    for init_list in (xgb_inits, lgb_inits):
        m_main, m_sub = init_list[0], init_list[1]
        for param in ("n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree"):
            assert param in m_sub, f"Sub-model missing matched param {param}"
            assert m_sub[param] == m_main[param]
        assert "scale_pos_weight" in m_sub and m_sub["scale_pos_weight"] > 0
        if m_main["scale_pos_weight"] > 1.5:
            assert m_sub["scale_pos_weight"] > 1.25, (
                f"Sub-model scale_pos_weight={m_sub['scale_pos_weight']} looks hardcoded near 1.0"
            )
        rel_diff_main = abs(m_sub["scale_pos_weight"] - m_main["scale_pos_weight"]) / max(m_main["scale_pos_weight"], 1e-6)
        assert rel_diff_main <= 0.25, (
            f"Sub-model scale_pos_weight {m_sub['scale_pos_weight']} drifted >25% from main {m_main['scale_pos_weight']}"
        )


@pytest.mark.tier1
def test_f12_t1_calibration_scaler_fit_only_on_sub_train_no_leakage(isolated_e2e_env, monkeypatch):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)

    fit_lengths = []
    orig_fit = tmm.StandardScaler.fit
    orig_fit_transform = tmm.StandardScaler.fit_transform

    def _spy_fit(self, X, y=None):
        fit_lengths.append(len(X))
        return orig_fit(self, X, y)

    def _spy_fit_transform(self, X, y=None, **fit_params):
        fit_lengths.append(len(X))
        return orig_fit_transform(self, X, y, **fit_params)

    monkeypatch.setattr(tmm.StandardScaler, "fit", _spy_fit)
    monkeypatch.setattr(tmm.StandardScaler, "fit_transform", _spy_fit_transform)
    metrics = tmm.train_and_deploy()

    # Must have a scaler fit strictly on sub_train (~70% of train_samples) for calibration, separate from full train_samples
    train_n = metrics["train_samples"]
    assert len(fit_lengths) >= 2, "Expected separate scaler_sub fit strictly on X_sub_tr without calibration-split leakage"
    assert any(n < train_n for n in fit_lengths), f"Expected sub-train scaler fit < {train_n}, got {fit_lengths}"


@pytest.mark.tier1
def test_f12_t1_retrained_ensemble_loads_into_ml_meta_filter_and_calibrator_is_monotonic(isolated_e2e_env):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)
    tmm.train_and_deploy()

    ens_path = tmp_path / "models/xauusd_master_ensemble.pkl"
    pkg = joblib.load(ens_path)
    cal = pkg["calibrator"]
    probs = cal.predict(np.array([0.05, 0.25, 0.50, 0.75, 0.95]))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.all(np.diff(probs) >= -1e-9)

    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"))
    dec = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.2, risk_usd=5.0)
    assert dec.decision in ("TAKE", "ABSTAIN")
    assert 0.0 <= dec.predicted_win_prob <= 1.0


@pytest.mark.tier1
def test_f12_t1_hermetic_ensemble_standalone_artifacts_and_report_schema(isolated_e2e_env):
    import hashlib

    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    m5_csv = tmp_path / "data/raw/XAUUSD_M5_60d_max.csv"
    h1_csv = tmp_path / "data/raw/XAUUSD_1H_2years.csv"
    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(m5_csv, index=False)
    df_h1.to_csv(h1_csv, index=False)
    expected_sha256 = hashlib.sha256(m5_csv.read_bytes()).hexdigest()

    metrics = tmm.train_and_deploy()

    ens_file = tmp_path / "models/xauusd_master_ensemble.pkl"
    xgb_file = tmp_path / "models/xgboost_model.pkl"
    lgb_file = tmp_path / "models/lightgbm_model.pkl"
    scaler_file = tmp_path / "models/scaler.pkl"
    fcols_file = tmp_path / "models/feature_columns.pkl"
    rep_file = tmp_path / "reports/master_ensemble_production_report.json"
    for artifact in (ens_file, xgb_file, lgb_file, scaler_file, fcols_file, rep_file):
        assert artifact.exists(), f"Missing trained artifact {artifact}"

    pkg = joblib.load(ens_file)
    assert pkg["feature_cols"] == FEATURE_COLUMNS
    assert joblib.load(fcols_file) == FEATURE_COLUMNS
    assert pkg["scaler"].n_features_in_ == len(FEATURE_COLUMNS)
    assert joblib.load(scaler_file).n_features_in_ == len(FEATURE_COLUMNS)
    assert pkg["data_sha256"] == expected_sha256
    xgb_spw = pkg["xgb_model"].get_params()["scale_pos_weight"]
    lgb_spw = pkg["lgb_model"].get_params()["scale_pos_weight"]
    assert xgb_spw > 1.0 and lgb_spw > 1.0
    assert xgb_spw == pytest.approx(lgb_spw, rel=1e-6)
    assert pkg["calibrator"] is not None
    assert getattr(pkg["calibrator"], "out_of_bounds", None) == "clip"

    rep = json.loads(rep_file.read_text(encoding="utf-8"))
    assert rep["test_samples"] > 0
    assert set(rep["feature_importances"].keys()) == set(FEATURE_COLUMNS)
    assert rep["mean_expected_R"] == pytest.approx(metrics["mean_expected_R"], abs=1e-6)

    # Verify M3 per-candidate tp_mult & $0.52 cost drag in hermetic report
    df_cand, _ = tmm.extract_candidate_dataset(df_m5, df_h1)
    assert "tp_mult" in df_cand.columns
    split_idx = int(len(df_cand) * 0.80)
    df_test = df_cand.iloc[split_idx:].copy().reset_index(drop=True)
    X_test_sc = pkg["scaler"].transform(df_test[pkg["feature_cols"]])
    p_raw = (pkg["xgb_model"].predict_proba(X_test_sc)[:, 1] * 0.55) + (pkg["lgb_model"].predict_proba(X_test_sc)[:, 1] * 0.45)
    p_cal = pkg["calibrator"].predict(p_raw)
    cost_R = 0.52 / df_test["initial_risk_usd"].values
    expected_mean_R = round(float(np.mean((p_cal * df_test["tp_mult"].values) - (1.0 - p_cal) - cost_R)), 4)
    assert rep["mean_expected_R"] == pytest.approx(expected_mean_R, abs=1e-3)


@pytest.mark.tier2
def test_f12_t2_calibrator_clips_out_of_bounds_raw_probabilities(isolated_e2e_env, monkeypatch):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)
    tmm.train_and_deploy()

    ens_path = tmp_path / "models/xauusd_master_ensemble.pkl"
    pkg = joblib.load(ens_path)
    cal = pkg["calibrator"]
    assert getattr(cal, "out_of_bounds", None) == "clip"
    clipped = cal.predict(np.array([-0.5, 0.0, 1.0, 1.5]))
    assert not np.any(np.isnan(clipped))
    assert np.all((clipped >= 0.0) & (clipped <= 1.0))
    assert np.all(np.diff(clipped) >= -1e-9)

    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(60, 2650.0, "BUY"))

    # 1. Feed out-of-bounds raw ensemble probabilities (-0.5 and 1.5) through trained calibrator + MLMetaFilter
    decisions = []
    for raw_p in (-0.5, 1.5):
        monkeypatch.setattr(flt.ensemble["xgb_model"], "predict_proba", lambda X, p=raw_p: np.array([[1.0 - p, p]]))
        monkeypatch.setattr(flt.ensemble["lgb_model"], "predict_proba", lambda X, p=raw_p: np.array([[1.0 - p, p]]))
        dec = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.2, risk_usd=5.0)
        assert "Calibrator error" not in dec.filter_reason
        assert "ML inference error" not in dec.filter_reason
        assert np.isfinite(dec.expected_R)
        assert dec.expected_R != -1.0  # -1.0 is the error sentinel; clipped prob=0.0 yields -1.0 - cost_drag_R
        expected_p = round(float(np.clip(cal.predict(np.array([raw_p]))[0], 0.0, 1.0)), 4)
        assert dec.predicted_win_prob == pytest.approx(expected_p, abs=1e-4)
        assert 0.0 <= dec.predicted_win_prob <= 1.0
        decisions.append(dec)

    assert decisions[1].predicted_win_prob >= decisions[0].predicted_win_prob

    # 2. If calibrator itself emits out-of-bounds scores (-0.25 / 1.35), MLMetaFilter clips predicted_win_prob to [0.0, 1.0]
    class _OutOfBoundsCalibrator:
        def __init__(self, val: float):
            self.val = val

        def predict(self, arr):
            return np.full(len(arr), self.val, dtype=float)

    for bad_cal_val, expected_clipped in ((-0.25, 0.0), (1.35, 1.0)):
        flt.ensemble["calibrator"] = _OutOfBoundsCalibrator(bad_cal_val)
        dec = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.2, risk_usd=5.0)
        assert "Calibrator error" not in dec.filter_reason
        assert dec.predicted_win_prob == expected_clipped


@pytest.mark.tier2
def test_f12_t2_chronological_split_purges_overlapping_dev_trades(isolated_e2e_env):
    tmm = isolated_e2e_env["tmm"]
    tmp_path = isolated_e2e_env["tmp_path"]

    df_m5, df_h1 = make_training_dataset(900, 2650.0)
    df_m5.to_csv(tmp_path / "data/raw/XAUUSD_M5_60d_max.csv", index=False)
    df_h1.to_csv(tmp_path / "data/raw/XAUUSD_1H_2years.csv", index=False)

    df_cand, _ = tmm.extract_candidate_dataset(df_m5, df_h1)
    metrics = tmm.train_and_deploy()
    split_idx = int(len(df_cand) * 0.80)
    df_dev = df_cand.iloc[:split_idx]
    df_test = df_cand.iloc[split_idx:]
    purged_dev = df_dev[df_dev["exit_time"] < df_test["entry_time"].iloc[0]]
    assert metrics["train_samples"] == len(purged_dev)
    assert metrics["train_samples"] <= split_idx


@pytest.mark.tier2
def test_f12_t2_ml_meta_filter_abstains_when_model_file_missing(tmp_path):
    flt = MLMetaFilter(model_path=tmp_path / "does_not_exist.pkl", require_calibration=True)
    assert flt.ensemble is None
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(30, 2650.0, "BUY"))
    dec = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.0)
    assert dec.decision == "ABSTAIN"
    assert dec.expected_R == -1.0


@pytest.mark.tier2
def test_f12_t2_ml_meta_filter_abstains_when_h1_features_missing_or_nan(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_h1nan.pkl", prob=0.75)
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(30, 2650.0, "BUY"))
    df_proc.loc[df_proc.index[-1], "h1_trend_bias"] = np.nan

    dec = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc)
    assert dec.decision == "ABSTAIN"
    assert dec.expected_R == -1.0


@pytest.mark.tier2
def test_f12_t2_ml_meta_filter_abstains_when_calibrator_returns_nan(tmp_path):
    ens_path = build_constant_prob_ensemble(tmp_path / "m_nan.pkl", prob=float("nan"))
    flt = MLMetaFilter(model_path=ens_path, require_calibration=True)
    df_proc = compute_indicator_dataframe(make_m5_pullback_candles(30, 2650.0, "BUY"))

    dec = flt.evaluate_candidate("BUY", "H1_TREND_M5_PULLBACK", df_proc, h1_trend_bias=1, h1_dist_ema50=0.0)
    assert dec.decision == "ABSTAIN"
    assert dec.expected_R == -1.0
