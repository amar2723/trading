from datetime import datetime, timedelta, timezone

import pandas as pd

from src.strategies.bos_retest_fsm import BOSRetestFSM, compute_htf_swing_bias


def _trend_df(n: int, start: float, step: float, freq_min: int) -> pd.DataFrame:
    base = datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        c = start + i * step
        o = c - (0.3 * abs(step) if step >= 0 else -0.3 * abs(step))
        # Inject gentle swing wave so HH+HL or LL+LH pivots exist
        wave = 1.5 if (i % 6 in (2, 3)) else (-1.5 if (i % 6 in (4, 5)) else 0.0)
        rows.append({
            "timestamp": base + timedelta(minutes=freq_min * i),
            "open": o + wave,
            "high": max(o, c) + wave + 2.0,
            "low": min(o, c) + wave - 2.0,
            "close": c + wave,
        })
    return pd.DataFrame(rows)


def _m15_base_with_bos_retest_conf(retest_only: bool = False, wick_only: bool = False) -> pd.DataFrame:
    base = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    rows = []
    # 30 flat/range bars around 3700..3710
    for i in range(30):
        c = 3705.0 + (i % 3) * 1.0
        rows.append({
            "timestamp": base + timedelta(minutes=15 * i),
            "open": c - 0.5,
            "high": 3710.0,
            "low": 3700.0,
            "close": c,
        })
    # Bar 30: BOS candle or Wick-only fakeout
    if wick_only:
        rows.append({
            "timestamp": base + timedelta(minutes=15 * 30),
            "open": 3706.0,
            "high": 3714.0,
            "low": 3705.0,
            "close": 3708.0,  # closed back below 3710 swing high
        })
    else:
        rows.append({
            "timestamp": base + timedelta(minutes=15 * 30),
            "open": 3706.0,
            "high": 3716.0,
            "low": 3705.5,
            "close": 3715.5,  # strong body >= 0.5*ATR, upper 25%, > 3710 + 0.10*ATR
        })
        # Bar 31: Retest bar touches 3710 and closes back above it
        rows.append({
            "timestamp": base + timedelta(minutes=15 * 31),
            "open": 3715.0,
            "high": 3716.0,
            "low": 3709.5,
            "close": 3712.5,
        })
        if not retest_only:
            # Bar 32: Confirmation candle closes > retest_high (3716.0) + 0.05*ATR
            rows.append({
                "timestamp": base + timedelta(minutes=15 * 32),
                "open": 3712.5,
                "high": 3720.0,
                "low": 3712.0,
                "close": 3719.0,
            })
    return pd.DataFrame(rows)


def test_htf_d1_h4_h1_disagreement_rejects():
    df_d1 = _trend_df(60, 3500.0, 2.0, 1440)   # Bullish
    df_h4 = _trend_df(60, 3600.0, 1.0, 240)    # Bullish
    df_h1 = _trend_df(60, 3800.0, -1.0, 60)    # Bearish -> disagrees!
    df_m15 = _m15_base_with_bos_retest_conf()

    assert compute_htf_swing_bias(df_d1) == "BULLISH"
    assert compute_htf_swing_bias(df_h1) == "BEARISH"
    status, sig, reason = BOSRetestFSM.evaluate(df_m15, df_h1, df_h4=df_h4, df_d1=df_d1)
    assert status == "REJECT"
    assert sig is None
    assert "HTF_D1_H4_H1_DISAGREEMENT" in reason


def test_bos_retest_confirmation_confirmed_and_wait_and_wick():
    df_d1 = _trend_df(60, 3500.0, 2.0, 1440)
    df_h4 = _trend_df(60, 3600.0, 1.0, 240)
    df_h1 = _trend_df(60, 3650.0, 0.5, 60)

    # 1. Confirmed BOS -> Retest -> Confirmation Candle
    df_conf = _m15_base_with_bos_retest_conf(retest_only=False)
    status, sig, _ = BOSRetestFSM.evaluate(df_conf, df_h1, df_h4=df_h4, df_d1=df_d1, min_rr=2.0)
    assert status == "CONFIRMED"
    assert sig is not None
    assert sig.strategy_name == "BOS_RETEST_CONFIRMATION"
    assert sig.action == "BUY"
    assert sig.tp1 > sig.entry > sig.sl
    assert round((sig.tp1 - sig.entry) / (sig.entry - sig.sl), 1) == 2.0

    # 2. Retest just closed -> WAIT for confirmation candle
    df_wait = _m15_base_with_bos_retest_conf(retest_only=True)
    status_w, sig_w, reason_w = BOSRetestFSM.evaluate(df_wait, df_h1, df_h4=df_h4, df_d1=df_d1)
    assert status_w == "WAIT"
    assert sig_w is None
    assert "WAIT_CONFIRMATION" in reason_w

    # 3. Wick-only piercing swing high -> REJECT
    df_wick = _m15_base_with_bos_retest_conf(wick_only=True)
    status_k, sig_k, _ = BOSRetestFSM.evaluate(df_wick, df_h1, df_h4=df_h4, df_d1=df_d1)
    assert status_k == "REJECT"
    assert sig_k is None

    # 4. Target clearance blocked by PDH < 1.5R away -> REJECT
    status_blk, sig_blk, reason_blk = BOSRetestFSM.evaluate(
        df_conf, df_h1, df_h4=df_h4, df_d1=df_d1, liquidity_levels={"pdh": 3722.0}
    )
    assert status_blk == "REJECT"
    assert sig_blk is None
    assert "TARGET_CLEARANCE_BLOCKED" in reason_blk

    # 5. Intraday VAH obstacle < 1.5R away -> REJECT
    status_vah, _, reason_vah = BOSRetestFSM.evaluate(
        df_conf, df_h1, df_h4=df_h4, df_d1=df_d1, liquidity_levels={"vah": 3723.0}
    )
    assert status_vah == "REJECT"
    assert "TARGET_CLEARANCE_BLOCKED" in reason_vah

    # 6. Deep retest penetration (> 0.50 * ATR below broken level) -> NOT confirmed
    df_deep = df_conf.copy()
    df_deep.loc[31, "low"] = 3700.0  # > 0.50*ATR below 3710.0
    status_deep, sig_deep, _ = BOSRetestFSM.evaluate(df_deep, df_h1, df_h4=df_h4, df_d1=df_d1)
    assert status_deep != "CONFIRMED"
    assert sig_deep is None
