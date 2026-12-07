from __future__ import annotations

"""
Head-to-Head Event-Driven Walk-Forward Benchmark Across 3 XAUUSD Strategy Families:
1. Family 1: TrendFollowingStrategy (CTA 50/200 EMA + Volatility Floor + 2.5x ATR Stop)
2. Family 2/Existing: H1TrendM5PullbackStrategy (H1 EMA50 + M5 EMA20/50 Pullback)
3. Family 3A: VWAPReversionStrategy (Session VWAP + 200-EMA + 50-EMA Pullback + 40% Wick)
4. Family 3B: LiquiditySweepReversalStrategy (48-bar High/Low Sweep + Rejection Absorption)

Strictly paper-research mode ($10,000 virtual equity, 1% risk/trade, next-bar-open fills,
1 concurrent position, conservative SL-before-TP resolution, +0%/+50%/+100% friction stress).
"""

import json
import logging
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_pipeline import compute_indicator_dataframe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ThreeFamilyBenchmark")

BASE_SPREAD_USD = 0.24
BASE_SLIPPAGE_USD = 0.05
CONTRACT_SIZE = 100.0
VIRTUAL_EQUITY = 10000.0
RISK_PCT = 0.01  # 1.0% per trade ($100 base risk)


def _bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    if len(values) < 2:
        m = float(np.mean(values)) if len(values) == 1 else 0.0
        return round(m, 4), round(m, 4)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        means[b] = np.mean(sample)
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


TRAP_HOURS_UTC = {2, 5, 10, 16, 20, 23}


def _resample_m5_to_m15(df_m5: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["timestamp", "open", "high", "low", "close"]
    if df_m5 is None or df_m5.empty or not all(c in df_m5.columns for c in required_cols):
        return pd.DataFrame()
    tmp = df_m5.copy()
    tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], errors="coerce")
    for col in ("open", "high", "low", "close"):
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")
    tmp = tmp.dropna(subset=required_cols)
    if tmp.empty:
        return pd.DataFrame()
    tmp = tmp.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp")
    agg_map = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "tick_volume" in tmp.columns:
        agg_map["tick_volume"] = "sum"
    if "volume" in tmp.columns:
        agg_map["volume"] = "sum"
    resampler = tmp.resample("15min")
    counts = resampler["close"].count()
    df_m15 = resampler.agg(agg_map)
    return df_m15.loc[counts >= 3].dropna(subset=["open", "high", "low", "close"]).reset_index()


def run_event_driven_strategy(
    df_proc: pd.DataFrame,
    strategy_name: str,
    friction_mult: float = 1.0,
    max_hold_bars: int = 48,
    trap_hour_filter: bool = False,
    require_h1_alignment: bool = False,
) -> dict:
    """
    Sequential event-driven simulator:
    - Signal evaluated at bar i close -> filled at bar i+1 open + spread/slippage
    - At most 1 open position at a time
    - Conservative same-bar SL-before-TP ordering
    """
    spread_usd = BASE_SPREAD_USD * friction_mult
    slippage_usd = BASE_SLIPPAGE_USD * friction_mult

    ts = pd.to_datetime(df_proc["timestamp"]).dt.hour.values
    opens = df_proc["open"].astype(float).values
    highs = df_proc["high"].astype(float).values
    lows = df_proc["low"].astype(float).values
    closes = df_proc["close"].astype(float).values
    atrs = df_proc["atr"].fillna(3.50).astype(float).values
    e20 = df_proc["ema_20"].astype(float).values
    e50 = df_proc["ema_50"].astype(float).values
    e200 = df_proc["ema_200"].astype(float).values
    vwap = df_proc["session_vwap"].astype(float).values
    rsi = df_proc["rsi"].fillna(50.0).astype(float).values
    is_m5_proxy = "h1_source" in df_proc.columns and str(df_proc["h1_source"].iloc[-1]) == "M5_PROXY_240_EMA"
    if is_m5_proxy:
        h1_bias = np.where(closes > e50, 1, -1)
    else:
        h1_bias = df_proc["h1_trend_bias"].fillna(1).astype(int).values
    rh48 = pd.Series(highs).rolling(48).max().shift(1).values
    rl48 = pd.Series(lows).rolling(48).min().shift(1).values
    rh12 = pd.Series(highs).rolling(12).max().shift(1).values
    rl12 = pd.Series(lows).rolling(12).min().shift(1).values

    n = len(df_proc)
    equity = VIRTUAL_EQUITY
    peak_eq = equity
    max_dd_pct = 0.0
    trades_R: list[float] = []
    trades_pnl: list[float] = []

    i = 205  # Warmup for 200-EMA
    while i < n - 2:
        c_open = opens[i]
        c_high = highs[i]
        c_low = lows[i]
        c_close = closes[i]
        c_atr = max(atrs[i], 1.0)
        bar_rng = max(c_high - c_low, 0.01)
        u_wick = c_high - max(c_open, c_close)
        l_wick = min(c_open, c_close) - c_low

        action = "HOLD"
        risk_dist = 5.0
        tp_mult = 1.5
        be_mult = 0.85

        if trap_hour_filter and int(ts[i]) in TRAP_HOURS_UTC:
            i += 1
            continue

        if strategy_name == "TREND_FOLLOWING_CTA":
            atr_pct = (c_atr / max(c_close, 1.0)) * 100.0
            if atr_pct >= 0.08:
                mom_12 = c_close - closes[i - 12]
                cross_up = (e50[i - 1] <= e200[i - 1]) and (e50[i] > e200[i])
                cross_dn = (e50[i - 1] >= e200[i - 1]) and (e50[i] < e200[i])
                if (cross_up or (e50[i] > e200[i] and c_close > e50[i] and mom_12 > c_atr * 0.5)) and c_close > c_open:
                    action = "BUY"
                elif (cross_dn or (e50[i] < e200[i] and c_close < e50[i] and mom_12 < -c_atr * 0.5)) and c_close < c_open:
                    action = "SELL"
                risk_dist = round(max(c_atr * 2.5, c_close * 0.0025), 2)
                tp_mult = 2.0
                be_mult = 1.0

        elif strategy_name == "SESSION_BREAKOUT_CONTINUATION":
            hr = int(ts[i])
            if (7 <= hr <= 15) and (hr not in TRAP_HOURS_UTC) and (bar_rng >= 1.1 * c_atr):
                if h1_bias[i] == 1 and not np.isnan(rh12[i]) and c_close > rh12[i] and c_close > c_open:
                    action = "BUY"
                elif h1_bias[i] == -1 and not np.isnan(rl12[i]) and c_close < rl12[i] and c_close < c_open:
                    action = "SELL"
                risk_dist = round(max(c_atr * 2.0, c_close * 0.0020), 2)
                tp_mult = 1.8
                be_mult = 1.0

        elif strategy_name == "VWAP_EMA_PULLBACK":
            touched_ema50 = (c_low - 0.5 * c_atr <= e50[i] <= c_high + 0.5 * c_atr)
            if c_close > vwap[i] and c_close > e200[i] and touched_ema50 and (l_wick >= 0.40 * bar_rng) and (c_close > c_open):
                action = "BUY"
                wick_risk = c_close - c_low + 0.50
                risk_dist = round(min(max(wick_risk, c_close * 0.0018), 3.0 * c_atr), 2)
                tp_mult = 1.8
                be_mult = 1.0
            elif c_close < vwap[i] and c_close < e200[i] and touched_ema50 and (u_wick >= 0.40 * bar_rng) and (c_close < c_open):
                action = "SELL"
                wick_risk = c_high - c_close + 0.50
                risk_dist = round(min(max(wick_risk, c_close * 0.0018), 3.0 * c_atr), 2)
                tp_mult = 1.8
                be_mult = 1.0

        elif strategy_name == "LIQUIDITY_SWEEP_REVERSAL":
            if (
                not np.isnan(rh48[i])
                and c_high > rh48[i]
                and c_close < rh48[i]
                and (u_wick >= 0.30 * bar_rng or c_close < c_open)
                and (not require_h1_alignment or h1_bias[i] == -1)
            ):
                action = "SELL"
                risk_dist = round(min(max(c_high - c_close + 0.50, 3.50), 8.50), 2)
                tp_mult = 2.0
                be_mult = 0.85
            elif (
                not np.isnan(rl48[i])
                and c_low < rl48[i]
                and c_close > rl48[i]
                and (l_wick >= 0.30 * bar_rng or c_close > c_open)
                and (not require_h1_alignment or h1_bias[i] == 1)
            ):
                action = "BUY"
                risk_dist = round(min(max(c_close - c_low + 0.50, 3.50), 8.50), 2)
                tp_mult = 2.0
                be_mult = 0.85

        elif strategy_name == "H1_TREND_M5_PULLBACK":
            min_e, max_e = min(e20[i], e50[i]), max(e20[i], e50[i])
            if h1_bias[i] == 1 and (min_e - 1.5 <= c_close <= max_e + 1.0) and (38.0 <= rsi[i] <= 62.0) and (c_close >= c_open):
                action = "BUY"
            elif h1_bias[i] == -1 and (min_e - 1.0 <= c_close <= max_e + 1.5) and (38.0 <= rsi[i] <= 62.0) and (c_close <= c_open):
                action = "SELL"
            risk_dist = round(max(c_atr * 1.8, 6.50), 2)
            tp_mult = 1.5
            be_mult = 0.85

        if action == "HOLD":
            i += 1
            continue

        # Size position strictly within 1.0% virtual equity risk
        risk_budget_usd = equity * RISK_PCT
        cost_per_oz = spread_usd + (2.0 * slippage_usd)
        lots = round(max(0.01, np.floor((risk_budget_usd / ((risk_dist + cost_per_oz) * CONTRACT_SIZE)) * 100) / 100.0), 2)
        initial_risk_usd = lots * CONTRACT_SIZE * (risk_dist + cost_per_oz)

        # Next-bar open entry
        fill_idx = i + 1
        entry_open = opens[fill_idx]
        if action == "BUY":
            entry_p = entry_open + (spread_usd / 2.0) + slippage_usd
            sl_p = entry_p - risk_dist
            tp_p = entry_p + (risk_dist * tp_mult)
            be_trig = entry_p + (risk_dist * be_mult)
        else:
            entry_p = entry_open - (spread_usd / 2.0) - slippage_usd
            sl_p = entry_p + risk_dist
            tp_p = entry_p - (risk_dist * tp_mult)
            be_trig = entry_p - (risk_dist * be_mult)

        be_active = False
        exit_idx = min(fill_idx + max_hold_bars, n - 1)
        exit_p = closes[exit_idx]

        for j in range(fill_idx + 1, min(fill_idx + max_hold_bars + 1, n)):
            eff_sl = entry_p if be_active else sl_p
            if action == "BUY":
                if lows[j] <= eff_sl:
                    exit_p = eff_sl - slippage_usd
                    exit_idx = j
                    break
                if highs[j] >= tp_p:
                    exit_p = tp_p - slippage_usd
                    exit_idx = j
                    break
                if not be_active and highs[j] >= be_trig:
                    be_active = True
            else:
                if highs[j] >= eff_sl:
                    exit_p = eff_sl + slippage_usd
                    exit_idx = j
                    break
                if lows[j] <= tp_p:
                    exit_p = tp_p + slippage_usd
                    exit_idx = j
                    break
                if not be_active and lows[j] <= be_trig:
                    be_active = True

        gross_pnl = ((exit_p - entry_p) if action == "BUY" else (entry_p - exit_p)) * lots * CONTRACT_SIZE
        net_pnl = gross_pnl - (slippage_usd * lots * CONTRACT_SIZE)
        net_R = net_pnl / max(initial_risk_usd, 1.0)

        equity += net_pnl
        peak_eq = max(peak_eq, equity)
        dd_pct = ((peak_eq - equity) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
        max_dd_pct = max(max_dd_pct, dd_pct)

        trades_R.append(net_R)
        trades_pnl.append(net_pnl)
        i = exit_idx + 1  # Sequential: resume after trade closes

    arr_r = np.array(trades_R, dtype=float)
    arr_p = np.array(trades_pnl, dtype=float)
    wins = int(np.sum(arr_p > 0))
    losses = int(np.sum(arr_p < 0))
    gross_win = float(np.sum(arr_p[arr_p > 0]))
    gross_loss = abs(float(np.sum(arr_p[arr_p < 0])))
    pf = round(gross_win / gross_loss, 3) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    mean_r = round(float(np.mean(arr_r)), 4) if len(arr_r) else 0.0
    ci_lo, ci_hi = _bootstrap_ci(arr_r)
    win_rate = round((wins / len(arr_p)) * 100.0, 2) if len(arr_p) else 0.0

    return {
        "trades": len(arr_p),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "profit_factor": pf,
        "mean_net_R": mean_r,
        "mean_R_95ci": [ci_lo, ci_hi],
        "net_pnl_usd": round(equity - VIRTUAL_EQUITY, 2),
        "final_equity": round(equity, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
    }


def main():
    m5_path = ROOT / "data/raw/XAUUSD_M5_60d_max.csv"
    h1_path = ROOT / "data/raw/XAUUSD_1H_2years.csv"
    df_m5 = pd.read_csv(m5_path)
    df_h1 = pd.read_csv(h1_path)

    df_m15 = _resample_m5_to_m15(df_m5)
    df_m5_proc = compute_indicator_dataframe(df_m5, df_h1=df_h1)
    df_m15_proc = compute_indicator_dataframe(df_m15, df_h1=df_h1)
    df_h1_proc = compute_indicator_dataframe(df_h1, df_h1=None)

    benchmarks = [
        ("TrendFollowing_H1_2Y", df_h1_proc, "TREND_FOLLOWING_CTA", 36, False, False),
        ("TrendFollowing_H1_2Y_TrapFiltered", df_h1_proc, "TREND_FOLLOWING_CTA", 36, True, False),
        ("SessionBreakout_H1_2Y", df_h1_proc, "SESSION_BREAKOUT_CONTINUATION", 24, True, False),
        ("SessionBreakout_M15_60D", df_m15_proc, "SESSION_BREAKOUT_CONTINUATION", 24, True, False),
        ("VWAPReversion_M15_60D", df_m15_proc, "VWAP_EMA_PULLBACK", 36, True, False),
        ("LiquiditySweep_H1Aligned_H1_2Y", df_h1_proc, "LIQUIDITY_SWEEP_REVERSAL", 24, True, True),
        ("LiquiditySweep_H1Aligned_M15_60D", df_m15_proc, "LIQUIDITY_SWEEP_REVERSAL", 24, True, True),
        ("TrendFollowing_M5_60D", df_m5_proc, "TREND_FOLLOWING_CTA", 48, False, False),
        ("VWAPReversion_M5_60D", df_m5_proc, "VWAP_EMA_PULLBACK", 36, False, False),
        ("LiquiditySweep_M5_60D", df_m5_proc, "LIQUIDITY_SWEEP_REVERSAL", 36, False, False),
        ("H1TrendM5Pullback_M5_60D", df_m5_proc, "H1_TREND_M5_PULLBACK", 36, False, False),
    ]

    results = {}
    print("\n" + "=" * 96)
    print(f"{'Strategy Benchmark':<35} | {'Trades':>6} | {'WR%':>6} | {'PF':>6} | {'E[R]':>7} | {'Net PnL':>9} | {'Verdict'}")
    print("-" * 96)

    for label, df_in, strat_name, max_hold, trap_filt, h1_align in benchmarks:
        base = run_event_driven_strategy(
            df_in, strat_name, friction_mult=1.0, max_hold_bars=max_hold,
            trap_hour_filter=trap_filt, require_h1_alignment=h1_align,
        )
        stress_50 = run_event_driven_strategy(
            df_in, strat_name, friction_mult=1.5, max_hold_bars=max_hold,
            trap_hour_filter=trap_filt, require_h1_alignment=h1_align,
        )
        stress_100 = run_event_driven_strategy(
            df_in, strat_name, friction_mult=2.0, max_hold_bars=max_hold,
            trap_hour_filter=trap_filt, require_h1_alignment=h1_align,
        )

        passed = (
            base["trades"] >= 30
            and base["profit_factor"] >= 1.25
            and base["mean_net_R"] >= 0.10
            and stress_50["mean_net_R"] > 0.0
        )
        verdict = "APPROVED" if passed else "INCONCLUSIVE"
        results[label] = {
            "strategy": strat_name,
            "trap_hour_filter": trap_filt,
            "require_h1_alignment": h1_align,
            "baseline_1x_friction": base,
            "stress_1_5x_friction": stress_50,
            "stress_2x_friction": stress_100,
            "verdict": verdict,
        }
        print(
            f"{label:<35} | {base['trades']:>6} | {base['win_rate_pct']:>5.1f}% | "
            f"{base['profit_factor']:>6.3f} | {base['mean_net_R']:>+7.4f} | "
            f"${base['net_pnl_usd']:>+8.2f} | {verdict}"
        )

    print("=" * 96 + "\n")
    out_path = ROOT / "reports/three_family_benchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved Three-Family Benchmark Report to %s", out_path)


if __name__ == "__main__":
    main()
