from __future__ import annotations

"""
Chronological Walk-Forward Historical Replay & Strategy Performance Audit.

Evaluates all strategy modules causally on historical XAUUSD M5 data without
any look-ahead bias, using conservative stop-first intrabar simulation,
spread/slippage cost sensitivity, and session/regime attribution.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_pipeline import compute_indicator_dataframe
from src.session_windows import classify_session_window
from src.strategies.benchmark_strategies import (
    DonchianBreakoutStrategy,
    H1TrendM5PullbackStrategy,
    LiquiditySweepReversalStrategy,
    SessionBreakoutContinuationStrategy,
    TrendFollowingStrategy,
    VWAPReversionStrategy,
    VolatilitySqueezeStrategy,
)
from src.strategies.blueprint_strategies import (
    S04_EqualHighLowSweepStrategy,
    S08_SupportResistanceRejectionStrategy,
    S10_FVGRetestStrategy,
    S11_OrderBlockRetestStrategy,
    S12_FibonacciPullbackStrategy,
)
from src.strategies.bos_retest_fsm import BOSRetestFSM, resample_h1_to_h4


DATA_FILE = ROOT / "data" / "raw" / "XAUUSD_M5_60d_max.csv"
REPORT_MD = ROOT / "reports" / "historical_replay_report.md"
REPORT_JSON = ROOT / "reports" / "historical_replay_report.json"


def _resample_ohlc(df_m5: pd.DataFrame, rule: str) -> pd.DataFrame:
    df = df_m5.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()
    out = df.resample(rule).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum" if "volume" in df.columns else "count",
        }
    ).dropna(subset=["open", "high", "low", "close"]).reset_index()
    out["tick_volume"] = out["volume"]
    return out


def _simulate_trade_outcome(
    df_future: pd.DataFrame,
    action: str,
    entry: float,
    sl: float,
    tp1: float,
    cost_usd: float,
    max_hold_bars: int = 48,
) -> float:
    """
    Conservative stop-first simulation on subsequent closed bars.
    Returns net R-multiple after `cost_usd` per oz.
    """
    risk_dist = abs(entry - sl)
    if risk_dist <= 0.05 or df_future.empty:
        return 0.0
    cost_r = cost_usd / risk_dist

    window = df_future.iloc[:max_hold_bars]
    for _, bar in window.iterrows():
        hi = float(bar["high"])
        lo = float(bar["low"])
        if action == "BUY":
            if lo <= sl:
                return round(-1.0 - cost_r, 4)
            if hi >= tp1:
                raw_r = abs(tp1 - entry) / risk_dist
                return round(raw_r - cost_r, 4)
        else:
            if hi >= sl:
                return round(-1.0 - cost_r, 4)
            if lo <= tp1:
                raw_r = abs(entry - tp1) / risk_dist
                return round(raw_r - cost_r, 4)

    last_close = float(window["close"].iloc[-1])
    raw_pnl = (last_close - entry) if action == "BUY" else (entry - last_close)
    return round((raw_pnl / risk_dist) - cost_r, 4)


def _compute_metrics(outcomes_base: list[float], outcomes_stress: list[float]) -> dict[str, Any]:
    n = len(outcomes_base)
    if n == 0:
        return {
            "confirmed": 0,
            "win_rate_pct": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "net_expectancy_r": 0.0,
            "stressed_expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_r": 0.0,
        }
    wins = [x for x in outcomes_base if x > 0]
    losses = [x for x in outcomes_base if x <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in outcomes_base:
        cum += r
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    return {
        "confirmed": n,
        "win_rate_pct": round(100.0 * len(wins) / n, 1),
        "avg_win_r": round(float(np.mean(wins)) if wins else 0.0, 3),
        "avg_loss_r": round(float(np.mean(losses)) if losses else 0.0, 3),
        "net_expectancy_r": round(float(np.mean(outcomes_base)), 3),
        "stressed_expectancy_r": round(float(np.mean(outcomes_stress)), 3),
        "profit_factor": round(pf, 2),
        "max_drawdown_r": round(max_dd, 2),
    }


def run_replay(data_path: Path = DATA_FILE, step_bars: int = 12) -> dict[str, Any]:
    raw = pd.read_csv(data_path)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw = raw.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if "tick_volume" not in raw.columns:
        raw["tick_volume"] = raw.get("volume", 100.0)

    df_h1_all = compute_indicator_dataframe(_resample_ohlc(raw, "1h"))
    df_m15_all = compute_indicator_dataframe(_resample_ohlc(raw, "15min"), df_h1=df_h1_all)
    df_m5_all = compute_indicator_dataframe(raw, df_h1=df_h1_all)
    df_h4_all = resample_h1_to_h4(df_h1_all)

    # Chronological 3-fold walk-forward OOS windows across the dataset
    n_total = len(df_m5_all)
    fold_bounds = [
        (int(n_total * 0.30), int(n_total * 0.53)),
        (int(n_total * 0.53), int(n_total * 0.76)),
        (int(n_total * 0.76), n_total - 50),
    ]

    strat_map = {
        "BOS_RETEST_CONFIRMATION": "BOS",
        "TREND_FOLLOWING_CTA": TrendFollowingStrategy,
        "SESSION_BREAKOUT_CONTINUATION": SessionBreakoutContinuationStrategy,
        "VWAP_EMA_PULLBACK": VWAPReversionStrategy,
        "LIQUIDITY_SWEEP_REVERSAL": LiquiditySweepReversalStrategy,
        "H1_TREND_M5_PULLBACK": H1TrendM5PullbackStrategy,
        "DONCHIAN_BREAKOUT": DonchianBreakoutStrategy,
        "VOLATILITY_SQUEEZE": VolatilitySqueezeStrategy,
        "S04_EQUAL_HIGH_LOW_SWEEP": S04_EqualHighLowSweepStrategy,
        "S08_SR_REJECTION": S08_SupportResistanceRejectionStrategy,
        "S10_FVG_RETEST": S10_FVGRetestStrategy,
        "S11_ORDER_BLOCK_RETEST": S11_OrderBlockRetestStrategy,
        "S12_FIBONACCI_PULLBACK": S12_FibonacciPullbackStrategy,
    }

    records: dict[str, dict[str, Any]] = {
        k: {"candidates": 0, "base_r": [], "stress_r": [], "by_session": {}, "by_regime": {}}
        for k in strat_map
    }

    for fold_idx, (start_i, end_i) in enumerate(fold_bounds, 1):
        for i in range(max(200, start_i), end_i, step_bars):
            ts_now = df_m5_all["timestamp"].iloc[i]
            m5_win = df_m5_all.iloc[max(0, i - 160) : i + 1]
            h1_win = df_h1_all[df_h1_all["timestamp"] < ts_now.floor("1h")].tail(120)
            m15_win = df_m15_all[df_m15_all["timestamp"] < ts_now.floor("15min")].tail(120)
            h4_win = df_h4_all[df_h4_all["timestamp"] < ts_now.floor("4h")].tail(60)
            fut = df_m5_all.iloc[i + 1 : i + 50]
            if len(h1_win) < 30 or len(m15_win) < 30 or fut.empty:
                continue

            sw = classify_session_window(ts_now.to_pydatetime())
            sess_label = str(sw.get("session_window", "UNKNOWN"))
            regime_label = "TREND" if abs(int(m5_win["h1_trend_bias"].iloc[-1])) == 1 else "RANGE"

            for sname, cls_or_tag in strat_map.items():
                if cls_or_tag == "BOS":
                    st, sig, _ = BOSRetestFSM.evaluate(df_m15=m15_win, df_h1=h1_win, df_h4=h4_win)
                    if sig is None or sig.action not in ("BUY", "SELL") or st != "CONFIRMED":
                        continue
                else:
                    eval_df = h1_win if sname == "TREND_FOLLOWING_CTA" else (
                        m15_win if sname in ("SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK") else m5_win
                    )
                    sig = cls_or_tag.evaluate(eval_df, h1_win)
                    if sig.action not in ("BUY", "SELL"):
                        continue

                records[sname]["candidates"] += 1
                if not sw.get("allowed", False):
                    continue

                base_r = _simulate_trade_outcome(fut, sig.action, sig.entry, sig.sl, sig.tp1, cost_usd=0.52)
                stress_r = _simulate_trade_outcome(fut, sig.action, sig.entry, sig.sl, sig.tp1, cost_usd=0.80)
                records[sname]["base_r"].append(base_r)
                records[sname]["stress_r"].append(stress_r)
                records[sname]["by_session"].setdefault(sess_label, []).append(base_r)
                records[sname]["by_regime"].setdefault(regime_label, []).append(base_r)

    summary_rows = []
    for sname, rec in records.items():
        m = _compute_metrics(rec["base_r"], rec["stress_r"])
        m["strategy"] = sname
        m["candidates"] = rec["candidates"]
        m["session_avg_r"] = {k: round(float(np.mean(v)), 3) for k, v in rec["by_session"].items()}
        m["regime_avg_r"] = {k: round(float(np.mean(v)), 3) for k, v in rec["by_regime"].items()}
        summary_rows.append(m)

    report = {
        "dataset": str(data_path.relative_to(ROOT)),
        "provenance_note": "Yahoo Finance GC=F Futures Proxy (NOT Octa MT5 broker spot; used for chronological OOS replay baseline).",
        "date_range_utc": f"{raw['timestamp'].iloc[0]} -> {raw['timestamp'].iloc[-1]}",
        "total_m5_bars": n_total,
        "walk_forward_folds": len(fold_bounds),
        "step_bars": step_bars,
        "cost_baseline_usd_per_oz": 0.52,
        "cost_stressed_usd_per_oz": 0.80,
        "strategies": summary_rows,
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Historical Walk-Forward Replay Report (Chronological OOS)",
        "",
        f"- **Dataset:** `{report['dataset']}` ({report['total_m5_bars']} M5 bars, `{report['date_range_utc']}`)",
        f"- **Provenance:** {report['provenance_note']}",
        f"- **Walk-Forward:** {report['walk_forward_folds']} chronological OOS windows (`step={step_bars}` M5 bars, stop-first intrabar assumption)",
        f"- **Costs:** Baseline `${report['cost_baseline_usd_per_oz']:.2f}/oz`, Stressed `${report['cost_stressed_usd_per_oz']:.2f}/oz`",
        "",
        "| Strategy | Candidates | Confirmed | Win % | Avg Win R | Avg Loss R | Net Exp (Base) | Net Exp (Stress) | PF | Max DD R |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['strategy']}` | {r['candidates']} | {r['confirmed']} | {r['win_rate_pct']:.1f}% | "
            f"{r['avg_win_r']:+.3f} | {r['avg_loss_r']:+.3f} | {r['net_expectancy_r']:+.3f} | "
            f"{r['stressed_expectancy_r']:+.3f} | {r['profit_factor']:.2f} | {r['max_drawdown_r']:.2f} |"
        )
    lines.append("")
    lines.append("> **Note:** Results above are from historical `GC=F` proxy replay and are NOT a guarantee of live Octa MT5 profitability. Live Octa shadow logging (`ShadowStore`) must be collected for 4–8 weeks before any real-money deployment.")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_replay()
    print(f"Replay complete: {len(rep['strategies'])} strategies evaluated -> {REPORT_MD}")
