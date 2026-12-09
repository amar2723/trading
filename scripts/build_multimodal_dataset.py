from __future__ import annotations

"""
Unified XAUUSD Numeric & Chart-Image Dataset Generator.

Builds strictly causal training/evaluation datasets from historical M5 bars:
1. Numeric dataset (`numeric_dataset.csv`) with indicators, structure context,
   strategy setup/confirmation labels, entry/SL/TP, and conservative stop-first
   future outcome labels (`TP1_FIRST`, `TP2_FIRST`, `SL_FIRST`, `EXPIRED`, `NO_TRADE`),
   plus MAE/MFE in R-multiples.
2. Matching candlestick chart images (`images/*.png`) ending strictly at the
   decision candle `t` (zero future candles in any image).
3. JSONL manifest (`dataset_manifest.jsonl`) linking each image, numeric window,
   provenance tag, confirmation status, and realized outcome.

Keeps Octa MT5 data (`OCTA_MT5_SPOT`) strictly separated from external proxy
datasets (`GC_F_PROXY`) in separate output directories.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def simulate_outcome_with_excursions(
    df_future: pd.DataFrame,
    action: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    cost_usd: float = 0.52,
    max_hold_bars: int = 48,
) -> dict[str, Any]:
    """
    Conservative stop-first outcome labeller over `df_future` (`[t+1 .. t+max_hold_bars]`).
    Returns outcome_label, net_r, mae_r, mfe_r, and bars_to_resolution.
    """
    risk_dist = abs(entry - sl)
    if risk_dist <= 0.05 or df_future.empty:
        return {"outcome_label": "EXPIRED", "net_r": 0.0, "mae_r": 0.0, "mfe_r": 0.0, "bars_to_resolution": 0}

    cost_r = cost_usd / risk_dist
    window = df_future.iloc[:max_hold_bars]
    mae_r = 0.0
    mfe_r = 0.0
    hit_tp1 = False

    for idx, (_, bar) in enumerate(window.iterrows(), 1):
        hi = float(bar["high"])
        lo = float(bar["low"])
        if action == "BUY":
            mae_r = max(mae_r, max(0.0, (entry - lo) / risk_dist))
            mfe_r = max(mfe_r, max(0.0, (hi - entry) / risk_dist))
            if lo <= sl:
                return {
                    "outcome_label": "SL_FIRST",
                    "net_r": round(-1.0 - cost_r, 4),
                    "mae_r": round(mae_r, 3),
                    "mfe_r": round(mfe_r, 3),
                    "bars_to_resolution": idx,
                }
            if hi >= tp2:
                raw_r = abs(tp2 - entry) / risk_dist
                return {
                    "outcome_label": "TP2_FIRST",
                    "net_r": round(raw_r - cost_r, 4),
                    "mae_r": round(mae_r, 3),
                    "mfe_r": round(mfe_r, 3),
                    "bars_to_resolution": idx,
                }
            if hi >= tp1:
                hit_tp1 = True
        else:
            mae_r = max(mae_r, max(0.0, (hi - entry) / risk_dist))
            mfe_r = max(mfe_r, max(0.0, (entry - lo) / risk_dist))
            if hi >= sl:
                return {
                    "outcome_label": "SL_FIRST",
                    "net_r": round(-1.0 - cost_r, 4),
                    "mae_r": round(mae_r, 3),
                    "mfe_r": round(mfe_r, 3),
                    "bars_to_resolution": idx,
                }
            if lo <= tp2:
                raw_r = abs(entry - tp2) / risk_dist
                return {
                    "outcome_label": "TP2_FIRST",
                    "net_r": round(raw_r - cost_r, 4),
                    "mae_r": round(mae_r, 3),
                    "mfe_r": round(mfe_r, 3),
                    "bars_to_resolution": idx,
                }
            if lo <= tp1:
                hit_tp1 = True

    if hit_tp1:
        raw_r = abs(tp1 - entry) / risk_dist
        return {
            "outcome_label": "TP1_FIRST",
            "net_r": round(raw_r - cost_r, 4),
            "mae_r": round(mae_r, 3),
            "mfe_r": round(mfe_r, 3),
            "bars_to_resolution": len(window),
        }

    last_close = float(window["close"].iloc[-1])
    raw_pnl = (last_close - entry) if action == "BUY" else (entry - last_close)
    return {
        "outcome_label": "EXPIRED",
        "net_r": round((raw_pnl / risk_dist) - cost_r, 4),
        "mae_r": round(mae_r, 3),
        "mfe_r": round(mfe_r, 3),
        "bars_to_resolution": len(window),
    }


def render_decision_chart(
    df_window: pd.DataFrame,
    out_path: Path,
    *,
    title: str,
    action: str,
    entry: float | None = None,
    sl: float | None = None,
    tp1: float | None = None,
    tp2: float | None = None,
) -> None:
    """
    Render a candlestick chart ending strictly at the decision bar (zero future bars).
    """
    plot_df = df_window.tail(60).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=100)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    xs = np.arange(len(plot_df))
    opens = plot_df["open"].astype(float).values
    highs = plot_df["high"].astype(float).values
    lows = plot_df["low"].astype(float).values
    closes = plot_df["close"].astype(float).values

    for idx in xs:
        up = closes[idx] >= opens[idx]
        color = "#22c55e" if up else "#ef4444"
        ax.plot([idx, idx], [lows[idx], highs[idx]], color=color, linewidth=1.0)
        body_lo = min(opens[idx], closes[idx])
        body_hi = max(opens[idx], closes[idx])
        height = max(body_hi - body_lo, 0.05)
        ax.bar(idx, height, bottom=body_lo, width=0.65, color=color, edgecolor=color, linewidth=0.5)

    if "ema_20" in plot_df.columns:
        ax.plot(xs, plot_df["ema_20"].astype(float).values, color="#38bdf8", linewidth=1.0, alpha=0.85, label="EMA20")
    if "ema_50" in plot_df.columns:
        ax.plot(xs, plot_df["ema_50"].astype(float).values, color="#f59e0b", linewidth=1.0, alpha=0.85, label="EMA50")

    if action in ("BUY", "SELL") and entry is not None:
        ax.axhline(entry, color="#e2e8f0", linestyle="--", linewidth=0.9, label=f"Entry {entry:.2f}")
    if action in ("BUY", "SELL") and sl is not None:
        ax.axhline(sl, color="#f87171", linestyle=":", linewidth=0.9, label=f"SL {sl:.2f}")
    if action in ("BUY", "SELL") and tp1 is not None:
        ax.axhline(tp1, color="#4ade80", linestyle=":", linewidth=0.9, label=f"TP1 {tp1:.2f}")
    if action in ("BUY", "SELL") and tp2 is not None:
        ax.axhline(tp2, color="#10b981", linestyle="-.", linewidth=0.8, label=f"TP2 {tp2:.2f}")

    ax.set_title(title, color="#f8fafc", fontsize=8.5, pad=6)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#1e293b", linestyle="-", linewidth=0.5, alpha=0.6)
    ax.legend(loc="upper left", fontsize=6.5, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def build_dataset(
    *,
    input_csv: Path,
    provenance_tag: str = "gc_f_proxy",
    step_bars: int = 12,
    wait_sample_stride: int = 10,
    max_images: int = 250,
    render_images: bool = True,
) -> dict[str, Any]:
    raw = pd.read_csv(input_csv)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw = raw.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if "tick_volume" not in raw.columns:
        raw["tick_volume"] = raw.get("volume", 100.0)

    df_h1_all = compute_indicator_dataframe(_resample_ohlc(raw, "1h"))
    df_m15_all = compute_indicator_dataframe(_resample_ohlc(raw, "15min"), df_h1=df_h1_all)
    df_m5_all = compute_indicator_dataframe(raw, df_h1=df_h1_all)
    df_h4_all = resample_h1_to_h4(df_h1_all)

    out_dir = ROOT / "data" / "datasets" / provenance_tag
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    strat_list = [
        ("BOS_RETEST_CONFIRMATION", "BOS"),
        ("TREND_FOLLOWING_CTA", TrendFollowingStrategy),
        ("SESSION_BREAKOUT_CONTINUATION", SessionBreakoutContinuationStrategy),
        ("VWAP_EMA_PULLBACK", VWAPReversionStrategy),
        ("LIQUIDITY_SWEEP_REVERSAL", LiquiditySweepReversalStrategy),
        ("H1_TREND_M5_PULLBACK", H1TrendM5PullbackStrategy),
        ("DONCHIAN_BREAKOUT", DonchianBreakoutStrategy),
        ("VOLATILITY_SQUEEZE", VolatilitySqueezeStrategy),
        ("S04_EQUAL_HIGH_LOW_SWEEP", S04_EqualHighLowSweepStrategy),
        ("S08_SR_REJECTION", S08_SupportResistanceRejectionStrategy),
        ("S10_FVG_RETEST", S10_FVGRetestStrategy),
        ("S11_ORDER_BLOCK_RETEST", S11_OrderBlockRetestStrategy),
        ("S12_FIBONACCI_PULLBACK", S12_FibonacciPullbackStrategy),
    ]

    rows: list[dict[str, Any]] = []
    manifest_records: list[dict[str, Any]] = []
    images_rendered = 0
    wait_counter = 0

    for i in range(200, len(df_m5_all) - 50, step_bars):
        ts_now = df_m5_all["timestamp"].iloc[i]
        m5_win = df_m5_all.iloc[max(0, i - 199) : i + 1]
        h1_win = df_h1_all[df_h1_all["timestamp"] < ts_now.floor("1h")].tail(120)
        m15_win = df_m15_all[df_m15_all["timestamp"] < ts_now.floor("15min")].tail(120)
        h4_win = df_h4_all[df_h4_all["timestamp"] < ts_now.floor("4h")].tail(60)
        fut = df_m5_all.iloc[i + 1 : i + 50]
        if len(h1_win) < 30 or len(m15_win) < 30 or fut.empty:
            continue

        sw = classify_session_window(ts_now.to_pydatetime())
        session_allowed = bool(sw.get("allowed", False))
        session_name = str(sw.get("session_window", "UNKNOWN"))
        last_bar = m5_win.iloc[-1]
        atr_val = float(last_bar.get("atr", 2.0) or 2.0)
        rsi_val = float(last_bar.get("rsi", 50.0) or 50.0)
        ema20_val = float(last_bar.get("ema_20", last_bar["close"]) or last_bar["close"])
        ema50_val = float(last_bar.get("ema_50", last_bar["close"]) or last_bar["close"])
        h1_bias = int(last_bar.get("h1_trend_bias", 0) or 0)

        found_candidate = False
        for sname, cls_or_tag in strat_list:
            if cls_or_tag == "BOS":
                st, sig, reason = BOSRetestFSM.evaluate(df_m15=m15_win, df_h1=h1_win, df_h4=h4_win)
                if sig is None or sig.action not in ("BUY", "SELL"):
                    continue
                action = sig.action
                entry, sl, tp1, tp2 = float(sig.entry), float(sig.sl), float(sig.tp1), float(sig.tp2)
                setup_label = "CANDIDATE"
                conf_label = "CONFIRMED" if (st == "CONFIRMED" and session_allowed) else "REJECTED"
                rationale = reason
            else:
                eval_df = h1_win if sname == "TREND_FOLLOWING_CTA" else (
                    m15_win if sname in ("SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK") else m5_win
                )
                sig = cls_or_tag.evaluate(eval_df, h1_win)
                if sig.action not in ("BUY", "SELL"):
                    continue
                action = sig.action
                entry, sl, tp1, tp2 = float(sig.entry), float(sig.sl), float(sig.tp1), float(sig.tp2)
                setup_label = "CANDIDATE"
                conf_label = "CONFIRMED" if session_allowed else "REJECTED_SESSION"
                rationale = sig.rationale

            found_candidate = True
            out_info = simulate_outcome_with_excursions(fut, action, entry, sl, tp1, tp2)
            sample_id = f"{provenance_tag}_{i}_{sname}"
            img_rel = ""
            if render_images and images_rendered < max_images:
                img_path = img_dir / f"{sample_id}.png"
                render_decision_chart(
                    m5_win,
                    img_path,
                    title=f"{sname} | {action} ({conf_label}) | {ts_now} UTC",
                    action=action,
                    entry=entry,
                    sl=sl,
                    tp1=tp1,
                    tp2=tp2,
                )
                img_rel = str(img_path.relative_to(ROOT))
                images_rendered += 1

            row = {
                "sample_id": sample_id,
                "decision_time_utc": str(ts_now),
                "data_provenance": provenance_tag,
                "strategy": sname,
                "setup_label": setup_label,
                "confirmation_label": conf_label,
                "action": action,
                "session_window": session_name,
                "h1_trend_bias": h1_bias,
                "close": round(float(last_bar["close"]), 2),
                "atr": round(atr_val, 3),
                "rsi": round(rsi_val, 2),
                "ema_20": round(ema20_val, 2),
                "ema_50": round(ema50_val, 2),
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp1": round(tp1, 2),
                "tp2": round(tp2, 2),
                "outcome_label": out_info["outcome_label"],
                "net_r": out_info["net_r"],
                "mae_r": out_info["mae_r"],
                "mfe_r": out_info["mfe_r"],
                "bars_to_resolution": out_info["bars_to_resolution"],
                "image_path": img_rel,
                "rationale": rationale,
            }
            rows.append(row)
            manifest_records.append(
                {
                    **row,
                    "numeric_context_bars": len(m5_win),
                }
            )

        if not found_candidate:
            wait_counter += 1
            if wait_counter % wait_sample_stride == 0:
                sample_id = f"{provenance_tag}_{i}_WAIT"
                img_rel = ""
                if render_images and images_rendered < max_images:
                    img_path = img_dir / f"{sample_id}.png"
                    render_decision_chart(
                        m5_win,
                        img_path,
                        title=f"NO_CANDIDATE | WAIT | {ts_now} UTC",
                        action="HOLD",
                    )
                    img_rel = str(img_path.relative_to(ROOT))
                    images_rendered += 1
                row = {
                    "sample_id": sample_id,
                    "decision_time_utc": str(ts_now),
                    "data_provenance": provenance_tag,
                    "strategy": "NONE",
                    "setup_label": "NO_CANDIDATE",
                    "confirmation_label": "WAIT",
                    "action": "HOLD",
                    "session_window": session_name,
                    "h1_trend_bias": h1_bias,
                    "close": round(float(last_bar["close"]), 2),
                    "atr": round(atr_val, 3),
                    "rsi": round(rsi_val, 2),
                    "ema_20": round(ema20_val, 2),
                    "ema_50": round(ema50_val, 2),
                    "entry": np.nan,
                    "sl": np.nan,
                    "tp1": np.nan,
                    "tp2": np.nan,
                    "outcome_label": "NO_TRADE",
                    "net_r": 0.0,
                    "mae_r": 0.0,
                    "mfe_r": 0.0,
                    "bars_to_resolution": 0,
                    "image_path": img_rel,
                    "rationale": "No strategy setup detected at closed M5 bar.",
                }
                rows.append(row)
                manifest_records.append({**row, "numeric_context_bars": len(m5_win)})

    df_out = pd.DataFrame(rows)
    csv_path = out_dir / "numeric_dataset.csv"
    df_out.to_csv(csv_path, index=False)

    jsonl_path = out_dir / "dataset_manifest.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in manifest_records:
            fh.write(json.dumps(rec, default=str) + "\n")

    summary = {
        "input_csv": str(input_csv),
        "data_provenance": provenance_tag,
        "total_rows": len(df_out),
        "images_rendered": images_rendered,
        "confirmed_count": int((df_out["confirmation_label"] == "CONFIRMED").sum()) if not df_out.empty else 0,
        "rejected_count": int(df_out["confirmation_label"].str.startswith("REJECTED").sum()) if not df_out.empty else 0,
        "wait_count": int((df_out["confirmation_label"] == "WAIT").sum()) if not df_out.empty else 0,
        "outcome_counts": df_out["outcome_label"].value_counts().to_dict() if not df_out.empty else {},
        "csv_path": str(csv_path),
        "jsonl_path": str(jsonl_path),
    }

    summary_md = out_dir / "SUMMARY.md"
    summary_md.write_text(
        "\n".join(
            [
                f"# Multimodal XAUUSD Dataset Summary (`{provenance_tag}`)",
                "",
                f"- **Input:** `{input_csv}`",
                f"- **Total samples:** `{summary['total_rows']}`",
                f"- **Chart images rendered (zero future bars):** `{summary['images_rendered']}`",
                f"- **CONFIRMED:** `{summary['confirmed_count']}` | **REJECTED:** `{summary['rejected_count']}` | **WAIT:** `{summary['wait_count']}`",
                f"- **Outcomes:** `{summary['outcome_counts']}`",
                f"- **Numeric CSV:** `{csv_path}`",
                f"- **Manifest JSONL:** `{jsonl_path}`",
            ]
        ),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build causal numeric & chart-image XAUUSD dataset.")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "raw" / "XAUUSD_M5_60d_max.csv")
    parser.add_argument("--provenance", type=str, default="gc_f_proxy")
    parser.add_argument("--step-bars", type=int, default=12)
    parser.add_argument("--max-images", type=int, default=150)
    args = parser.parse_args()

    res = build_dataset(
        input_csv=args.input,
        provenance_tag=args.provenance,
        step_bars=args.step_bars,
        max_images=args.max_images,
    )
    print(json.dumps(res, indent=2))
