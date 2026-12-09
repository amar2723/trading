from __future__ import annotations

"""
XAUUSD M5 Dataset Audit and Training Preparation (Phases 1-6).

Preserves `data/raw/XAUUSD_M5_60d_max.csv` untouched, audits OHLC/timestamps,
separates `validated_m5.csv` and `quarantined_rows.csv`, computes strictly
causal features (3-bar right-confirmed pivots, EMA 20/50/200, ATR 14, RSI 14,
PDH/PDL, PWH/PWL, FVG, OB, regime, session), runs historical strategy replay,
and generates 200-bar annotated chart images + metadata JSONs.
"""

import json
import shutil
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

from scripts.build_multimodal_dataset import simulate_outcome_with_excursions
from src.feature_pipeline import compute_indicator_dataframe
from src.pattern_detection.fvg import detect_fvg
from src.pattern_detection.order_blocks import detect_order_blocks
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

RAW_INPUT = ROOT / "data" / "raw" / "XAUUSD_M5_60d_max.csv"
OUT_DIR = ROOT / "data" / "datasets" / "audited_m5"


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


def audit_and_split_dataset(input_csv: Path = RAW_INPUT, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Phase 1 & 2: Preserve raw CSV, audit quality, and split validated vs quarantined rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_copy = out_dir / "raw_original.csv"
    shutil.copy2(input_csv, raw_copy)

    df = pd.read_csv(input_csv)
    df["ts_parsed"] = pd.to_datetime(df["timestamp"], errors="coerce")
    n_total = len(df)

    # Basic checks
    n_dups = int(df["ts_parsed"].duplicated().sum())
    is_mono = bool(df["ts_parsed"].is_monotonic_increasing)
    invalid_ohlc_mask = (
        (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df[["open", "close"]].min(axis=1))
        | (df[["open", "high", "low", "close"]].min(axis=1) <= 0)
    )
    neg_vol_mask = df["volume"] < 0
    zero_vol_mask = df["volume"] == 0
    flat_price_mask = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    misaligned_mask = (df["ts_parsed"].dt.minute % 5 != 0) | (df["ts_parsed"].dt.second != 0)

    # Gap analysis
    diffs = df["ts_parsed"].diff()
    gap_rows = df[diffs > pd.Timedelta(minutes=5)].copy()
    oct16_row = df[df["timestamp"].astype(str).str.startswith("2026-10-16 14:20")]
    oct16_info = None
    if not oct16_row.empty:
        idx16 = int(oct16_row.index[0])
        prev_ts = str(df.loc[idx16 - 1, "timestamp"]) if idx16 > 0 else ""
        r16 = df.loc[idx16]
        oct16_info = {
            "timestamp": str(r16["timestamp"]),
            "prev_timestamp": prev_ts,
            "gap_minutes": float((df.loc[idx16, "ts_parsed"] - df.loc[idx16 - 1, "ts_parsed"]).total_seconds() / 60.0) if idx16 > 0 else 0.0,
            "open": float(r16["open"]),
            "high": float(r16["high"]),
            "low": float(r16["low"]),
            "close": float(r16["close"]),
            "range_usd": round(float(r16["high"] - r16["low"]), 2),
            "volume": float(r16["volume"]),
            "finding": "Preceded by 15-min gap (14:05 -> 14:20); retained with UNUSUAL_INTERVAL_HIGH_RANGE flag pending tick verification.",
        }

    # Assign quality flags & quarantine decisions
    quality_flags = []
    exclusion_reasons = []
    quarantine_mask = invalid_ohlc_mask | neg_vol_mask | misaligned_mask

    for idx, row in df.iterrows():
        if invalid_ohlc_mask.loc[idx]:
            quality_flags.append("INVALID_OHLC")
            exclusion_reasons.append("OHLC relationship or positive price check failed.")
        elif neg_vol_mask.loc[idx]:
            quality_flags.append("NEGATIVE_VOLUME")
            exclusion_reasons.append("Negative volume.")
        elif misaligned_mask.loc[idx]:
            flag = "MISALIGNED_FLAT_ZERO_VOL" if (flat_price_mask.loc[idx] and zero_vol_mask.loc[idx]) else "MISALIGNED_TIMESTAMP"
            quality_flags.append(flag)
            exclusion_reasons.append(f"Timestamp {row['timestamp']} does not align with 5-minute M5 schedule.")
        elif str(row["timestamp"]).startswith("2026-10-16 14:20"):
            quality_flags.append("UNUSUAL_INTERVAL_HIGH_RANGE")
            exclusion_reasons.append("")
        elif zero_vol_mask.loc[idx]:
            quality_flags.append("ZERO_VOLUME_KEEP")
            exclusion_reasons.append("")
        else:
            quality_flags.append("OK")
            exclusion_reasons.append("")

    df["quality_flag"] = quality_flags
    df["exclusion_reason"] = exclusion_reasons

    quarantined = df[quarantine_mask].drop(columns=["ts_parsed"]).copy()
    validated = df[~quarantine_mask].drop(columns=["ts_parsed", "exclusion_reason"]).copy()

    validated_csv = out_dir / "validated_m5.csv"
    quarantined_csv = out_dir / "quarantined_rows.csv"
    validated.to_csv(validated_csv, index=False)
    quarantined.to_csv(quarantined_csv, index=False)

    # Check daily market-break hour shift before/after Nov 1
    big_breaks = df[diffs >= pd.Timedelta(minutes=30)].copy()
    pre_nov = big_breaks[big_breaks["ts_parsed"] < pd.Timestamp("2026-11-01")]
    post_nov = big_breaks[big_breaks["ts_parsed"] >= pd.Timestamp("2026-11-01")]

    abnormal_records = quarantined[["timestamp", "open", "high", "low", "close", "volume", "quality_flag", "exclusion_reason"]].to_dict(orient="records")

    report = {
        "input_csv": str(input_csv),
        "raw_original_csv": str(raw_copy),
        "validated_m5_csv": str(validated_csv),
        "quarantined_rows_csv": str(quarantined_csv),
        "total_candles": n_total,
        "validated_candles": len(validated),
        "quarantined_candles": len(quarantined),
        "first_timestamp": str(df["timestamp"].iloc[0]),
        "last_timestamp": str(df["timestamp"].iloc[-1]),
        "unique_dates": int(df["ts_parsed"].dt.date.nunique()),
        "duplicate_timestamps": n_dups,
        "chronological_monotonic": is_mono,
        "invalid_ohlc_count": int(invalid_ohlc_mask.sum()),
        "negative_volume_count": int(neg_vol_mask.sum()),
        "zero_volume_count": int(zero_vol_mask.sum()),
        "flat_price_count": int(flat_price_mask.sum()),
        "misaligned_timestamp_count": int(misaligned_mask.sum()),
        "gaps_over_5min_count": len(gap_rows),
        "oct_16_1420_investigation": oct16_info,
        "timezone_and_provenance": {
            "broker_source": "YAHOO_GC_F_FUTURES_PROXY (NOT Octa MT5)",
            "timezone_status": "UNVERIFIED_NO_TZ_HEADER",
            "observed_break_shift": {
                "pre_nov1_prev_bar_hours": sorted(pre_nov["ts_parsed"].dt.hour.unique().tolist()) if not pre_nov.empty else [],
                "post_nov1_prev_bar_hours": sorted(post_nov["ts_parsed"].dt.hour.unique().tolist()) if not post_nov.empty else [],
                "note": "Daily break shifts by ~1 hour around Nov 1 (consistent with US/server DST); MT5 terminal offline so server TZ cannot be verified via MT5 metadata.",
            },
            "missing_fields": ["bid", "ask", "spread", "tick_sequence", "commission", "swap", "mt5_symbol_spec"],
        },
        "abnormal_records": abnormal_records,
    }
    (out_dir / "data_quality_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def add_causal_structure_features(df_m5: pd.DataFrame) -> pd.DataFrame:
    """Phase 3: Add strictly causal 3/3 confirmed pivots, PDH/PDL, PWH/PWL, FVG, OB, and regime."""
    out = df_m5.copy()
    highs = out["high"].astype(float).values
    lows = out["low"].astype(float).values
    n = len(out)

    # Causal 3-left / 3-right pivot confirmation: pivot at k=i-3 becomes known ONLY at bar i
    conf_swing_high = np.full(n, np.nan)
    conf_swing_low = np.full(n, np.nan)
    last_sh = np.nan
    last_sl = np.nan
    for i in range(6, n):
        k = i - 3
        win_h = highs[k - 3 : k + 4]
        win_l = lows[k - 3 : k + 4]
        if highs[k] == np.max(win_h):
            last_sh = highs[k]
        if lows[k] == np.min(win_l):
            last_sl = lows[k]
        conf_swing_high[i] = last_sh
        conf_swing_low[i] = last_sl

    out["confirmed_swing_high"] = conf_swing_high
    out["confirmed_swing_low"] = conf_swing_low

    # Causal PDH/PDL & PWH/PWL from prior completed calendar day/week
    ts = pd.to_datetime(out["timestamp"])
    dates = ts.dt.normalize()
    daily_stats = out.groupby(dates).agg(pdh=("high", "max"), pdl=("low", "min")).shift(1)
    out["pdh"] = dates.map(daily_stats["pdh"]).values
    out["pdl"] = dates.map(daily_stats["pdl"]).values

    weeks = ts.dt.to_period("W")
    weekly_stats = out.groupby(weeks).agg(pwh=("high", "max"), pwl=("low", "min")).shift(1)
    out["pwh"] = weeks.map(weekly_stats["pwh"]).values
    out["pwl"] = weeks.map(weekly_stats["pwl"]).values

    out = detect_fvg(out)
    out = detect_order_blocks(out)
    out["regime"] = np.where(out["h1_trend_bias"].abs() == 1, "TREND", "RANGE")
    return out


def render_annotated_200bar_chart(
    df_window: pd.DataFrame,
    out_path: Path,
    *,
    title: str,
    action: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
) -> None:
    """Phase 5: Render 200 completed M5 candles ending at decision bar with PDH/PDL, pivots, entry/SL/TP."""
    plot_df = df_window.tail(200).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=100)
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
        ax.plot([idx, idx], [lows[idx], highs[idx]], color=color, linewidth=0.7)
        body_lo = min(opens[idx], closes[idx])
        body_hi = max(opens[idx], closes[idx])
        ax.bar(idx, max(body_hi - body_lo, 0.05), bottom=body_lo, width=0.6, color=color, edgecolor=color, linewidth=0.3)

    if "ema_20" in plot_df.columns:
        ax.plot(xs, plot_df["ema_20"].astype(float).values, color="#38bdf8", linewidth=0.9, alpha=0.85, label="EMA20")
    if "ema_50" in plot_df.columns:
        ax.plot(xs, plot_df["ema_50"].astype(float).values, color="#f59e0b", linewidth=0.9, alpha=0.85, label="EMA50")

    last_row = plot_df.iloc[-1]
    for col, clr, lbl in (("pdh", "#a855f7", "PDH"), ("pdl", "#c084fc", "PDL"), ("confirmed_swing_high", "#94a3b8", "SwHigh"), ("confirmed_swing_low", "#64748b", "SwLow")):
        val = last_row.get(col)
        if pd.notna(val):
            ax.axhline(float(val), color=clr, linestyle="-.", linewidth=0.65, alpha=0.7, label=f"{lbl} {float(val):.2f}")

    ax.axhline(entry, color="#f8fafc", linestyle="--", linewidth=1.0, label=f"Entry {entry:.2f}")
    ax.axhline(sl, color="#f87171", linestyle=":", linewidth=1.0, label=f"SL {sl:.2f}")
    ax.axhline(tp1, color="#4ade80", linestyle=":", linewidth=1.0, label=f"TP1 {tp1:.2f}")
    ax.axhline(tp2, color="#10b981", linestyle="-.", linewidth=0.9, label=f"TP2 {tp2:.2f}")

    ax.set_title(title, color="#f8fafc", fontsize=8.5, pad=6)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(color="#1e293b", linestyle="-", linewidth=0.4, alpha=0.5)
    ax.legend(loc="upper left", fontsize=6.0, ncol=2, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_preparation(step_bars: int = 12, max_images: int = 120) -> dict[str, Any]:
    audit = audit_and_split_dataset()
    val_df = pd.read_csv(OUT_DIR / "validated_m5.csv")
    val_df["timestamp"] = pd.to_datetime(val_df["timestamp"])
    val_df["tick_volume"] = val_df["volume"]

    df_h1_all = compute_indicator_dataframe(_resample_ohlc(val_df, "1h"))
    df_m15_all = compute_indicator_dataframe(_resample_ohlc(val_df, "15min"), df_h1=df_h1_all)
    df_m5_all = add_causal_structure_features(compute_indicator_dataframe(val_df, df_h1=df_h1_all))
    df_h4_all = resample_h1_to_h4(df_h1_all)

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

    img_dir = OUT_DIR / "images"
    meta_dir = OUT_DIR / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    images_rendered = 0
    for i in range(220, len(df_m5_all) - 50, step_bars):
        ts_now = df_m5_all["timestamp"].iloc[i]
        m5_win = df_m5_all.iloc[i - 199 : i + 1]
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

        for sname, cls_or_tag in strat_list:
            if cls_or_tag == "BOS":
                st, sig, reason = BOSRetestFSM.evaluate(df_m15=m15_win, df_h1=h1_win, df_h4=h4_win)
                if sig is None or sig.action not in ("BUY", "SELL"):
                    continue
                action = sig.action
                entry, sl, tp1, tp2 = float(sig.entry), float(sig.sl), float(sig.tp1), float(sig.tp2)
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
                conf_label = "CONFIRMED" if session_allowed else "REJECTED_SESSION"
                rationale = sig.rationale

            out_info = simulate_outcome_with_excursions(fut, action, entry, sl, tp1, tp2, cost_usd=0.52)
            sample_id = f"audited_{i}_{sname}"
            img_rel = ""
            if images_rendered < max_images:
                img_path = img_dir / f"{sample_id}.png"
                render_annotated_200bar_chart(
                    m5_win,
                    img_path,
                    title=f"{sname} | {action} ({conf_label}) | {ts_now}",
                    action=action,
                    entry=entry,
                    sl=sl,
                    tp1=tp1,
                    tp2=tp2,
                )
                img_rel = str(img_path.relative_to(ROOT))
                images_rendered += 1

            record = {
                "sample_id": sample_id,
                "candidate_timestamp": str(ts_now),
                "strategy": sname,
                "setup_status": "CANDIDATE",
                "confirmation_status": conf_label,
                "action": action,
                "session_window": session_name,
                "regime": str(last_bar.get("regime", "RANGE")),
                "atr_14": round(float(last_bar.get("atr", 0.0) or 0.0), 3),
                "rsi_14": round(float(last_bar.get("rsi", 50.0) or 50.0), 2),
                "ema_20": round(float(last_bar.get("ema_20", 0.0) or 0.0), 2),
                "ema_50": round(float(last_bar.get("ema_50", 0.0) or 0.0), 2),
                "entry": round(entry, 2),
                "sl": round(sl, 2),
                "tp1": round(tp1, 2),
                "tp2": round(tp2, 2),
                "assumed_spread_usd": 0.42,
                "assumed_total_cost_usd": 0.52,
                "expiry_bars": 48,
                "outcome_label": out_info["outcome_label"],
                "net_r": out_info["net_r"],
                "mae_r": out_info["mae_r"],
                "mfe_r": out_info["mfe_r"],
                "bars_to_resolution": out_info["bars_to_resolution"],
                "image_path": img_rel,
                "rationale": rationale,
            }
            rows.append(record)
            if img_rel:
                (meta_dir / f"{sample_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    df_examples = pd.DataFrame(rows)
    df_examples.to_csv(OUT_DIR / "training_examples.csv", index=False)

    strat_summary = {}
    if not df_examples.empty:
        for sname, grp in df_examples.groupby("strategy"):
            strat_summary[sname] = {
                "candidates": int(len(grp)),
                "confirmed": int((grp["confirmation_status"] == "CONFIRMED").sum()),
                "tp_first": int(grp["outcome_label"].isin(["TP1_FIRST", "TP2_FIRST"]).sum()),
                "sl_first": int((grp["outcome_label"] == "SL_FIRST").sum()),
                "expired": int((grp["outcome_label"] == "EXPIRED").sum()),
                "avg_net_r": round(float(grp["net_r"].mean()), 3),
            }

    final_summary = {
        "audit": audit,
        "training_examples_count": len(df_examples),
        "images_rendered": images_rendered,
        "confirmed_total": int((df_examples["confirmation_status"] == "CONFIRMED").sum()) if not df_examples.empty else 0,
        "outcome_counts": df_examples["outcome_label"].value_counts().to_dict() if not df_examples.empty else {},
        "strategy_summary": strat_summary,
        "suitability_verdict": "Suitable for initial structure/strategy development and pipeline testing. NOT sufficient alone for profitable live ML training (missing Octa Bid/Ask ticks, verified timezone, and 22 days stale vs 2026-12-09).",
    }
    (OUT_DIR / "final_prep_summary.json").write_text(json.dumps(final_summary, indent=2, default=str), encoding="utf-8")
    return final_summary


if __name__ == "__main__":
    res = run_preparation()
    print(json.dumps({k: v for k, v in res.items() if k != "audit"}, indent=2))
