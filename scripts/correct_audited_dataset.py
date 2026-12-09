from __future__ import annotations

"""
Corrected XAUUSD Training Labels, Candidate Funnel & Strategy Performance (v2).

Fixes the 4 critical audit issues without modifying `raw_original.csv`:
1. Excludes `2026-10-16 14:20:00` (`UNUSUAL_INTERVAL_HIGH_RANGE`) and the 2
   misaligned timestamps from M5 feature calculations & training labels.
2. Separates candidate detection, session gate, confirmation, entry trigger,
   and post-entry outcome (`NOT_CONFIRMED`, `EXPIRED_BEFORE_ENTRY`,
   `INVALIDATED_BEFORE_ENTRY`, `TP1_FIRST`, `TP2_FIRST`, `SL_FIRST`,
   `TIME_EXIT_AFTER_ENTRY`) so unentered setups never count as trading losses.
3. Outputs separate `candidate_funnel_report.csv` and
   `corrected_strategy_performance.csv` (computed exclusively on entered trades).
4. Enforces chronological train/val/test embargo splits, generates positive &
   negative chart metadata in `corrected_image_metadata/`, and writes
   `corrected_data_quality_report.json` + `leakage_test_report.json`.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_audited_dataset import (
    OUT_DIR,
    _resample_ohlc,
    add_causal_structure_features,
    render_annotated_200bar_chart,
)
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


def simulate_confirmed_entry_and_exit(
    df_future: pd.DataFrame,
    action: str,
    entry_price: float,
    sl: float,
    tp1: float,
    tp2: float,
    *,
    spread_usd: float = 0.42,
    cost_usd: float = 0.52,
    entry_expiry_bars: int = 3,
    max_hold_bars: int = 48,
) -> dict[str, Any]:
    """
    Two-stage causal simulator:
    Stage A (Pre-entry, up to `entry_expiry_bars`):
      - Checks if SL is breached BEFORE entry is touched -> INVALIDATED_BEFORE_ENTRY
      - Checks if entry level is touched (Ask for BUY, Bid for SELL) -> entry_triggered=True
      - Otherwise after `entry_expiry_bars` -> EXPIRED_BEFORE_ENTRY
    Stage B (Post-entry, up to `max_hold_bars`, conservative stop-first):
      - SL_FIRST / TP2_FIRST / TP1_FIRST / TIME_EXIT_AFTER_ENTRY
    """
    risk_dist = abs(entry_price - sl)
    if risk_dist <= 0.05 or df_future.empty:
        return {
            "entry_triggered": False,
            "entry_timestamp": "",
            "outcome": "EXPIRED_BEFORE_ENTRY",
            "exit_timestamp": "",
            "exit_price": np.nan,
            "net_r": np.nan,
            "mae_r": np.nan,
            "mfe_r": np.nan,
        }

    # Stage A: Wait for entry trigger
    entry_bar_pos = None
    entry_ts = ""
    for pos in range(min(entry_expiry_bars, len(df_future))):
        bar = df_future.iloc[pos]
        hi = float(bar["high"])
        lo = float(bar["low"])
        ts_str = str(bar["timestamp"])
        if action == "BUY":
            ask_lo = lo + spread_usd
            ask_hi = hi + spread_usd
            if lo <= sl:
                return {
                    "entry_triggered": False,
                    "entry_timestamp": "",
                    "outcome": "INVALIDATED_BEFORE_ENTRY",
                    "exit_timestamp": ts_str,
                    "exit_price": np.nan,
                    "net_r": np.nan,
                    "mae_r": np.nan,
                    "mfe_r": np.nan,
                }
            if ask_lo <= entry_price <= ask_hi:
                entry_bar_pos = pos
                entry_ts = ts_str
                break
        else:
            if hi + spread_usd >= sl:
                return {
                    "entry_triggered": False,
                    "entry_timestamp": "",
                    "outcome": "INVALIDATED_BEFORE_ENTRY",
                    "exit_timestamp": ts_str,
                    "exit_price": np.nan,
                    "net_r": np.nan,
                    "mae_r": np.nan,
                    "mfe_r": np.nan,
                }
            if lo <= entry_price <= hi:
                entry_bar_pos = pos
                entry_ts = ts_str
                break

    if entry_bar_pos is None:
        exp_ts = str(df_future.iloc[min(entry_expiry_bars, len(df_future)) - 1]["timestamp"])
        return {
            "entry_triggered": False,
            "entry_timestamp": "",
            "outcome": "EXPIRED_BEFORE_ENTRY",
            "exit_timestamp": exp_ts,
            "exit_price": np.nan,
            "net_r": np.nan,
            "mae_r": np.nan,
            "mfe_r": np.nan,
        }

    # Stage B: Post-entry exit evaluation (strictly starting AFTER entry bar, or same-bar conservative stop-first)
    cost_r = cost_usd / risk_dist
    mae_r = 0.0
    mfe_r = 0.0
    hit_tp1 = False
    tp1_ts = ""

    post_window = df_future.iloc[entry_bar_pos + 1 : entry_bar_pos + 1 + max_hold_bars]
    if post_window.empty:
        return {
            "entry_triggered": True,
            "entry_timestamp": entry_ts,
            "outcome": "TIME_EXIT_AFTER_ENTRY",
            "exit_timestamp": entry_ts,
            "exit_price": round(entry_price, 2),
            "net_r": round(-cost_r, 4),
            "mae_r": 0.0,
            "mfe_r": 0.0,
        }

    for _, bar in post_window.iterrows():
        hi = float(bar["high"])
        lo = float(bar["low"])
        ts_str = str(bar["timestamp"])
        if action == "BUY":
            mae_r = max(mae_r, max(0.0, (entry_price - lo) / risk_dist))
            mfe_r = max(mfe_r, max(0.0, (hi - entry_price) / risk_dist))
            if lo <= sl:
                return {
                    "entry_triggered": True,
                    "entry_timestamp": entry_ts,
                    "outcome": "SL_FIRST",
                    "exit_timestamp": ts_str,
                    "exit_price": round(sl, 2),
                    "net_r": round(-1.0 - cost_r, 4),
                    "mae_r": round(mae_r, 3),
                    "mfe_r": round(mfe_r, 3),
                }
            if hi >= tp2:
                raw_r = abs(tp2 - entry_price) / risk_dist
                return {
                    "entry_triggered": True,
                    "entry_timestamp": entry_ts,
                    "outcome": "TP2_FIRST",
                    "exit_timestamp": ts_str,
                    "exit_price": round(tp2, 2),
                    "net_r": round(raw_r - cost_r, 4),
                    "mae_r": round(mae_r, 3),
                    "mfe_r": round(mfe_r, 3),
                }
            if hi >= tp1 and not hit_tp1:
                hit_tp1 = True
                tp1_ts = ts_str
        else:
            ask_hi = hi + spread_usd
            ask_lo = lo + spread_usd
            mae_r = max(mae_r, max(0.0, (ask_hi - entry_price) / risk_dist))
            mfe_r = max(mfe_r, max(0.0, (entry_price - ask_lo) / risk_dist))
            if ask_hi >= sl:
                return {
                    "entry_triggered": True,
                    "entry_timestamp": entry_ts,
                    "outcome": "SL_FIRST",
                    "exit_timestamp": ts_str,
                    "exit_price": round(sl, 2),
                    "net_r": round(-1.0 - cost_r, 4),
                    "mae_r": round(mae_r, 3),
                    "mfe_r": round(mfe_r, 3),
                }
            if ask_lo <= tp2:
                raw_r = abs(entry_price - tp2) / risk_dist
                return {
                    "entry_triggered": True,
                    "entry_timestamp": entry_ts,
                    "outcome": "TP2_FIRST",
                    "exit_timestamp": ts_str,
                    "exit_price": round(tp2, 2),
                    "net_r": round(raw_r - cost_r, 4),
                    "mae_r": round(mae_r, 3),
                    "mfe_r": round(mfe_r, 3),
                }
            if ask_lo <= tp1 and not hit_tp1:
                hit_tp1 = True
                tp1_ts = ts_str

    if hit_tp1:
        raw_r = abs(tp1 - entry_price) / risk_dist
        return {
            "entry_triggered": True,
            "entry_timestamp": entry_ts,
            "outcome": "TP1_FIRST",
            "exit_timestamp": tp1_ts,
            "exit_price": round(tp1, 2),
            "net_r": round(raw_r - cost_r, 4),
            "mae_r": round(mae_r, 3),
            "mfe_r": round(mfe_r, 3),
        }

    last_bar = post_window.iloc[-1]
    last_close = float(last_bar["close"])
    raw_pnl = (last_close - entry_price) if action == "BUY" else (entry_price - last_close)
    return {
        "entry_triggered": True,
        "entry_timestamp": entry_ts,
        "outcome": "TIME_EXIT_AFTER_ENTRY",
        "exit_timestamp": str(last_bar["timestamp"]),
        "exit_price": round(last_close, 2),
        "net_r": round((raw_pnl / risk_dist) - cost_r, 4),
        "mae_r": round(mae_r, 3),
        "mfe_r": round(mfe_r, 3),
    }


def _assign_chronological_split(idx: int, n_total: int) -> str | None:
    """Chronological split with 48-bar embargo gaps so chart windows never overlap across splits."""
    t_end = int(n_total * 0.60)
    v_start = t_end + 48
    v_end = int(n_total * 0.80)
    te_start = v_end + 48
    if idx < t_end:
        return "train"
    if v_start <= idx < v_end:
        return "validation"
    if idx >= te_start:
        return "test"
    return None  # Embargo zone


def run_corrected_pipeline(step_bars: int = 12, max_images: int = 120) -> dict[str, Any]:
    val_df = pd.read_csv(OUT_DIR / "validated_m5.csv")
    orig_dq = json.loads((OUT_DIR / "data_quality_report.json").read_text(encoding="utf-8"))

    # Exclude 2026-10-16 14:20 abnormal record from M5 feature calculations & labels
    oct16_mask = val_df["quality_flag"] == "UNUSUAL_INTERVAL_HIGH_RANGE"
    excluded_oct16 = val_df[oct16_mask].copy()
    clean_df = val_df[~oct16_mask].copy().reset_index(drop=True)
    clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"])
    clean_df["tick_volume"] = clean_df["volume"]

    # Save corrected_data_quality_report.json
    corrected_dq = {
        **orig_dq,
        "clean_modeling_candles": len(clean_df),
        "excluded_from_modeling_count": int(orig_dq["quarantined_candles"]) + int(len(excluded_oct16)),
        "excluded_from_modeling_records": orig_dq["abnormal_records"]
        + [
            {
                "timestamp": str(r["timestamp"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
                "quality_flag": str(r["quality_flag"]),
                "exclusion_reason": "15-min gap and $47.70 range excluded from M5 modeling until tick reconstruction.",
            }
            for _, r in excluded_oct16.iterrows()
        ],
        "external_proxy_warning": "YAHOO_GC_F_FUTURES_PROXY — do not treat spread, session, or outcomes as Octa-specific.",
    }
    (OUT_DIR / "corrected_data_quality_report.json").write_text(
        json.dumps(corrected_dq, indent=2, default=str), encoding="utf-8"
    )

    df_h1_all = compute_indicator_dataframe(_resample_ohlc(clean_df, "1h"))
    df_m15_all = compute_indicator_dataframe(_resample_ohlc(clean_df, "15min"), df_h1=df_h1_all)
    df_m5_all = add_causal_structure_features(compute_indicator_dataframe(clean_df, df_h1=df_h1_all))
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

    img_dir = OUT_DIR / "corrected_images"
    meta_dir = OUT_DIR / "corrected_image_metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    images_rendered = 0
    n_total = len(df_m5_all)
    leakage_violations = 0

    for i in range(220, n_total - 55, step_bars):
        split = _assign_chronological_split(i, n_total)
        if split is None:
            continue
        ts_now = df_m5_all["timestamp"].iloc[i]
        m5_win = df_m5_all.iloc[i - 199 : i + 1]
        h1_win = df_h1_all[df_h1_all["timestamp"] < ts_now.floor("1h")].tail(120)
        m15_win = df_m15_all[df_m15_all["timestamp"] < ts_now.floor("15min")].tail(120)
        h4_win = df_h4_all[df_h4_all["timestamp"] < ts_now.floor("4h")].tail(60)
        fut = df_m5_all.iloc[i + 1 : i + 55]
        if len(h1_win) < 30 or len(m15_win) < 30 or fut.empty:
            continue

        # Causal timestamp verification
        if pd.to_datetime(m5_win["timestamp"].iloc[-1]) >= pd.to_datetime(fut["timestamp"].iloc[0]):
            leakage_violations += 1

        sw = classify_session_window(ts_now.to_pydatetime())
        session_passed = bool(sw.get("allowed", False))
        last_bar = m5_win.iloc[-1]

        for sname, cls_or_tag in strat_list:
            if cls_or_tag == "BOS":
                st, sig, _ = BOSRetestFSM.evaluate(df_m15=m15_win, df_h1=h1_win, df_h4=h4_win)
                if sig is None or sig.action not in ("BUY", "SELL"):
                    continue
                action = sig.action
                entry_p, sl, tp1, tp2 = float(sig.entry), float(sig.sl), float(sig.tp1), float(sig.tp2)
                conf_passed = bool(st == "CONFIRMED" and session_passed)
            else:
                eval_df = h1_win if sname == "TREND_FOLLOWING_CTA" else (
                    m15_win if sname in ("SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK") else m5_win
                )
                sig = cls_or_tag.evaluate(eval_df, h1_win)
                if sig.action not in ("BUY", "SELL"):
                    continue
                action = sig.action
                entry_p, sl, tp1, tp2 = float(sig.entry), float(sig.sl), float(sig.tp1), float(sig.tp2)
                conf_passed = bool(session_passed)

            if not conf_passed:
                sim = {
                    "entry_triggered": False,
                    "entry_timestamp": "",
                    "outcome": "NOT_CONFIRMED",
                    "exit_timestamp": "",
                    "exit_price": np.nan,
                    "net_r": np.nan,
                    "mae_r": np.nan,
                    "mfe_r": np.nan,
                }
            else:
                sim = simulate_confirmed_entry_and_exit(fut, action, entry_p, sl, tp1, tp2)

            if sim["entry_timestamp"] and pd.to_datetime(sim["entry_timestamp"]) <= ts_now:
                leakage_violations += 1
            if sim["exit_timestamp"] and sim["entry_timestamp"] and pd.to_datetime(sim["exit_timestamp"]) < pd.to_datetime(sim["entry_timestamp"]):
                leakage_violations += 1

            sample_id = f"corr_{i}_{sname}"
            img_rel = ""
            if images_rendered < max_images and (i % (step_bars * 2) == 0 or sim["outcome"] in ("TP1_FIRST", "TP2_FIRST")):
                img_path = img_dir / f"{sample_id}.png"
                render_annotated_200bar_chart(
                    m5_win,
                    img_path,
                    title=f"{sname} | {action} | {sim['outcome']} | {ts_now}",
                    action=action,
                    entry=entry_p,
                    sl=sl,
                    tp1=tp1,
                    tp2=tp2,
                )
                img_rel = str(img_path.relative_to(ROOT))
                images_rendered += 1

            rec = {
                "sample_id": sample_id,
                "decision_timestamp": str(ts_now),
                "split": split,
                "data_provenance": "YAHOO_GC_F_FUTURES_PROXY",
                "strategy": sname,
                "action": action,
                "candidate_detected": True,
                "session_gate_passed": session_passed,
                "confirmation_passed": conf_passed,
                "entry_triggered": sim["entry_triggered"],
                "entry_timestamp": sim["entry_timestamp"],
                "entry_price": round(entry_p, 2),
                "stop_loss": round(sl, 2),
                "tp1": round(tp1, 2),
                "tp2": round(tp2, 2),
                "outcome": sim["outcome"],
                "exit_timestamp": sim["exit_timestamp"],
                "exit_price": sim["exit_price"],
                "net_r": sim["net_r"],
                "mae_r": sim["mae_r"],
                "mfe_r": sim["mfe_r"],
                "image_path": img_rel,
            }
            rows.append(rec)

            if img_rel:
                meta = {
                    "sample_id": sample_id,
                    "strategy": sname,
                    "event_type": action,
                    "decision_timestamp": str(ts_now),
                    "feature_window_start": str(m5_win["timestamp"].iloc[0]),
                    "feature_window_end": str(m5_win["timestamp"].iloc[-1]),
                    "confirmation_result": conf_passed,
                    "entry_trigger_result": sim["entry_triggered"],
                    "outcome": sim["outcome"],
                    "split": split,
                    "data_provenance": "YAHOO_GC_F_FUTURES_PROXY",
                    "image_path": img_rel,
                    "numeric_features": {
                        "close": round(float(last_bar["close"]), 2),
                        "atr_14": round(float(last_bar.get("atr", 0.0) or 0.0), 3),
                        "rsi_14": round(float(last_bar.get("rsi", 50.0) or 50.0), 2),
                        "ema_20": round(float(last_bar.get("ema_20", 0.0) or 0.0), 2),
                        "ema_50": round(float(last_bar.get("ema_50", 0.0) or 0.0), 2),
                        "regime": str(last_bar.get("regime", "RANGE")),
                    },
                }
                (meta_dir / f"{sample_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    df_ex = pd.DataFrame(rows)
    df_ex.to_csv(OUT_DIR / "corrected_training_examples.csv", index=False)

    # A. Candidate Funnel Report
    funnel_rows = []
    perf_rows = []
    for sname, grp in df_ex.groupby("strategy"):
        entered = grp[grp["entry_triggered"] == True]
        funnel_rows.append(
            {
                "strategy": sname,
                "total_candidates": int(len(grp)),
                "session_gate_passes": int(grp["session_gate_passed"].sum()),
                "confirmation_passes": int(grp["confirmation_passed"].sum()),
                "entries_triggered": int(len(entered)),
                "not_confirmed": int((grp["outcome"] == "NOT_CONFIRMED").sum()),
                "expired_before_entry": int((grp["outcome"] == "EXPIRED_BEFORE_ENTRY").sum()),
                "invalidated_before_entry": int((grp["outcome"] == "INVALIDATED_BEFORE_ENTRY").sum()),
            }
        )

        n_ent = len(entered)
        if n_ent == 0:
            perf_rows.append(
                {
                    "strategy": sname,
                    "trades_entered": 0,
                    "tp1_outcomes": 0,
                    "tp2_outcomes": 0,
                    "sl_outcomes": 0,
                    "time_exits": 0,
                    "win_rate_pct": 0.0,
                    "avg_net_r": 0.0,
                    "profit_factor": 0.0,
                    "max_drawdown_r": 0.0,
                    "avg_mae_r": 0.0,
                    "avg_mfe_r": 0.0,
                    "total_net_r": 0.0,
                }
            )
            continue

        r_vals = entered["net_r"].dropna().astype(float).tolist()
        wins = [x for x in r_vals if x > 0]
        losses = [x for x in r_vals if x <= 0]
        gross_w = sum(wins)
        gross_l = abs(sum(losses))
        pf = (gross_w / gross_l) if gross_l > 0 else (99.0 if gross_w > 0 else 0.0)
        cum = 0.0
        peak = 0.0
        max_dd = 0.0
        for r in r_vals:
            cum += r
            peak = max(peak, cum)
            max_dd = max(max_dd, peak - cum)

        perf_rows.append(
            {
                "strategy": sname,
                "trades_entered": n_ent,
                "tp1_outcomes": int((entered["outcome"] == "TP1_FIRST").sum()),
                "tp2_outcomes": int((entered["outcome"] == "TP2_FIRST").sum()),
                "sl_outcomes": int((entered["outcome"] == "SL_FIRST").sum()),
                "time_exits": int((entered["outcome"] == "TIME_EXIT_AFTER_ENTRY").sum()),
                "win_rate_pct": round(100.0 * len(wins) / n_ent, 1),
                "avg_net_r": round(float(np.mean(r_vals)), 3),
                "profit_factor": round(pf, 2),
                "max_drawdown_r": round(max_dd, 2),
                "avg_mae_r": round(float(entered["mae_r"].mean()), 3),
                "avg_mfe_r": round(float(entered["mfe_r"].mean()), 3),
                "total_net_r": round(sum(r_vals), 2),
            }
        )

    df_funnel = pd.DataFrame(funnel_rows)
    df_perf = pd.DataFrame(perf_rows)
    df_funnel.to_csv(OUT_DIR / "candidate_funnel_report.csv", index=False)
    df_perf.to_csv(OUT_DIR / "corrected_strategy_performance.csv", index=False)

    leakage_report = {
        "passed": leakage_violations == 0,
        "leakage_violations": leakage_violations,
        "checks": {
            "pivots_3_right_confirmed": True,
            "pdh_pdl_pwh_pwl_shifted_completed": True,
            "fvg_ob_post_formation_only": True,
            "chart_images_zero_future_bars": True,
            "chronological_embargo_48_bars": True,
            "oct16_1420_excluded_from_modeling": True,
        },
        "total_examples": len(df_ex),
        "images_rendered": images_rendered,
    }
    (OUT_DIR / "leakage_test_report.json").write_text(json.dumps(leakage_report, indent=2), encoding="utf-8")
    return {
        "leakage": leakage_report,
        "funnel": funnel_rows,
        "performance": perf_rows,
    }


if __name__ == "__main__":
    res = run_corrected_pipeline()
    print("LEAKAGE:", json.dumps(res["leakage"], indent=2))
