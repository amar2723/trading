from __future__ import annotations

"""
Strategy Validation & Signal Quality Research (v2 — Research Only).

Fixes funnel semantics, removes PF=99 capping, breaks out positive vs negative
time exits, evaluates chronological walk-forward splits, measures strategy
overlap, and runs a 1-position-at-a-time deduplicated portfolio replay.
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

from scripts.correct_audited_dataset import _assign_chronological_split, simulate_confirmed_entry_and_exit
from scripts.prepare_audited_dataset import OUT_DIR, _resample_ohlc, add_causal_structure_features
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


PRIORITY_STRATEGIES = {
    "S10_FVG_RETEST",
    "SESSION_BREAKOUT_CONTINUATION",
    "S04_EQUAL_HIGH_LOW_SWEEP",
    "DONCHIAN_BREAKOUT",
    "BOS_RETEST_CONFIRMATION",
}


def _simulate_with_holding(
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
    sim = simulate_confirmed_entry_and_exit(
        df_future,
        action,
        entry_price,
        sl,
        tp1,
        tp2,
        spread_usd=spread_usd,
        cost_usd=cost_usd,
        entry_expiry_bars=entry_expiry_bars,
        max_hold_bars=max_hold_bars,
    )
    holding_bars = 0
    if sim["entry_triggered"] and sim["entry_timestamp"] and sim["exit_timestamp"]:
        t_in = pd.to_datetime(sim["entry_timestamp"])
        t_out = pd.to_datetime(sim["exit_timestamp"])
        holding_bars = max(1, int(round((t_out - t_in).total_seconds() / 300.0)))
    sim["holding_bars"] = holding_bars
    return sim


def _compute_metrics_v2(entered_df: pd.DataFrame) -> dict[str, Any]:
    n = len(entered_df)
    if n == 0:
        return {
            "trades_entered": 0,
            "tp1_outcomes": 0,
            "tp2_outcomes": 0,
            "sl_outcomes": 0,
            "positive_time_exits": 0,
            "negative_time_exits": 0,
            "gross_profit_r": 0.0,
            "gross_loss_r": 0.0,
            "net_expectancy_r": 0.0,
            "profit_factor": "UNDEFINED",
            "max_drawdown_r": 0.0,
            "avg_mae_r": 0.0,
            "avg_mfe_r": 0.0,
            "avg_holding_bars": 0.0,
            "stressed_expectancy_r": 0.0,
        }

    r_vals = entered_df["net_r"].astype(float).tolist()
    stress_vals = entered_df["stressed_net_r"].astype(float).tolist()
    wins = [x for x in r_vals if x > 0]
    losses = [x for x in r_vals if x <= 0]
    gross_profit = round(float(sum(wins)), 3)
    gross_loss = round(float(abs(sum(losses))), 3)
    pf: Any = round(gross_profit / gross_loss, 3) if gross_loss > 0 else "UNDEFINED_ZERO_GROSS_LOSS"

    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in r_vals:
        cum += r
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    time_exits = entered_df[entered_df["outcome"] == "TIME_EXIT_AFTER_ENTRY"]
    pos_te = int((time_exits["net_r"].astype(float) > 0).sum())
    neg_te = int((time_exits["net_r"].astype(float) <= 0).sum())

    return {
        "trades_entered": n,
        "tp1_outcomes": int((entered_df["outcome"] == "TP1_FIRST").sum()),
        "tp2_outcomes": int((entered_df["outcome"] == "TP2_FIRST").sum()),
        "sl_outcomes": int((entered_df["outcome"] == "SL_FIRST").sum()),
        "positive_time_exits": pos_te,
        "negative_time_exits": neg_te,
        "gross_profit_r": gross_profit,
        "gross_loss_r": gross_loss,
        "net_expectancy_r": round(float(np.mean(r_vals)), 3),
        "profit_factor": pf,
        "max_drawdown_r": round(max_dd, 3),
        "avg_mae_r": round(float(entered_df["mae_r"].mean()), 3),
        "avg_mfe_r": round(float(entered_df["mfe_r"].mean()), 3),
        "avg_holding_bars": round(float(entered_df["holding_bars"].mean()), 1),
        "stressed_expectancy_r": round(float(np.mean(stress_vals)), 3),
    }


def run_research_v2(step_bars: int = 12) -> dict[str, Any]:
    val_df = pd.read_csv(OUT_DIR / "validated_m5.csv")
    clean_df = val_df[val_df["quality_flag"] != "UNUSUAL_INTERVAL_HIGH_RANGE"].copy().reset_index(drop=True)
    clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"])
    clean_df["tick_volume"] = clean_df["volume"]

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

    records: list[dict[str, Any]] = []
    n_total = len(df_m5_all)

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

        sw = classify_session_window(ts_now.to_pydatetime())
        session_passed = bool(sw.get("allowed", False))
        session_code = "SESSION_OK" if session_passed else str(sw.get("veto_reason_code") or "SESSION_BLOCKED")
        last_bar = m5_win.iloc[-1]
        regime = str(last_bar.get("regime", "RANGE"))
        h1_bias = int(last_bar.get("h1_trend_bias", 0) or 0)

        for sname, cls_or_tag in strat_list:
            if cls_or_tag == "BOS":
                st, sig, reason = BOSRetestFSM.evaluate(df_m15=m15_win, df_h1=h1_win, df_h4=h4_win)
                if st in ("REJECT", "NO_SETUP") and sig is None:
                    continue
                tech_confirmed = bool(st == "CONFIRMED" and sig is not None and sig.action in ("BUY", "SELL"))
                tech_code = "BOS_RETEST_CONFIRMED" if tech_confirmed else f"TECH_{st}"
                action = sig.action if sig is not None else "HOLD"
                entry_p = float(sig.entry) if sig is not None else float(last_bar["close"])
                sl = float(sig.sl) if sig is not None else entry_p
                tp1 = float(sig.tp1) if sig is not None else entry_p
                tp2 = float(sig.tp2) if sig is not None else entry_p
            else:
                eval_df = h1_win if sname == "TREND_FOLLOWING_CTA" else (
                    m15_win if sname in ("SESSION_BREAKOUT_CONTINUATION", "VWAP_EMA_PULLBACK") else m5_win
                )
                sig = cls_or_tag.evaluate(eval_df, h1_win)
                if sig.action not in ("BUY", "SELL"):
                    continue
                action = sig.action
                entry_p, sl, tp1, tp2 = float(sig.entry), float(sig.sl), float(sig.tp1), float(sig.tp2)
                # Independent technical confirmation: require H1 directional agreement
                opposes_h1 = (action == "BUY" and h1_bias == -1) or (action == "SELL" and h1_bias == 1)
                tech_confirmed = not opposes_h1
                tech_code = "TECH_CONFIRMED" if tech_confirmed else "TECH_OPPOSES_H1_BIAS"

            both_passed = bool(session_passed and tech_confirmed and action in ("BUY", "SELL"))
            if not both_passed:
                sim = {
                    "entry_triggered": False,
                    "entry_timestamp": "",
                    "outcome": "NOT_CONFIRMED",
                    "exit_timestamp": "",
                    "exit_price": np.nan,
                    "net_r": np.nan,
                    "mae_r": np.nan,
                    "mfe_r": np.nan,
                    "holding_bars": 0,
                }
                stress_r = np.nan
            else:
                sim = _simulate_with_holding(fut, action, entry_p, sl, tp1, tp2, spread_usd=0.42, cost_usd=0.52)
                sim_stress = _simulate_with_holding(fut, action, entry_p, sl, tp1, tp2, spread_usd=0.60, cost_usd=0.80)
                stress_r = sim_stress["net_r"]

            records.append(
                {
                    "bar_index": i,
                    "decision_timestamp": str(ts_now),
                    "split": split,
                    "regime": regime,
                    "session_window": str(sw.get("session_window", "")),
                    "strategy": sname,
                    "action": action,
                    "candidate_detected": True,
                    "session_gate_passed": session_passed,
                    "session_reason_code": session_code,
                    "technical_confirmed": tech_confirmed,
                    "technical_reason_code": tech_code,
                    "entry_triggered": sim["entry_triggered"],
                    "entry_timestamp": sim["entry_timestamp"],
                    "entry_price": round(entry_p, 2),
                    "stop_loss": round(sl, 2),
                    "tp1": round(tp1, 2),
                    "tp2": round(tp2, 2),
                    "outcome": sim["outcome"],
                    "exit_timestamp": sim["exit_timestamp"],
                    "net_r": sim["net_r"],
                    "stressed_net_r": stress_r,
                    "mae_r": sim["mae_r"],
                    "mfe_r": sim["mfe_r"],
                    "holding_bars": sim["holding_bars"],
                }
            )

    df = pd.DataFrame(records)

    # 1. strategy_funnel_v2.csv
    funnel_rows = []
    metrics_rows = []
    te_rows = []
    wf_rows = []

    for sname, grp in df.groupby("strategy"):
        entered = grp[grp["entry_triggered"] == True]
        funnel_rows.append(
            {
                "strategy": sname,
                "candidates_detected": int(len(grp)),
                "session_gate_passes": int(grp["session_gate_passed"].sum()),
                "technical_confirmed": int(grp["technical_confirmed"].sum()),
                "both_gates_passed": int((grp["session_gate_passed"] & grp["technical_confirmed"]).sum()),
                "entries_triggered": int(len(entered)),
                "expired_before_entry": int((grp["outcome"] == "EXPIRED_BEFORE_ENTRY").sum()),
                "invalidated_before_entry": int((grp["outcome"] == "INVALIDATED_BEFORE_ENTRY").sum()),
                "session_rejected": int((~grp["session_gate_passed"]).sum()),
                "technical_rejected": int((~grp["technical_confirmed"]).sum()),
            }
        )

        m = _compute_metrics_v2(entered)
        metrics_rows.append({"strategy": sname, "is_priority": sname in PRIORITY_STRATEGIES, **m})

        te_df = entered[entered["outcome"] == "TIME_EXIT_AFTER_ENTRY"]
        te_rows.append(
            {
                "strategy": sname,
                "total_time_exits": int(len(te_df)),
                "positive_time_exits": int((te_df["net_r"].astype(float) > 0).sum()) if not te_df.empty else 0,
                "negative_time_exits": int((te_df["net_r"].astype(float) <= 0).sum()) if not te_df.empty else 0,
                "avg_time_exit_r": round(float(te_df["net_r"].mean()), 3) if not te_df.empty else 0.0,
            }
        )

        for sp in ("train", "validation", "test"):
            sub_ent = entered[entered["split"] == sp]
            sm = _compute_metrics_v2(sub_ent)
            wf_rows.append({"strategy": sname, "split": sp, **sm})

    pd.DataFrame(funnel_rows).to_csv(OUT_DIR / "strategy_funnel_v2.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(OUT_DIR / "strategy_metrics_v2.csv", index=False)
    pd.DataFrame(te_rows).to_csv(OUT_DIR / "time_exit_breakdown.csv", index=False)
    pd.DataFrame(wf_rows).to_csv(OUT_DIR / "walk_forward_report.csv", index=False)

    # 2. strategy_overlap_report.csv
    entered_all = df[df["entry_triggered"] == True].copy()
    overlap_counts = entered_all.groupby("decision_timestamp")["strategy"].agg(["count", lambda s: ",".join(sorted(s))]).reset_index()
    overlap_counts.columns = ["decision_timestamp", "concurrent_entries", "strategies"]
    overlap_summary = overlap_counts[overlap_counts["concurrent_entries"] > 1].copy()
    overlap_summary.to_csv(OUT_DIR / "strategy_overlap_report.csv", index=False)

    # 3. portfolio_replay_report.json (1-position-at-a-time deduplicated chronological replay)
    def _dedup_portfolio(sub_df: pd.DataFrame) -> dict[str, Any]:
        if sub_df.empty:
            return {"trades": 0, "total_net_r": 0.0, "avg_net_r": 0.0, "max_drawdown_r": 0.0}
        ordered = sub_df.sort_values("entry_timestamp").copy()
        taken = []
        busy_until = pd.Timestamp.min
        for _, r in ordered.iterrows():
            t_in = pd.to_datetime(r["entry_timestamp"])
            t_out = pd.to_datetime(r["exit_timestamp"]) if r["exit_timestamp"] else t_in
            if t_in >= busy_until:
                taken.append(r)
                busy_until = t_out
        tdf = pd.DataFrame(taken)
        m = _compute_metrics_v2(tdf)
        return {
            "raw_entries": int(len(sub_df)),
            "deduplicated_trades": int(len(tdf)),
            "total_net_r": round(float(tdf["net_r"].sum()), 3) if not tdf.empty else 0.0,
            **m,
        }

    portfolio_report = {
        "data_provenance": "YAHOO_GC_F_FUTURES_PROXY",
        "research_only": True,
        "all_strategies_dedup": _dedup_portfolio(entered_all),
        "priority_5_dedup": _dedup_portfolio(entered_all[entered_all["strategy"].isin(PRIORITY_STRATEGIES)]),
        "overlap_timestamps_count": int(len(overlap_summary)),
    }
    (OUT_DIR / "portfolio_replay_report.json").write_text(json.dumps(portfolio_report, indent=2), encoding="utf-8")

    return {
        "funnel_count": len(funnel_rows),
        "overlap_timestamps": len(overlap_summary),
        "portfolio": portfolio_report,
    }


if __name__ == "__main__":
    res = run_research_v2()
    print(json.dumps(res, indent=2))
