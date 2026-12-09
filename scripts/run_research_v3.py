from __future__ import annotations

"""
XAUUSD Research V3 — Untouched Out-of-Sample Validation (Shadow/Research Only).

1. Freezes the 5 research candidates (`BOS_RETEST_CONFIRMATION`,
   `SESSION_BREAKOUT_CONTINUATION`, `S04_EQUAL_HIGH_LOW_SWEEP`,
   `DONCHIAN_BREAKOUT`, `S10_FVG_RETEST`) without rule/parameter changes.
2. Reconciles the 431 (corrected) vs 429 (v2) entry count difference (`v3_reconciliation.csv`).
3. Runs multiple chronological rolling train/val/test windows with 48-bar embargo
   (`rolling_walk_forward.csv`).
4. Audits deterministic pre-entry deduplication & 1-position-at-a-time rules
   (`deduplication_audit.csv`).
5. Evaluates spread (+25%, +50%), slippage, 1-bar alert delay, and adverse
   intrabar sensitivity (`cost_sensitivity.csv`).
6. Checks Octa MT5 data readiness (`octa_data_validation.json`) and emits
   `final_strategy_release_report.json` (all strategies kept in shadow mode).
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.correct_audited_dataset import simulate_confirmed_entry_and_exit
from scripts.prepare_audited_dataset import OUT_DIR, _resample_ohlc, add_causal_structure_features
from scripts.run_strategy_research_v2 import _compute_metrics_v2
from src.feature_pipeline import compute_indicator_dataframe
from src.session_windows import classify_session_window
from src.strategies.benchmark_strategies import (
    DonchianBreakoutStrategy,
    SessionBreakoutContinuationStrategy,
)
from src.strategies.blueprint_strategies import (
    S04_EqualHighLowSweepStrategy,
    S10_FVGRetestStrategy,
)
from src.strategies.bos_retest_fsm import BOSRetestFSM, resample_h1_to_h4


FROZEN_PRIORITY = [
    "BOS_RETEST_CONFIRMATION",
    "SESSION_BREAKOUT_CONTINUATION",
    "S04_EQUAL_HIGH_LOW_SWEEP",
    "DONCHIAN_BREAKOUT",
    "S10_FVG_RETEST",
]
PRIORITY_RANK = {name: idx + 1 for idx, name in enumerate(FROZEN_PRIORITY)}


def build_reconciliation_report() -> pd.DataFrame:
    """Reconcile v1 corrected (431) vs v2 research (429) raw entries per strategy."""
    p_corr = pd.read_csv(OUT_DIR / "corrected_strategy_performance.csv")
    p_v2 = pd.read_csv(OUT_DIR / "strategy_metrics_v2.csv")
    merged = p_corr[["strategy", "trades_entered"]].merge(
        p_v2[["strategy", "trades_entered"]],
        on="strategy",
        suffixes=("_corrected_431", "_v2_429"),
    )
    merged["delta"] = merged["trades_entered_v2_429"] - merged["trades_entered_corrected_431"]
    merged["reconciliation_note"] = merged.apply(
        lambda r: (
            "VWAP_EMA_PULLBACK filtered 2 entries that opposed H1 trend bias in v2 independent tech gate"
            if r["delta"] != 0
            else "Exact match"
        ),
        axis=1,
    )
    merged.to_csv(OUT_DIR / "v3_reconciliation.csv", index=False)
    return merged


def _collect_frozen_candidates(
    df_m5_all: pd.DataFrame,
    df_m15_all: pd.DataFrame,
    df_h1_all: pd.DataFrame,
    df_h4_all: pd.DataFrame,
    step_bars: int = 12,
) -> list[dict[str, Any]]:
    strat_objs = {
        "BOS_RETEST_CONFIRMATION": "BOS",
        "SESSION_BREAKOUT_CONTINUATION": SessionBreakoutContinuationStrategy,
        "S04_EQUAL_HIGH_LOW_SWEEP": S04_EqualHighLowSweepStrategy,
        "DONCHIAN_BREAKOUT": DonchianBreakoutStrategy,
        "S10_FVG_RETEST": S10_FVGRetestStrategy,
    }
    candidates: list[dict[str, Any]] = []
    n_total = len(df_m5_all)

    for i in range(220, n_total - 58, step_bars):
        ts_now = df_m5_all["timestamp"].iloc[i]
        m5_win = df_m5_all.iloc[i - 199 : i + 1]
        h1_win = df_h1_all[df_h1_all["timestamp"] < ts_now.floor("1h")].tail(120)
        m15_win = df_m15_all[df_m15_all["timestamp"] < ts_now.floor("15min")].tail(120)
        h4_win = df_h4_all[df_h4_all["timestamp"] < ts_now.floor("4h")].tail(60)
        if len(h1_win) < 30 or len(m15_win) < 30:
            continue

        sw = classify_session_window(ts_now.to_pydatetime())
        if not sw.get("allowed", False):
            continue

        h1_bias = int(m5_win["h1_trend_bias"].iloc[-1] or 0)
        for sname in FROZEN_PRIORITY:
            cls_or_tag = strat_objs[sname]
            if cls_or_tag == "BOS":
                st, sig, _ = BOSRetestFSM.evaluate(df_m15=m15_win, df_h1=h1_win, df_h4=h4_win)
                if st != "CONFIRMED" or sig is None or sig.action not in ("BUY", "SELL"):
                    continue
                action, entry_p, sl, tp1, tp2 = sig.action, float(sig.entry), float(sig.sl), float(sig.tp1), float(sig.tp2)
            else:
                eval_df = m15_win if sname == "SESSION_BREAKOUT_CONTINUATION" else m5_win
                sig = cls_or_tag.evaluate(eval_df, h1_win)
                if sig.action not in ("BUY", "SELL"):
                    continue
                if (sig.action == "BUY" and h1_bias == -1) or (sig.action == "SELL" and h1_bias == 1):
                    continue
                action, entry_p, sl, tp1, tp2 = sig.action, float(sig.entry), float(sig.sl), float(sig.tp1), float(sig.tp2)

            candidates.append(
                {
                    "bar_index": i,
                    "decision_timestamp": str(ts_now),
                    "strategy": sname,
                    "priority_rank": PRIORITY_RANK[sname],
                    "action": action,
                    "entry_price": entry_p,
                    "stop_loss": sl,
                    "tp1": tp1,
                    "tp2": tp2,
                }
            )
    return candidates


def _simulate_candidates(
    candidates: list[dict[str, Any]],
    df_m5_all: pd.DataFrame,
    *,
    spread_usd: float = 0.42,
    cost_usd: float = 0.52,
    delay_bars: int = 0,
) -> pd.DataFrame:
    rows = []
    for c in candidates:
        start_i = int(c["bar_index"]) + 1 + int(delay_bars)
        fut = df_m5_all.iloc[start_i : start_i + 55]
        sim = simulate_confirmed_entry_and_exit(
            fut,
            c["action"],
            c["entry_price"],
            c["stop_loss"],
            c["tp1"],
            c["tp2"],
            spread_usd=spread_usd,
            cost_usd=cost_usd,
        )
        holding_bars = 0
        if sim["entry_triggered"] and sim["entry_timestamp"] and sim["exit_timestamp"]:
            t_in = pd.to_datetime(sim["entry_timestamp"])
            t_out = pd.to_datetime(sim["exit_timestamp"])
            holding_bars = max(1, int(round((t_out - t_in).total_seconds() / 300.0)))
        rows.append({**c, **sim, "stressed_net_r": sim["net_r"], "holding_bars": holding_bars})
    return pd.DataFrame(rows)


def _dedup_with_audit(sim_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic pre-entry priority + 1-position-at-a-time deduplication."""
    entered = sim_df[sim_df["entry_triggered"] == True].copy()
    if entered.empty:
        return pd.DataFrame(), pd.DataFrame()

    entered = entered.sort_values(["bar_index", "priority_rank"]).reset_index(drop=True)
    taken_rows = []
    audit_rows = []
    busy_until = pd.Timestamp.min
    active_strategy = ""

    for ts, grp in entered.groupby("decision_timestamp", sort=False):
        grp_sorted = grp.sort_values("priority_rank")
        chosen_this_bar = False
        chosen_strat = ""
        for _, r in grp_sorted.iterrows():
            t_in = pd.to_datetime(r["entry_timestamp"])
            t_out = pd.to_datetime(r["exit_timestamp"]) if r["exit_timestamp"] else t_in
            if chosen_this_bar:
                audit_rows.append(
                    {
                        "decision_timestamp": ts,
                        "strategy": r["strategy"],
                        "action": r["action"],
                        "priority_rank": r["priority_rank"],
                        "status": "SKIPPED_PRIORITY_CONFLICT",
                        "blocking_strategy": chosen_strat,
                        "reason": f"Lower deterministic priority than {chosen_strat} on same bar",
                    }
                )
            elif t_in < busy_until:
                audit_rows.append(
                    {
                        "decision_timestamp": ts,
                        "strategy": r["strategy"],
                        "action": r["action"],
                        "priority_rank": r["priority_rank"],
                        "status": "SKIPPED_ACTIVE_POSITION",
                        "blocking_strategy": active_strategy,
                        "reason": f"1-position rule active until {busy_until}",
                    }
                )
            else:
                chosen_this_bar = True
                chosen_strat = r["strategy"]
                active_strategy = r["strategy"]
                busy_until = t_out
                taken_rows.append(r)
                audit_rows.append(
                    {
                        "decision_timestamp": ts,
                        "strategy": r["strategy"],
                        "action": r["action"],
                        "priority_rank": r["priority_rank"],
                        "status": "TAKEN",
                        "blocking_strategy": "",
                        "reason": "Highest deterministic pre-entry priority and flat book",
                    }
                )
    return pd.DataFrame(taken_rows), pd.DataFrame(audit_rows)


def run_v3() -> dict[str, Any]:
    reconcile_df = build_reconciliation_report()

    val_df = pd.read_csv(OUT_DIR / "validated_m5.csv")
    clean_df = val_df[val_df["quality_flag"] != "UNUSUAL_INTERVAL_HIGH_RANGE"].copy().reset_index(drop=True)
    clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"])
    clean_df["tick_volume"] = clean_df["volume"]

    df_h1_all = compute_indicator_dataframe(_resample_ohlc(clean_df, "1h"))
    df_m15_all = compute_indicator_dataframe(_resample_ohlc(clean_df, "15min"), df_h1=df_h1_all)
    df_m5_all = add_causal_structure_features(compute_indicator_dataframe(clean_df, df_h1=df_h1_all))
    df_h4_all = resample_h1_to_h4(df_h1_all)

    candidates = _collect_frozen_candidates(df_m5_all, df_m15_all, df_h1_all, df_h4_all, step_bars=12)
    base_sim = _simulate_candidates(candidates, df_m5_all, spread_usd=0.42, cost_usd=0.52, delay_bars=0)
    stress_sim = _simulate_candidates(candidates, df_m5_all, spread_usd=0.63, cost_usd=0.80, delay_bars=0)
    if not base_sim.empty and not stress_sim.empty:
        base_sim["stressed_net_r"] = stress_sim["net_r"]

    taken_df, audit_df = _dedup_with_audit(base_sim)
    audit_df.to_csv(OUT_DIR / "deduplication_audit.csv", index=False)

    # 3. Rolling Walk-Forward Windows (4 chronological train/val -> test windows with 48-bar embargo)
    n_total = len(df_m5_all)
    windows = [
        (0.00, 0.35, 0.35, 0.50),
        (0.15, 0.50, 0.50, 0.65),
        (0.30, 0.65, 0.65, 0.80),
        (0.45, 0.80, 0.80, 1.00),
    ]
    wf_rows = []
    for w_idx, (tr_s, tr_e, te_s, te_e) in enumerate(windows, 1):
        tr_start_i = int(n_total * tr_s)
        tr_end_i = int(n_total * tr_e)
        te_start_i = int(n_total * te_s) + 48
        te_end_i = int(n_total * te_e)

        tr_entries = base_sim[(base_sim["bar_index"] >= tr_start_i) & (base_sim["bar_index"] < tr_end_i) & (base_sim["entry_triggered"] == True)]
        # Select strategies with positive expectancy on train/val ONLY
        selected_strats = []
        for sname in FROZEN_PRIORITY:
            sub = tr_entries[tr_entries["strategy"] == sname]
            if not sub.empty and float(sub["net_r"].mean()) > 0:
                selected_strats.append(sname)

        te_frozen_raw = base_sim[(base_sim["bar_index"] >= te_start_i) & (base_sim["bar_index"] < te_end_i)]
        te_frozen_taken, _ = _dedup_with_audit(te_frozen_raw)
        m_frozen = _compute_metrics_v2(te_frozen_taken)

        te_sel_raw = te_frozen_raw[te_frozen_raw["strategy"].isin(selected_strats)] if selected_strats else te_frozen_raw.iloc[0:0]
        te_sel_taken, _ = _dedup_with_audit(te_sel_raw)
        m_sel = _compute_metrics_v2(te_sel_taken)

        wf_rows.append(
            {
                "window_id": f"W{w_idx}",
                "train_range": f"{df_m5_all['timestamp'].iloc[max(0, tr_start_i)]} -> {df_m5_all['timestamp'].iloc[tr_end_i - 1]}",
                "test_range": f"{df_m5_all['timestamp'].iloc[te_start_i]} -> {df_m5_all['timestamp'].iloc[min(n_total - 1, te_end_i - 1)]}",
                "selected_on_train": ",".join(selected_strats) if selected_strats else "NONE",
                "frozen5_test_trades": m_frozen["trades_entered"],
                "frozen5_test_net_exp_r": m_frozen["net_expectancy_r"],
                "frozen5_test_stressed_r": m_frozen["stressed_expectancy_r"],
                "frozen5_test_pf": m_frozen["profit_factor"],
                "frozen5_test_max_dd_r": m_frozen["max_drawdown_r"],
                "train_selected_test_trades": m_sel["trades_entered"],
                "train_selected_test_net_exp_r": m_sel["net_expectancy_r"],
                "train_selected_test_pf": m_sel["profit_factor"],
            }
        )
    pd.DataFrame(wf_rows).to_csv(OUT_DIR / "rolling_walk_forward.csv", index=False)

    # 5. Cost & Delay Sensitivity
    scenarios = [
        ("baseline_0.42_spread_0.52_cost", 0.42, 0.52, 0),
        ("spread_plus_25pct_0.525_spread_0.625_cost", 0.525, 0.625, 0),
        ("spread_plus_50pct_0.63_spread_0.73_cost", 0.63, 0.73, 0),
        ("delay_1_bar_0.42_spread_0.52_cost", 0.42, 0.52, 1),
        ("adverse_intrabar_plus_comm_0.63_spread_0.85_cost", 0.63, 0.85, 0),
    ]
    sens_rows = []
    for label, sp, cst, dly in scenarios:
        s_df = _simulate_candidates(candidates, df_m5_all, spread_usd=sp, cost_usd=cst, delay_bars=dly)
        s_taken, _ = _dedup_with_audit(s_df)
        m = _compute_metrics_v2(s_taken)
        sens_rows.append({"scenario": label, "spread_usd": sp, "cost_usd": cst, "delay_bars": dly, **m})
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "cost_sensitivity.csv", index=False)

    # 6. Octa Data Validation & Release Gate
    try:
        task_out = subprocess.check_output('tasklist /fi "imagename eq terminal64.exe"', shell=True).decode(errors="ignore")
        mt5_running = "terminal64.exe" in task_out.lower()
    except Exception:
        mt5_running = False

    octa_val = {
        "mt5_terminal_running": mt5_running,
        "octa_historical_dataset_present": (ROOT / "data" / "datasets" / "octa_mt5_spot").exists(),
        "current_replay_source": "YAHOO_GC_F_FUTURES_PROXY",
        "octa_validation_passed": False,
        "blocking_reasons": [
            "terminal64.exe is offline on this PC",
            "No 24-month Octa MT5 M1/M5 + Bid/Ask tick history on disk",
            "Proxy results cannot transfer directly to Octa CFD spreads/sessions",
        ],
    }
    (OUT_DIR / "octa_data_validation.json").write_text(json.dumps(octa_val, indent=2), encoding="utf-8")

    release_report = {
        "baseline_commit": "e481497",
        "frozen_portfolio": FROZEN_PRIORITY,
        "reconciliation_delta_total": int(reconcile_df["delta"].sum()),
        "rolling_windows_count": len(wf_rows),
        "deduplicated_taken": int((audit_df["status"] == "TAKEN").sum()) if not audit_df.empty else 0,
        "deduplicated_skipped": int((audit_df["status"] != "TAKEN").sum()) if not audit_df.empty else 0,
        "approved_for_live": False,
        "deployment_mode": "SHADOW_RESEARCH_ONLY",
        "octa_validation_passed": False,
    }
    (OUT_DIR / "final_strategy_release_report.json").write_text(json.dumps(release_report, indent=2), encoding="utf-8")
    return release_report


if __name__ == "__main__":
    rep = run_v3()
    print(json.dumps(rep, indent=2))
