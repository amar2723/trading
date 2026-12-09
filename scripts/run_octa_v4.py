from __future__ import annotations

"""
XAUUSD V4 — Genuine Octa MT5 Audit, Collector & Frozen Strategy Validation.

Maintains SHADOW_RESEARCH_ONLY (never calls `mt5.order_send()`).
1. Audits live Octa MT5 terminal (symbol, server, currency, equity, digits,
   point, tick size/value, contract size, volume min/max/step, server UTC offset,
   M1/M5 coverage, Bid/Ask ticks) -> `octa_broker_audit.json`.
2. If Octa MT5 is connected & returns sufficient history, runs the frozen 5
   strategies (`BOS_RETEST_CONFIRMATION`, `SESSION_BREAKOUT_CONTINUATION`,
   `S04_EQUAL_HIGH_LOW_SWEEP`, `DONCHIAN_BREAKOUT`, `S10_FVG_RETEST`) on genuine
   Octa data and outputs `octa_data_quality_report.json`, `octa_trade_replay.csv`,
   `octa_strategy_metrics.csv`, `octa_cost_sensitivity.csv`,
   `octa_walk_forward_report.csv`, and `v3_vs_octa_comparison.csv`.
3. If Octa MT5 is offline, fails closed cleanly and records exact blocker status
   without fabricating Octa metrics.
4. Also produces `v3_62_vs_42_reconciliation.csv` and fixed cost-only
   sensitivity (constant entry count) on the V3 baseline.
"""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_audited_dataset import OUT_DIR
from scripts.run_research_v3 import (
    FROZEN_PRIORITY,
    _collect_frozen_candidates,
    _dedup_with_audit,
    _simulate_candidates,
)
from scripts.run_strategy_research_v2 import _compute_metrics_v2
from scripts.prepare_audited_dataset import _resample_ohlc, add_causal_structure_features
from src.feature_pipeline import compute_indicator_dataframe
from src.mt5_gateway import compute_server_utc_offset, discover_xauusd_symbol, get_mt5_account_and_symbol_spec
from src.strategies.bos_retest_fsm import resample_h1_to_h4

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


def audit_octa_mt5_terminal() -> dict[str, Any]:
    """Phase 1: Audit live Octa MT5 terminal, account, symbol specs, and M1/M5 coverage."""
    try:
        task_out = subprocess.check_output('tasklist /fi "imagename eq terminal64.exe"', shell=True).decode(errors="ignore")
        proc_running = "terminal64.exe" in task_out.lower()
    except Exception:
        proc_running = False

    if mt5 is None or not proc_running:
        return {
            "status": "MT5_OFFLINE_WAITING_FOR_TERMINAL",
            "terminal_process_running": proc_running,
            "mt5_package_available": mt5 is not None,
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            "message": "Open and log into Octa MT5 (terminal64.exe) on this Windows PC, then re-run scripts/run_octa_v4.py.",
        }

    if not mt5.initialize(timeout=5000):
        return {
            "status": "MT5_INIT_FAILED",
            "terminal_process_running": proc_running,
            "last_error": str(mt5.last_error()),
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    try:
        term = mt5.terminal_info()
        acct = mt5.account_info()
        sym = discover_xauusd_symbol(mt5, "XAUUSD")
        spec = get_mt5_account_and_symbol_spec(mt5, sym, strict_currency=False)
        tick = mt5.symbol_info_tick(sym)
        offset_sec = compute_server_utc_offset(mt5, sym, datetime.now(timezone.utc).timestamp())
        m1_rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 1, 50000)
        m5_rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 1, 50000)

        return {
            "status": "OK",
            "orders_disabled": True,
            "terminal_process_running": True,
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            "broker_server": getattr(acct, "server", "") if acct else "",
            "account_login_masked": f"***{str(getattr(acct, 'login', ''))[-4:]}" if acct else "",
            "account_currency": spec.account_currency if spec else "",
            "account_equity": spec.account_equity if spec else 0.0,
            "symbol": sym,
            "digits": spec.digits if spec else None,
            "point": spec.point if spec else None,
            "trade_tick_size": spec.trade_tick_size if spec else None,
            "trade_tick_value": spec.trade_tick_value if spec else None,
            "trade_contract_size": spec.trade_contract_size if spec else None,
            "volume_min": spec.volume_min if spec else None,
            "volume_max": spec.volume_max if spec else None,
            "volume_step": spec.volume_step if spec else None,
            "server_utc_offset_hours": round(offset_sec / 3600.0, 2),
            "current_bid": float(tick.bid) if tick else None,
            "current_ask": float(tick.ask) if tick else None,
            "tick_age_seconds": round(max(0.0, datetime.now(timezone.utc).timestamp() - (float(tick.time) - offset_sec)), 1) if tick else None,
            "m1_bars_available": int(len(m1_rates)) if m1_rates is not None else 0,
            "m5_bars_available": int(len(m5_rates)) if m5_rates is not None else 0,
            "terminal_connected": bool(getattr(term, "connected", False)) if term else False,
        }
    finally:
        mt5.shutdown()


def reconcile_v3_62_vs_42_and_cost_only_sensitivity() -> dict[str, Any]:
    """
    Reconcile V3 62 total deduplicated trades vs 42 test-window trades, and
    compute cost-only sensitivity with fixed entry activation (constant trade count).
    """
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
    taken_df, _ = _dedup_with_audit(base_sim)

    n_total = len(df_m5_all)
    w1_test_start = int(n_total * 0.35) + 48
    pre_w1 = taken_df[taken_df["bar_index"] < w1_test_start]
    in_w1_w4 = taken_df[taken_df["bar_index"] >= w1_test_start]

    rec_rows = [
        {"segment": "Pre-W1 Training Period (bar_index < 0.35 + 48)", "trades": int(len(pre_w1)), "total_net_r": round(float(pre_w1["net_r"].sum()), 3)},
        {"segment": "W1-W4 Rolling Test Windows (unique bar_index >= 0.35 + 48)", "trades": int(len(in_w1_w4)), "total_net_r": round(float(in_w1_w4["net_r"].sum()), 3)},
        {"segment": "Total Deduplicated V3 Portfolio", "trades": int(len(taken_df)), "total_net_r": round(float(taken_df["net_r"].sum()), 3)},
    ]
    pd.DataFrame(rec_rows).to_csv(OUT_DIR / "v3_62_vs_42_reconciliation.csv", index=False)

    # Constant-count cost-only sensitivity (freeze entry_triggered from baseline, vary only cost drag)
    sens_rows = []
    for label, cost_usd in (
        ("baseline_cost_0.52", 0.52),
        ("spread_plus_25pct_cost_0.625", 0.625),
        ("spread_plus_50pct_cost_0.73", 0.73),
        ("adverse_plus_comm_cost_0.85", 0.85),
    ):
        adj = taken_df.copy()
        risk_d = (adj["entry_price"] - adj["stop_loss"]).abs()
        delta_r = (cost_usd - 0.52) / risk_d
        adj["net_r"] = (adj["net_r"].astype(float) - delta_r).round(4)
        adj["stressed_net_r"] = adj["net_r"]
        m = _compute_metrics_v2(adj)
        sens_rows.append({"scenario": label, "cost_usd": cost_usd, **m})
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "v3_cost_only_sensitivity_fixed_count.csv", index=False)

    return {"reconciliation": rec_rows, "cost_only_sensitivity": sens_rows}


def run_v4() -> dict[str, Any]:
    broker_audit = audit_octa_mt5_terminal()
    (OUT_DIR / "octa_broker_audit.json").write_text(json.dumps(broker_audit, indent=2, default=str), encoding="utf-8")

    v3_fixes = reconcile_v3_62_vs_42_and_cost_only_sensitivity()

    if broker_audit.get("status") != "OK":
        dq = {
            "status": broker_audit.get("status"),
            "octa_data_available": False,
            "note": "Octa MT5 terminal is offline on this PC; Phase 2-5 Octa replay deferred until terminal64.exe is connected.",
        }
        (OUT_DIR / "octa_data_quality_report.json").write_text(json.dumps(dq, indent=2), encoding="utf-8")
        return {"broker_audit": broker_audit, "v3_fixes": v3_fixes}

    # If live MT5 terminal IS connected, collect closed M5 bars and run frozen 5-strategy replay
    if mt5 is not None and mt5.initialize(timeout=5000):
        try:
            sym = broker_audit["symbol"]
            offset_sec = int(round(broker_audit["server_utc_offset_hours"] * 3600))
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 1, 50000)
        finally:
            mt5.shutdown()
        if rates is not None and len(rates) >= 500:
            raw = pd.DataFrame(rates)
            raw["timestamp"] = pd.to_datetime(raw["time"] - offset_sec, unit="s", utc=True).dt.tz_localize(None)
            raw["volume"] = raw["tick_volume"]
            df_h1 = compute_indicator_dataframe(_resample_ohlc(raw, "1h"))
            df_m15 = compute_indicator_dataframe(_resample_ohlc(raw, "15min"), df_h1=df_h1)
            df_m5 = add_causal_structure_features(compute_indicator_dataframe(raw, df_h1=df_h1))
            df_h4 = resample_h1_to_h4(df_h1)

            cands = _collect_frozen_candidates(df_m5, df_m15, df_h1, df_h4, step_bars=12)
            spread_usd = max(0.20, float((broker_audit["current_ask"] or 0.0) - (broker_audit["current_bid"] or 0.0)))
            base_cost = spread_usd + 0.10
            sim = _simulate_candidates(cands, df_m5, spread_usd=spread_usd, cost_usd=base_cost)
            taken, _ = _dedup_with_audit(sim)
            taken.to_csv(OUT_DIR / "octa_trade_replay.csv", index=False)
            m = _compute_metrics_v2(taken)
            pd.DataFrame([{"portfolio": "OCTA_FROZEN_5", **m}]).to_csv(OUT_DIR / "octa_strategy_metrics.csv", index=False)

            # Constant-count cost sensitivity on Octa entries (entry activation frozen)
            octa_sens = []
            for label, cst in (
                ("octa_baseline", base_cost),
                ("octa_spread_plus_25pct", spread_usd * 1.25 + 0.10),
                ("octa_spread_plus_50pct", spread_usd * 1.50 + 0.10),
                ("octa_adverse_plus_comm", spread_usd * 1.50 + 0.22),
            ):
                if taken.empty:
                    octa_sens.append({"scenario": label, "cost_usd": round(cst, 3), **_compute_metrics_v2(taken)})
                    continue
                adj = taken.copy()
                risk_d = (adj["entry_price"] - adj["stop_loss"]).abs()
                adj["net_r"] = (adj["net_r"].astype(float) - ((cst - base_cost) / risk_d)).round(4)
                adj["stressed_net_r"] = adj["net_r"]
                octa_sens.append({"scenario": label, "cost_usd": round(cst, 3), **_compute_metrics_v2(adj)})
            pd.DataFrame(octa_sens).to_csv(OUT_DIR / "octa_cost_sensitivity.csv", index=False)

            # Octa 2-half chronological walk-forward check
            mid_i = len(df_m5) // 2
            wf_octa = []
            for lbl, sub in (("OCTA_H1", taken[taken["bar_index"] < mid_i]), ("OCTA_H2", taken[taken["bar_index"] >= mid_i + 48])):
                wf_octa.append({"window_id": lbl, **_compute_metrics_v2(sub)})
            pd.DataFrame(wf_octa).to_csv(OUT_DIR / "octa_walk_forward_report.csv", index=False)

            # V3 vs Octa comparison
            v3_base = v3_fixes["cost_only_sensitivity"][0]
            pd.DataFrame([
                {"source": "V3_YAHOO_GC_F_PROXY", "trades": v3_base["trades_entered"], "net_expectancy_r": v3_base["net_expectancy_r"], "profit_factor": v3_base["profit_factor"], "max_drawdown_r": v3_base["max_drawdown_r"]},
                {"source": "V4_OCTA_MT5_SPOT", "trades": m["trades_entered"], "net_expectancy_r": m["net_expectancy_r"], "profit_factor": m["profit_factor"], "max_drawdown_r": m["max_drawdown_r"]},
            ]).to_csv(OUT_DIR / "v3_vs_octa_comparison.csv", index=False)

            gaps = int((raw["timestamp"].diff() > pd.Timedelta(minutes=5)).sum())
            (OUT_DIR / "octa_data_quality_report.json").write_text(
                json.dumps({
                    "status": "OK",
                    "orders_disabled": True,
                    "octa_m5_bars": len(raw),
                    "first_timestamp_utc": str(raw["timestamp"].iloc[0]),
                    "last_timestamp_utc": str(raw["timestamp"].iloc[-1]),
                    "gaps_over_5min": gaps,
                    "server_utc_offset_hours": broker_audit["server_utc_offset_hours"],
                    "replay_metrics": m,
                }, indent=2),
                encoding="utf-8",
            )

    return {"broker_audit": broker_audit, "v3_fixes": v3_fixes}


if __name__ == "__main__":
    res = run_v4()
    print(json.dumps(res, indent=2, default=str))
