from __future__ import annotations

"""
XAUUSD V5 — Actual Octa Broker Verification & Frozen Strategy Validation.

Maintains SHADOW_RESEARCH_ONLY (zero `mt5.order_send()` calls).
Strictly rejects MetaQuotes-Demo and any unverified broker server without
substituting proxy/demo data.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_audited_dataset import OUT_DIR, _resample_ohlc, add_causal_structure_features
from scripts.run_research_v3 import (
    FROZEN_PRIORITY,
    _collect_frozen_candidates,
    _dedup_with_audit,
    _simulate_candidates,
)
from scripts.run_strategy_research_v2 import _compute_metrics_v2
from src.feature_pipeline import compute_indicator_dataframe
from src.mt5_gateway import (
    compute_server_utc_offset,
    discover_xauusd_symbol,
    get_mt5_account_and_symbol_spec,
    verify_octa_broker_identity,
)
from src.strategies.bos_retest_fsm import resample_h1_to_h4

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None


def run_v5() -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    if mt5 is None or not mt5.initialize(timeout=5000):
        identity = {
            "verified": False,
            "orders_disabled": True,
            "reason": "MT5 terminal unavailable or initialize() failed",
            "checked_at_utc": now_iso,
        }
        (OUT_DIR / "octa_identity_verification.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
        rel = {
            "status": "BLOCKED_MT5_UNAVAILABLE",
            "approved_for_live": False,
            "deployment_mode": "SHADOW_RESEARCH_ONLY",
            "orders_disabled": True,
            "identity": identity,
        }
        (OUT_DIR / "octa_v5_release_report.json").write_text(json.dumps(rel, indent=2), encoding="utf-8")
        return rel

    try:
        identity = verify_octa_broker_identity(mt5, strict=False)
        identity["orders_disabled"] = True
        identity["checked_at_utc"] = now_iso
        (OUT_DIR / "octa_identity_verification.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")

        if not identity.get("verified", False):
            rel = {
                "status": "BLOCKED_WRONG_OR_UNVERIFIED_BROKER",
                "approved_for_live": False,
                "deployment_mode": "SHADOW_RESEARCH_ONLY",
                "orders_disabled": True,
                "identity": identity,
                "message": "Refusing to run Octa V5 validation on non-Octa broker. Log MT5 into your Octa account and re-run.",
            }
            (OUT_DIR / "octa_v5_release_report.json").write_text(json.dumps(rel, indent=2), encoding="utf-8")
            return rel

        sym = discover_xauusd_symbol(mt5, "XAUUSD")
        s_info = mt5.symbol_info(sym)
        spec = get_mt5_account_and_symbol_spec(mt5, sym, strict_currency=False)
        tick = mt5.symbol_info_tick(sym)
        offset_sec = compute_server_utc_offset(mt5, sym, datetime.now(timezone.utc).timestamp())
        spread_usd = round(float(tick.ask - tick.bid), 4) if (tick and tick.ask > tick.bid) else 0.0
        tick_age = round(max(0.0, datetime.now(timezone.utc).timestamp() - (float(tick.time) - offset_sec)), 1) if tick else None

        contract_audit = {
            "orders_disabled": True,
            "symbol": sym,
            "digits": spec.digits if spec else None,
            "point": spec.point if spec else None,
            "trade_tick_size": spec.trade_tick_size if spec else None,
            "trade_tick_value": spec.trade_tick_value if spec else None,
            "trade_contract_size": spec.trade_contract_size if spec else None,
            "volume_min": spec.volume_min if spec else None,
            "volume_max": spec.volume_max if spec else None,
            "volume_step": spec.volume_step if spec else None,
            "trade_stops_level": int(getattr(s_info, "trade_stops_level", 0) or 0) if s_info else None,
            "current_bid": float(tick.bid) if tick else None,
            "current_ask": float(tick.ask) if tick else None,
            "spread_usd": spread_usd,
            "tick_age_seconds": tick_age,
            "server_utc_offset_hours": round(offset_sec / 3600.0, 2),
        }
        (OUT_DIR / "octa_contract_audit.json").write_text(json.dumps(contract_audit, indent=2), encoding="utf-8")

        m1_rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 1, 50000)
        m5_rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 1, 50000)
        utc_to = datetime.now(timezone.utc) + timedelta(seconds=offset_sec)
        utc_from = utc_to - timedelta(days=7)
        ticks = mt5.copy_ticks_range(sym, utc_from, utc_to, mt5.COPY_TICKS_ALL)

        def _rates_summary(rates: Any, mins: int) -> dict[str, Any]:
            if rates is None or len(rates) == 0:
                return {"bars": 0}
            df_r = pd.DataFrame(rates)
            df_r["ts"] = pd.to_datetime(df_r["time"] - offset_sec, unit="s", utc=True).dt.tz_localize(None)
            gaps = int((df_r["ts"].diff() > pd.Timedelta(minutes=mins)).sum())
            return {
                "bars": int(len(df_r)),
                "first_utc": str(df_r["ts"].iloc[0]),
                "last_utc": str(df_r["ts"].iloc[-1]),
                "gaps_over_bar_interval": gaps,
            }

        hist_report = {
            "source": f"OCTA_MT5_{identity['server']}",
            "server_utc_offset_hours": round(offset_sec / 3600.0, 2),
            "m1": _rates_summary(m1_rates, 1),
            "m5": _rates_summary(m5_rates, 5),
        }
        (OUT_DIR / "octa_m1_m5_history_report.json").write_text(json.dumps(hist_report, indent=2), encoding="utf-8")

        tick_count = int(len(ticks)) if ticks is not None else 0
        tick_report = {
            "source": f"OCTA_MT5_{identity['server']}",
            "window_days": 7,
            "ticks_collected": tick_count,
            "valid_bid_ask_present": bool(tick_count > 0),
        }
        (OUT_DIR / "octa_tick_quality_report.json").write_text(json.dumps(tick_report, indent=2), encoding="utf-8")

        if m5_rates is None or len(m5_rates) < 500:
            rel = {
                "status": "BLOCKED_INSUFFICIENT_OCTA_M5_HISTORY",
                "approved_for_live": False,
                "deployment_mode": "SHADOW_RESEARCH_ONLY",
                "orders_disabled": True,
                "identity": identity,
                "history": hist_report,
            }
            (OUT_DIR / "octa_v5_release_report.json").write_text(json.dumps(rel, indent=2), encoding="utf-8")
            return rel

        raw = pd.DataFrame(m5_rates)
        raw["timestamp"] = pd.to_datetime(raw["time"] - offset_sec, unit="s", utc=True).dt.tz_localize(None)
        raw["volume"] = raw["tick_volume"]
        df_h1 = compute_indicator_dataframe(_resample_ohlc(raw, "1h"))
        df_m15 = compute_indicator_dataframe(_resample_ohlc(raw, "15min"), df_h1=df_h1)
        df_m5 = add_causal_structure_features(compute_indicator_dataframe(raw, df_h1=df_h1))
        df_h4 = resample_h1_to_h4(df_h1)

        cands = _collect_frozen_candidates(df_m5, df_m15, df_h1, df_h4, step_bars=12)
        eff_spread = max(0.20, spread_usd)
        sim = _simulate_candidates(cands, df_m5, spread_usd=eff_spread, cost_usd=eff_spread + 0.10)
        taken, _ = _dedup_with_audit(sim)

        # Individual + Portfolio metrics
        strat_rows = []
        for sname in FROZEN_PRIORITY:
            sub = sim[(sim["strategy"] == sname) & (sim["entry_triggered"] == True)]
            strat_rows.append({"strategy": sname, **_compute_metrics_v2(sub)})
        strat_rows.append({"strategy": "PORTFOLIO_DEDUP_5", **_compute_metrics_v2(taken)})
        pd.DataFrame(strat_rows).to_csv(OUT_DIR / "octa_v5_strategy_metrics.csv", index=False)

        mid_i = len(df_m5) // 2
        wf_rows = [
            {"window_id": "OCTA_V5_H1", **_compute_metrics_v2(taken[taken["bar_index"] < mid_i])},
            {"window_id": "OCTA_V5_H2", **_compute_metrics_v2(taken[taken["bar_index"] >= mid_i + 48])},
        ]
        pd.DataFrame(wf_rows).to_csv(OUT_DIR / "octa_v5_walk_forward.csv", index=False)

        port_m = _compute_metrics_v2(taken)
        rel = {
            "status": "OCTA_SHADOW_REPLAY_COMPLETE",
            "approved_for_live": False,
            "deployment_mode": "SHADOW_RESEARCH_ONLY",
            "orders_disabled": True,
            "identity": identity,
            "portfolio_metrics": port_m,
        }
        (OUT_DIR / "octa_v5_release_report.json").write_text(json.dumps(rel, indent=2), encoding="utf-8")
        return rel
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    print(json.dumps(run_v5(), indent=2))
