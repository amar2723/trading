from __future__ import annotations

import pandas as pd
import pytest

from scripts.run_strategy_research_v2 import _compute_metrics_v2


def test_metrics_v2_undefined_pf_on_zero_gross_loss_and_time_exits():
    df = pd.DataFrame(
        [
            {"outcome": "TIME_EXIT_AFTER_ENTRY", "net_r": 0.30, "stressed_net_r": 0.25, "mae_r": 0.2, "mfe_r": 0.6, "holding_bars": 48},
            {"outcome": "TIME_EXIT_AFTER_ENTRY", "net_r": 0.15, "stressed_net_r": 0.10, "mae_r": 0.3, "mfe_r": 0.4, "holding_bars": 48},
        ]
    )
    m = _compute_metrics_v2(df)
    assert m["profit_factor"] == "UNDEFINED_ZERO_GROSS_LOSS"
    assert m["positive_time_exits"] == 2
    assert m["negative_time_exits"] == 0
    assert m["gross_loss_r"] == 0.0
    assert m["gross_profit_r"] == pytest.approx(0.45)

    df_mix = pd.DataFrame(
        [
            {"outcome": "TIME_EXIT_AFTER_ENTRY", "net_r": 0.40, "stressed_net_r": 0.35, "mae_r": 0.2, "mfe_r": 0.6, "holding_bars": 48},
            {"outcome": "TIME_EXIT_AFTER_ENTRY", "net_r": -0.20, "stressed_net_r": -0.25, "mae_r": 0.5, "mfe_r": 0.1, "holding_bars": 48},
        ]
    )
    m2 = _compute_metrics_v2(df_mix)
    assert m2["positive_time_exits"] == 1
    assert m2["negative_time_exits"] == 1
    assert m2["profit_factor"] == pytest.approx(2.0)


def test_v2_deliverables_exist_and_reconcile():
    base = "data/datasets/audited_m5"
    funnel = pd.read_csv(f"{base}/strategy_funnel_v2.csv")
    metrics = pd.read_csv(f"{base}/strategy_metrics_v2.csv")
    te = pd.read_csv(f"{base}/time_exit_breakdown.csv")
    wf = pd.read_csv(f"{base}/walk_forward_report.csv")

    assert len(funnel) == 13
    assert len(metrics) == 13
    assert len(te) == 13
    assert len(wf) == 39  # 13 strategies x 3 splits (train, validation, test)

    # Verify entries_triggered in funnel == trades_entered in metrics
    merged = funnel.merge(metrics, on="strategy")
    assert (merged["entries_triggered"] == merged["trades_entered"]).all()
    # Verify TP1 + TP2 + SL + pos_te + neg_te == trades_entered
    outcome_sum = (
        merged["tp1_outcomes"]
        + merged["tp2_outcomes"]
        + merged["sl_outcomes"]
        + merged["positive_time_exits"]
        + merged["negative_time_exits"]
    )
    assert (outcome_sum == merged["trades_entered"]).all()


def test_v3_deliverables_reconcile_and_stay_shadow_only():
    import json
    base = "data/datasets/audited_m5"
    rec = pd.read_csv(f"{base}/v3_reconciliation.csv")
    rwf = pd.read_csv(f"{base}/rolling_walk_forward.csv")
    dedup = pd.read_csv(f"{base}/deduplication_audit.csv")
    sens = pd.read_csv(f"{base}/cost_sensitivity.csv")
    octa = json.loads(open(f"{base}/octa_data_validation.json", encoding="utf-8").read())
    rel = json.loads(open(f"{base}/final_strategy_release_report.json", encoding="utf-8").read())

    assert int(rec["delta"].sum()) == -2
    assert len(rwf) == 4
    assert len(sens) == 5
    assert int((dedup["status"] == "TAKEN").sum()) == 62
    assert octa["octa_validation_passed"] is False
    assert rel["approved_for_live"] is False
    assert rel["deployment_mode"] == "SHADOW_RESEARCH_ONLY"
