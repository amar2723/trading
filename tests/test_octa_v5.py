from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.mt5_gateway import is_approved_octa_server, verify_octa_broker_identity
from src.realtime.mt5_executor import MT5Executor


def test_broker_identity_rejects_metaquotes_and_unverified_servers():
    assert is_approved_octa_server("MetaQuotes-Demo", "MetaQuotes Ltd.") is False
    assert is_approved_octa_server("FakeOcta-Unofficial", "Fake Co") is False
    assert is_approved_octa_server("OctaFX-Real", "Octa Markets Incorporated") is True

    class MetaQuotesMT5:
        @staticmethod
        def account_info():
            return SimpleNamespace(server="MetaQuotes-Demo", company="MetaQuotes Ltd.", currency="USD", equity=100000.0, login=115801325)

    with pytest.raises(RuntimeError, match="MetaQuotes demo detected"):
        verify_octa_broker_identity(MetaQuotesMT5, strict=True)

    class UnverifiedMT5:
        @staticmethod
        def account_info():
            return SimpleNamespace(server="Unknown-Server", company="Unknown Broker", currency="USD", equity=5000.0, login=999999)

    with pytest.raises(RuntimeError, match="Broker identity not verified"):
        verify_octa_broker_identity(UnverifiedMT5, strict=True)

    class ApprovedOctaMT5:
        @staticmethod
        def account_info():
            return SimpleNamespace(server="OctaFX-Real", company="Octa Markets Incorporated", currency="USD", equity=5000.0, login=322009396)

    res = verify_octa_broker_identity(ApprovedOctaMT5, strict=True)
    assert res["verified"] is True
    assert res["server"] == "OctaFX-Real"


def test_v5_alerts_only_and_blocked_metaquotes_report():
    ex = MT5Executor()
    with pytest.raises(RuntimeError, match="ALERTS_ONLY_MODE"):
        ex.execute_market_order("XAUUSD", "BUY", 0.01, sl=3760.0, tp=3790.0)

    rel_path = Path("data/datasets/audited_m5/octa_v5_release_report.json")
    assert rel_path.exists()
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    assert rel["approved_for_live"] is False
    assert rel["deployment_mode"] == "SHADOW_RESEARCH_ONLY"
    assert rel["orders_disabled"] is True
