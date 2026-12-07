from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Import at module top level so load_dotenv(ROOT / ".env") runs once before monkeypatch.delenv
import scripts.autonomous_live_trader as alt
import scripts.benchmark_three_families as btf
import scripts.telegram_control_bot as tcb
from src import live_data


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# F6: M15 Resampling Completeness
# ---------------------------------------------------------------------------


def _make_m5_df(timestamps, base_price: float = 2650.0, include_volume: bool = True) -> pd.DataFrame:
    n = len(timestamps)
    data = {
        "timestamp": timestamps,
        "open": [base_price + i * 0.5 for i in range(n)],
        "high": [base_price + i * 0.5 + 1.2 for i in range(n)],
        "low": [base_price + i * 0.5 - 0.8 for i in range(n)],
        "close": [base_price + i * 0.5 + 0.3 for i in range(n)],
    }
    if include_volume:
        data["tick_volume"] = [100.0 + i for i in range(n)]
        data["volume"] = [100.0 + i for i in range(n)]
    return pd.DataFrame(data)


@pytest.mark.parametrize("resampler_fn", [alt.resample_m5_to_m15, btf._resample_m5_to_m15])
def test_m15_resampling_drops_incomplete_buckets_start_middle_end(resampler_fn):
    # Bucket 08:00: 2 bars (incomplete -> drop)
    # Bucket 08:15: 3 bars (complete -> keep)
    # Bucket 08:30: 1 bar  (incomplete -> drop)
    # Bucket 08:45: 3 bars (complete -> keep)
    # Bucket 09:00: 2 bars (incomplete -> drop)
    ts = pd.to_datetime([
        "2026-12-01 08:05:00",
        "2026-12-01 08:10:00",
        "2026-12-01 08:15:00",
        "2026-12-01 08:20:00",
        "2026-12-01 08:25:00",
        "2026-12-01 08:35:00",
        "2026-12-01 08:45:00",
        "2026-12-01 08:50:00",
        "2026-12-01 08:55:00",
        "2026-12-01 09:00:00",
        "2026-12-01 09:05:00",
    ])
    df_m5 = _make_m5_df(ts)
    df_m15 = resampler_fn(df_m5)

    assert len(df_m15) == 2
    assert list(df_m15["timestamp"]) == [
        pd.Timestamp("2026-12-01 08:15:00"),
        pd.Timestamp("2026-12-01 08:45:00"),
    ]
    # Verify exact OHLCV aggregation for 08:15 bucket (indices 2, 3, 4)
    assert df_m15["open"].iloc[0] == pytest.approx(df_m5["open"].iloc[2])
    assert df_m15["high"].iloc[0] == pytest.approx(df_m5["high"].iloc[2:5].max())
    assert df_m15["low"].iloc[0] == pytest.approx(df_m5["low"].iloc[2:5].min())
    assert df_m15["close"].iloc[0] == pytest.approx(df_m5["close"].iloc[4])
    assert df_m15["tick_volume"].iloc[0] == pytest.approx(df_m5["tick_volume"].iloc[2:5].sum())


@pytest.mark.parametrize("resampler_fn", [alt.resample_m5_to_m15, btf._resample_m5_to_m15])
@pytest.mark.parametrize("nan_col", ["open", "high", "low", "close"])
def test_m15_resampling_drops_bucket_with_nan_ohlc(resampler_fn, nan_col):
    ts = pd.date_range("2026-12-01 08:00:00", periods=6, freq="5min")
    df_m5 = _make_m5_df(ts)
    df_m5.loc[1, nan_col] = np.nan

    df_m15 = resampler_fn(df_m5)
    assert len(df_m15) == 1
    assert df_m15["timestamp"].iloc[0] == pd.Timestamp("2026-12-01 08:15:00")


@pytest.mark.parametrize("resampler_fn", [alt.resample_m5_to_m15, btf._resample_m5_to_m15])
def test_m15_resampling_deduplicates_timestamps_before_counting(resampler_fn):
    # 3 rows in 08:00 bucket, but 08:00 appears twice -> only 2 distinct M5 bars -> must drop
    ts = pd.to_datetime([
        "2026-12-01 08:00:00",
        "2026-12-01 08:00:00",
        "2026-12-01 08:05:00",
        "2026-12-01 08:15:00",
        "2026-12-01 08:20:00",
        "2026-12-01 08:25:00",
    ])
    df_m5 = _make_m5_df(ts)
    df_m15 = resampler_fn(df_m5)

    assert len(df_m15) == 1
    assert df_m15["timestamp"].iloc[0] == pd.Timestamp("2026-12-01 08:15:00")


@pytest.mark.parametrize("resampler_fn", [alt.resample_m5_to_m15, btf._resample_m5_to_m15])
def test_m15_resampling_handles_missing_volume_empty_none_and_unsorted(resampler_fn):
    assert resampler_fn(None).empty
    assert resampler_fn(pd.DataFrame()).empty
    assert resampler_fn(pd.DataFrame({"open": [1.0], "close": [1.0]})).empty

    # Unsorted rows without volume columns
    ts = pd.to_datetime([
        "2026-12-01 08:10:00",
        "2026-12-01 08:00:00",
        "2026-12-01 08:05:00",
    ])
    df_m5 = pd.DataFrame({
        "timestamp": ts,
        "open": [2652.0, 2650.0, 2651.0],
        "high": [2655.0, 2653.0, 2654.0],
        "low": [2649.0, 2648.0, 2650.0],
        "close": [2654.0, 2651.0, 2652.0],
    })
    df_m15 = resampler_fn(df_m5)
    assert len(df_m15) == 1
    assert df_m15["open"].iloc[0] == pytest.approx(2650.0)   # 08:00 open
    assert df_m15["close"].iloc[0] == pytest.approx(2654.0)  # 08:10 close


@pytest.mark.parametrize("resampler_fn", [alt.resample_m5_to_m15, btf._resample_m5_to_m15])
def test_m15_resampling_preserves_timezone_awareness_and_naivety(resampler_fn):
    ts_naive = pd.date_range("2026-12-01 08:00:00", periods=3, freq="5min")
    df_naive = resampler_fn(_make_m5_df(ts_naive))
    assert len(df_naive) == 1
    assert df_naive["timestamp"].dt.tz is None

    ts_utc = pd.date_range("2026-12-01 08:00:00", periods=3, freq="5min", tz="UTC")
    df_utc = resampler_fn(_make_m5_df(ts_utc))
    assert len(df_utc) == 1
    assert df_utc["timestamp"].dt.tz is not None
    assert str(df_utc["timestamp"].dt.tz) == "UTC"


def test_resample_m5_to_m15_propagates_metadata_columns():
    ts = pd.date_range("2026-12-01 08:00:00", periods=4, freq="5min")
    df_m5 = _make_m5_df(ts)
    df_m5["data_source"] = "BROKER_MT5_SPOT"
    df_m5["is_broker_spot"] = True
    df_m5["is_futures_proxy"] = False

    df_m15 = alt.resample_m5_to_m15(df_m5)
    assert len(df_m15) == 1
    assert df_m15["data_source"].iloc[0] == "BROKER_MT5_SPOT"
    assert bool(df_m15["is_broker_spot"].iloc[0]) is True
    assert bool(df_m15["is_futures_proxy"].iloc[0]) is False


# ---------------------------------------------------------------------------
# F7: H1 range=1mo Web Fetch
# ---------------------------------------------------------------------------


def _build_yahoo_payload(count: int, step_seconds: int) -> dict:
    now_utc = datetime.now(timezone.utc)
    end_epoch = (int(now_utc.timestamp() // step_seconds) - 1) * step_seconds
    ts_list = [end_epoch - step_seconds * (count - 1 - i) for i in range(count)]
    return {
        "chart": {
            "result": [{
                "meta": {"regularMarketPrice": 2650.0, "regularMarketTime": end_epoch},
                "timestamp": ts_list,
                "indicators": {
                    "quote": [{
                        "open": [2650.0] * count,
                        "high": [2652.0] * count,
                        "low": [2648.0] * count,
                        "close": [2650.0] * count,
                        "volume": [100.0] * count,
                    }]
                },
            }]
        }
    }


def test_fetch_live_candles_web_ranges_and_h1_slicing(monkeypatch):
    captured_urls: list[str] = []

    class FakeResp:
        def __init__(self, payload: dict):
            self._payload = payload
            self.status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class FakeSession:
        def get(self, url: str, timeout: int = 5):
            captured_urls.append(url)
            step = 3600 if "interval=1h" in url else (900 if "interval=15m" in url else (60 if "interval=1m" in url else 300))
            count = 300 if "interval=1h" in url else 60
            return FakeResp(_build_yahoo_payload(count=count, step_seconds=step))

    monkeypatch.setattr(live_data, "get_web_session", lambda: FakeSession())
    monkeypatch.setattr(live_data, "fetch_live_spot_quote", lambda sym="XAUUSD": None)

    df_h1 = live_data.fetch_live_candles_web("XAUUSD", "H1", bars=220)
    assert "interval=1h&range=1mo" in captured_urls[-1]
    assert len(df_h1) == 220

    df_1h = live_data.fetch_live_candles_web("XAUUSD", "1H", bars=220)
    assert "interval=1h&range=1mo" in captured_urls[-1]
    assert len(df_1h) == 220

    live_data.fetch_live_candles_web("XAUUSD", "M5", bars=50)
    assert "interval=5m&range=5d" in captured_urls[-1]

    live_data.fetch_live_candles_web("XAUUSD", "M15", bars=50)
    assert "interval=15m&range=5d" in captured_urls[-1]

    live_data.fetch_live_candles_web("XAUUSD", "M1", bars=50)
    assert "interval=1m&range=1d" in captured_urls[-1]


# ---------------------------------------------------------------------------
# F8: Removal of < 3000.0 Guard
# ---------------------------------------------------------------------------


def test_no_3000_price_guard_in_source_and_ast():
    for folder in (ROOT / "src", ROOT / "scripts"):
        for py_path in folder.rglob("*.py"):
            source = py_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    for comp in node.comparators:
                        if isinstance(comp, ast.Constant) and comp.value in (3000, 3000.0):
                            raise AssertionError(f"Found forbidden 3000.0 price comparison in {py_path}:{node.lineno}")
            assert "< 3000" not in source, f"Found '< 3000' string in {py_path}"


def test_is_valid_live_candle_feed_accepts_sub_3000_and_rejects_invalid():
    ts = pd.date_range("2026-12-01 00:00:00", periods=35, freq="5min")
    df_valid = _make_m5_df(ts, base_price=2650.0)
    assert alt.is_valid_live_candle_feed(df_valid) is True

    # Reject < 30 bars
    assert alt.is_valid_live_candle_feed(df_valid.iloc[:29]) is False

    # Reject None / empty
    assert alt.is_valid_live_candle_feed(None) is False
    assert alt.is_valid_live_candle_feed(pd.DataFrame()) is False

    # Reject <= 0.0 / NaN / inf
    for bad_close in (0.0, -10.0, np.nan, np.inf):
        df_bad = df_valid.copy()
        df_bad.loc[df_bad.index[-1], "close"] = bad_close
        assert alt.is_valid_live_candle_feed(df_bad) is False


# ---------------------------------------------------------------------------
# F9: Telegram Whitelist Enforcement
# ---------------------------------------------------------------------------


@pytest.fixture
def clear_telegram_env(monkeypatch):
    for var in ("TELEGRAM_ALLOWED_CHAT_IDS", "TELEGRAM_CHAT_ID", "CHAT_ID"):
        monkeypatch.delenv(var, raising=False)


def test_get_allowed_telegram_chat_ids_parsing_and_fail_closed(clear_telegram_env, monkeypatch):
    assert alt.get_allowed_telegram_chat_ids() == set()

    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", " ,  ,  ")
    assert alt.get_allowed_telegram_chat_ids() == set()

    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", " 111222 , , -1009876543210, ")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", " 333444 ")
    monkeypatch.setenv("CHAT_ID", "555666")
    assert alt.get_allowed_telegram_chat_ids() == {"111222", "-1009876543210", "333444", "555666"}

    assert alt._normalize_telegram_chat_id(None) == ""
    assert alt._normalize_telegram_chat_id(True) == ""
    assert alt._normalize_telegram_chat_id(-1009876543210) == "-1009876543210"
    assert alt._normalize_telegram_chat_id(" 6124128574 ") == "6124128574"


def _make_isolated_mgr(tmp_path: Path) -> alt.ProductionRuntimeManager:
    mgr = alt.ProductionRuntimeManager()
    mgr.state_file = tmp_path / "bot_runtime_state.json"
    return mgr


def _dummy_setup() -> dict:
    return {
        "price": 2650.0,
        "action": "HOLD",
        "strategy": "NONE",
        "entry": 2650.0,
        "sl": 2645.0,
        "tp1": 2658.0,
        "tp2": 2665.0,
        "be_trigger": 2652.0,
        "lot_size": 0.01,
        "risk_usd": 0.5,
        "risk_pct": 1.0,
        "risk_pips": 50.0,
        "risk_reward": "1:1.6",
        "risk_approved": False,
        "risk_veto": "HOLD",
        "session": "LONDON",
        "regime": "TREND",
        "buyer_pct": 55,
        "seller_pct": 45,
        "confidence": 60.0,
        "rationale": "Test",
        "watchlist": {},
        "macro_snapshot": None,
        "news_status": None,
        "live_news": None,
    }


def test_autonomous_live_trader_rejects_fail_closed_and_unauthorized(clear_telegram_env, monkeypatch, tmp_path):
    mgr = _make_isolated_mgr(tmp_path)
    set_alerts_calls: list[bool] = []
    monkeypatch.setattr(mgr, "set_alerts", lambda enabled: set_alerts_calls.append(enabled))

    outbound_posts: list[tuple] = []
    sent_messages: list[tuple] = []
    analysis_calls: list[str] = []

    monkeypatch.setattr(alt.requests, "post", lambda *a, **kw: outbound_posts.append((a, kw)))
    monkeypatch.setattr(alt, "robust_send_telegram", lambda *a, **kw: sent_messages.append((a, kw)) or True)
    monkeypatch.setattr(alt, "get_fast_m5", lambda: analysis_calls.append("fast_m5") or pd.DataFrame())
    monkeypatch.setattr(alt, "analyze_with_6_master_upgrades", lambda df, m: analysis_calls.append("analyze") or _dummy_setup())

    subscribers: set[str] = {"111111"}

    # 1. Fail-closed when allowlist is completely empty (even for ID in subscribers)
    assert alt.handle_telegram_update(
        {"update_id": 1, "callback_query": {"id": "cq1", "data": "cmd_signal", "message": {"chat": {"id": 111111}}}},
        token="tok", mgr=mgr, subscribers=subscribers,
    ) is False
    assert alt.handle_telegram_update(
        {"update_id": 2, "message": {"chat": {"id": 111111}, "text": "/start"}},
        token="tok", mgr=mgr, subscribers=subscribers,
    ) is False

    # 2. Configure allowlist -> rogue positive/negative/missing/inline-None IDs all rejected
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "111111,-100777888")
    rogue_updates = [
        {"update_id": 3, "callback_query": {"id": "cq2", "data": "cmd_signal", "message": {"chat": {"id": 999999}}}},
        {"update_id": 4, "callback_query": {"id": "cq3", "data": "cmd_signal", "message": None}},
        {"update_id": 5, "callback_query": {"id": "cq4", "data": "cmd_signal", "message": {"chat": {"id": None}}}},
        {"update_id": 6, "message": {"chat": {"id": 999999}, "text": "/start"}},
        {"update_id": 7, "message": {"chat": {"id": -100999}, "text": "/end"}},
        {"update_id": 8, "message": {"chat": {}, "text": "/trade"}},
    ]
    for upd in rogue_updates:
        assert alt.handle_telegram_update(upd, token="tok", mgr=mgr, subscribers=subscribers) is False

    assert subscribers == {"111111"}
    assert "None" not in subscribers
    assert set_alerts_calls == []
    assert outbound_posts == []
    assert sent_messages == []
    assert analysis_calls == []


def test_autonomous_live_trader_allows_positive_and_negative_authorized_ids(clear_telegram_env, monkeypatch, tmp_path):
    mgr = _make_isolated_mgr(tmp_path)
    set_alerts_calls: list[bool] = []
    monkeypatch.setattr(mgr, "set_alerts", lambda enabled: set_alerts_calls.append(enabled))

    class FakePostResp:
        status_code = 200

    outbound_posts: list[str] = []
    sent_messages: list[tuple[str | int, str]] = []

    monkeypatch.setattr(alt.requests, "post", lambda url, **kw: outbound_posts.append(url) or FakePostResp())
    monkeypatch.setattr(alt, "robust_send_telegram", lambda tok, cid, text, **kw: sent_messages.append((cid, text)) or True)
    monkeypatch.setattr(alt, "get_fast_m5", lambda: pd.DataFrame({"close": [2650.0]}))
    monkeypatch.setattr(alt, "analyze_with_6_master_upgrades", lambda df, m: _dummy_setup())
    monkeypatch.setattr(alt, "format_card", lambda setup, title: f"CARD:{title}")

    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "111111, -100777888")
    subscribers: set[str] = set()

    # Authorized callback_query from negative group ID
    assert alt.handle_telegram_update(
        {"update_id": 10, "callback_query": {"id": "cq10", "data": "cmd_signal", "message": {"chat": {"id": -100777888}}}},
        token="tok", mgr=mgr, subscribers=subscribers,
    ) is True
    assert "-100777888" in subscribers
    assert any("answerCallbackQuery" in u for u in outbound_posts)
    assert sent_messages[-1][0] == "-100777888"

    # Authorized /start from positive ID
    assert alt.handle_telegram_update(
        {"update_id": 11, "message": {"chat": {"id": 111111}, "text": "/start"}},
        token="tok", mgr=mgr, subscribers=subscribers,
    ) is True
    assert subscribers == {"-100777888", "111111"}
    assert set_alerts_calls == [True]
    assert any(cid == "111111" for cid, _ in sent_messages)


def test_telegram_control_bot_rejects_fail_closed_and_unauthorized(clear_telegram_env, monkeypatch, tmp_path):
    mgr = _make_isolated_mgr(tmp_path)
    outbound_posts: list[tuple] = []
    sent_messages: list[tuple] = []
    analysis_calls: list[str] = []

    monkeypatch.setattr(tcb.requests, "post", lambda *a, **kw: outbound_posts.append((a, kw)))
    monkeypatch.setattr(tcb, "send_msg", lambda *a, **kw: sent_messages.append((a, kw)))
    monkeypatch.setattr(tcb, "get_fast_m5", lambda: analysis_calls.append("fast_m5") or pd.DataFrame())
    monkeypatch.setattr(tcb, "analyze_with_6_master_upgrades", lambda df, m: analysis_calls.append("analyze") or _dummy_setup())

    # 1. Fail-closed when unconfigured
    assert tcb.handle_vip_update(
        {"update_id": 1, "callback_query": {"id": "cq1", "data": "cmd_signal", "message": {"chat": {"id": 111111}}}},
        base_url="https://api.telegram.org/bottok", mgr=mgr,
    ) is False
    assert tcb.handle_vip_update(
        {"update_id": 2, "message": {"chat": {"id": 111111}, "text": "/trade"}},
        base_url="https://api.telegram.org/bottok", mgr=mgr,
    ) is False

    # 2. Unauthorized chat IDs (positive, negative, None)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111111")
    for upd in (
        {"update_id": 3, "callback_query": {"id": "cq2", "data": "cmd_signal", "message": {"chat": {"id": 222222}}}},
        {"update_id": 4, "callback_query": {"id": "cq3", "data": "cmd_signal", "message": None}},
        {"update_id": 5, "message": {"chat": {"id": -100555}, "text": "/start"}},
        {"update_id": 6, "message": {"chat": {"id": None}, "text": "/pnl"}},
    ):
        assert tcb.handle_vip_update(upd, base_url="https://api.telegram.org/bottok", mgr=mgr) is False

    assert outbound_posts == []
    assert sent_messages == []
    assert analysis_calls == []


def test_telegram_control_bot_allows_authorized_positive_and_group_ids(clear_telegram_env, monkeypatch, tmp_path):
    mgr = _make_isolated_mgr(tmp_path)
    outbound_posts: list[str] = []
    sent_messages: list[tuple[int | str, str]] = []

    class FakePostResp:
        status_code = 200

    monkeypatch.setattr(tcb.requests, "post", lambda url, **kw: outbound_posts.append(url) or FakePostResp())
    monkeypatch.setattr(tcb, "send_msg", lambda base_url, cid, text, **kw: sent_messages.append((cid, text)))
    monkeypatch.setattr(tcb, "get_fast_m5", lambda: pd.DataFrame({"close": [2650.0]}))
    monkeypatch.setattr(tcb, "analyze_with_6_master_upgrades", lambda df, m: _dummy_setup())
    monkeypatch.setattr(tcb, "format_card", lambda setup, title: f"VIP:{title}")
    monkeypatch.setattr(tcb, "format_pnl_card", lambda b, m: "VIP:PNL")

    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "-100777888")
    monkeypatch.setenv("CHAT_ID", "111111")

    assert tcb.handle_vip_update(
        {"update_id": 20, "callback_query": {"id": "cq20", "data": "cmd_signal", "message": {"chat": {"id": -100777888}}}},
        base_url="https://api.telegram.org/bottok", mgr=mgr,
    ) is True
    assert any("answerCallbackQuery" in u for u in outbound_posts)
    assert sent_messages[-1] == (-100777888, "VIP:INSTANT MASTER SETUP")

    assert tcb.handle_vip_update(
        {"update_id": 21, "message": {"chat": {"id": 111111}, "text": "/pnl"}},
        base_url="https://api.telegram.org/bottok", mgr=mgr,
    ) is True
    assert sent_messages[-1] == (111111, "VIP:PNL")
