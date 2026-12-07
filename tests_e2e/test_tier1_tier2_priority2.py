from __future__ import annotations

import ast
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import live_data
from tests_e2e.conftest import (
    FakeHTTPResponse,
    FakeTelegramRouter,
    StopServiceLoop,
    build_constant_prob_ensemble,
    freeze_alt_now,
    install_fake_time,
    make_h1_candles,
    make_m5_pullback_candles,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_yahoo_payload(timestamps_utc: list[datetime], base_price: float = 2650.0) -> dict:
    epochs = [int(ts.replace(tzinfo=timezone.utc).timestamp()) for ts in timestamps_utc]
    n = len(epochs)
    closes = [round(base_price + (i % 5) * 0.4, 2) for i in range(n)]
    opens = [round(c - 0.2, 2) for c in closes]
    highs = [round(max(o, c) + 1.0, 2) for o, c in zip(opens, closes)]
    lows = [round(min(o, c) - 1.0, 2) for o, c in zip(opens, closes)]
    vols = [250.0] * n
    return {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketPrice": closes[-1], "regularMarketTime": epochs[-1]},
                    "timestamp": epochs,
                    "indicators": {"quote": [{"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}]},
                }
            ]
        }
    }


# =============================================================================
# F6: M15 Resampling Completeness (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f6_t1_resample_m5_to_m15_keeps_complete_3bar_buckets_and_correct_ohlcv(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    ts = pd.date_range("2026-12-02 09:00:00", periods=6, freq="5min")
    df_m5 = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2650.0, 2651.0, 2652.0, 2655.0, 2656.0, 2657.0],
            "high": [2652.0, 2658.0, 2654.0, 2660.0, 2659.0, 2662.0],
            "low": [2649.0, 2650.5, 2648.0, 2654.0, 2653.0, 2655.0],
            "close": [2651.0, 2652.0, 2653.5, 2656.0, 2657.0, 2661.0],
            "volume": [100.0, 200.0, 300.0, 150.0, 250.0, 350.0],
        }
    )
    m15 = alt.resample_m5_to_m15(df_m5)
    assert len(m15) == 2
    assert m15["open"].iloc[0] == 2650.0
    assert m15["high"].iloc[0] == 2658.0
    assert m15["low"].iloc[0] == 2648.0
    assert m15["close"].iloc[0] == 2653.5
    assert m15["volume"].iloc[0] == 600.0
    assert m15["open"].iloc[1] == 2655.0
    assert m15["close"].iloc[1] == 2661.0


@pytest.mark.tier1
def test_f6_t1_resample_m5_to_m15_drops_trailing_incomplete_bucket_1_or_2_bars(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    # 7 bars = 2 complete + 1 bar; 8 bars = 2 complete + 2 bars -> both must yield 2 M15 rows
    for n_bars in (7, 8):
        ts = pd.date_range("2026-12-02 09:00:00", periods=n_bars, freq="5min")
        df_m5 = pd.DataFrame(
            {
                "timestamp": ts,
                "open": [2650.0] * n_bars,
                "high": [2652.0] * n_bars,
                "low": [2648.0] * n_bars,
                "close": [2651.0] * n_bars,
                "volume": [100.0] * n_bars,
            }
        )
        m15 = alt.resample_m5_to_m15(df_m5)
        assert len(m15) == 2
        assert pd.to_datetime(m15["timestamp"].iloc[-1]) == pd.Timestamp("2026-12-02 09:15:00")


@pytest.mark.tier1
def test_f6_t1_benchmark_resample_m5_to_m15_drops_incomplete_buckets():
    from scripts.benchmark_three_families import _resample_m5_to_m15

    ts = pd.date_range("2026-12-02 09:00:00", periods=8, freq="5min")
    df_m5 = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2650.0] * 8,
            "high": [2652.0] * 8,
            "low": [2648.0] * 8,
            "close": [2651.0] * 8,
            "tick_volume": [100.0] * 8,
        }
    )
    m15 = _resample_m5_to_m15(df_m5)
    assert len(m15) == 2


@pytest.mark.tier1
def test_f6_t1_resample_preserves_provenance_columns(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    ts = pd.date_range("2026-12-02 09:00:00", periods=6, freq="5min")
    df_m5 = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2650.0] * 6,
            "high": [2652.0] * 6,
            "low": [2648.0] * 6,
            "close": [2651.0] * 6,
            "data_source": ["BROKER_MT5_SPOT"] * 6,
            "is_broker_spot": [True] * 6,
            "is_futures_proxy": [False] * 6,
        }
    )
    m15 = alt.resample_m5_to_m15(df_m5)
    assert len(m15) == 2
    assert m15["data_source"].iloc[-1] == "BROKER_MT5_SPOT"
    assert bool(m15["is_broker_spot"].iloc[-1]) is True
    assert bool(m15["is_futures_proxy"].iloc[-1]) is False


@pytest.mark.tier1
def test_f6_t1_resample_drops_leading_and_middle_gapped_incomplete_buckets(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    # 09:05, 09:10 (incomplete leading 2 bars)
    # 09:15, 09:20, 09:25 (complete)
    # 09:30, 09:40 (incomplete middle 2 bars, missing 09:35)
    # 09:45, 09:50, 09:55 (complete)
    ts = pd.to_datetime(
        [
            "2026-12-02 09:05:00",
            "2026-12-02 09:10:00",
            "2026-12-02 09:15:00",
            "2026-12-02 09:20:00",
            "2026-12-02 09:25:00",
            "2026-12-02 09:30:00",
            "2026-12-02 09:40:00",
            "2026-12-02 09:45:00",
            "2026-12-02 09:50:00",
            "2026-12-02 09:55:00",
        ]
    )
    df_m5 = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2650.0] * len(ts),
            "high": [2652.0] * len(ts),
            "low": [2648.0] * len(ts),
            "close": [2651.0] * len(ts),
        }
    )
    m15 = alt.resample_m5_to_m15(df_m5)
    assert len(m15) == 2
    assert list(pd.to_datetime(m15["timestamp"])) == [
        pd.Timestamp("2026-12-02 09:15:00"),
        pd.Timestamp("2026-12-02 09:45:00"),
    ]


@pytest.mark.tier2
def test_f6_t2_resample_empty_or_none_returns_empty_dataframe(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    assert alt.resample_m5_to_m15(None).empty
    assert alt.resample_m5_to_m15(pd.DataFrame()).empty


@pytest.mark.tier2
@pytest.mark.parametrize("n_bars", [1, 2])
def test_f6_t2_resample_fewer_than_3_bars_returns_empty_dataframe(isolated_e2e_env, n_bars):
    alt = isolated_e2e_env["alt"]
    ts = pd.date_range("2026-12-02 09:00:00", periods=n_bars, freq="5min")
    df_m5 = pd.DataFrame({"timestamp": ts, "open": [2650.0] * n_bars, "high": [2651.0] * n_bars, "low": [2649.0] * n_bars, "close": [2650.5] * n_bars})
    assert alt.resample_m5_to_m15(df_m5).empty


@pytest.mark.tier2
def test_f6_t2_resample_missing_timestamp_column_returns_empty(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    df = pd.DataFrame({"open": [2650.0], "high": [2651.0], "low": [2649.0], "close": [2650.0]})
    assert alt.resample_m5_to_m15(df).empty


@pytest.mark.tier2
def test_f6_t2_resample_unsorted_m5_bars_sorted_before_ohlc_first_last(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    ts = pd.to_datetime(["2026-12-02 09:10:00", "2026-12-02 09:00:00", "2026-12-02 09:05:00"])
    df_m5 = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2655.0, 2650.0, 2652.0],
            "high": [2656.0, 2651.0, 2654.0],
            "low": [2653.0, 2649.0, 2651.0],
            "close": [2659.0, 2651.0, 2653.0],
        }
    )
    m15 = alt.resample_m5_to_m15(df_m5)
    assert len(m15) == 1
    assert m15["open"].iloc[0] == 2650.0
    assert m15["close"].iloc[0] == 2659.0


@pytest.mark.tier2
def test_f6_t2_resample_nan_bar_inside_3_row_bucket_is_dropped(isolated_e2e_env):
    alt = isolated_e2e_env["alt"]
    ts = pd.date_range("2026-12-02 09:00:00", periods=3, freq="5min")
    df_m5 = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2650.0, 2651.0, np.nan],
            "high": [2652.0, 2653.0, np.nan],
            "low": [2649.0, 2650.0, np.nan],
            "close": [2651.0, 2652.0, np.nan],
        }
    )
    assert alt.resample_m5_to_m15(df_m5).empty


@pytest.mark.tier2
@pytest.mark.parametrize(
    "ts_strings",
    [
        ["2026-12-02 09:00:00", "2026-12-02 09:00:00", "2026-12-02 09:00:00"],
        ["2026-12-02 09:00:00", "2026-12-02 09:00:00", "2026-12-02 09:05:00"],
    ],
)
def test_f6_t2_resample_duplicate_m5_timestamps_deduplicated_before_count_check(isolated_e2e_env, ts_strings):
    from scripts.benchmark_three_families import _resample_m5_to_m15

    alt = isolated_e2e_env["alt"]
    ts = pd.to_datetime(ts_strings)
    df_m5 = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2650.0, 2651.0, 2652.0],
            "high": [2652.0, 2653.0, 2654.0],
            "low": [2649.0, 2650.0, 2651.0],
            "close": [2651.0, 2652.0, 2653.0],
            "tick_volume": [100.0, 150.0, 200.0],
        }
    )
    assert alt.resample_m5_to_m15(df_m5).empty
    assert _resample_m5_to_m15(df_m5).empty


# =============================================================================
# F7: H1 range=1mo Web Fetch (Tier 1: 5, Tier 2: 5)
# =============================================================================


class _FakeWebSession:
    def __init__(self, yahoo_payload: dict | None = None, yahoo_status: int = 200, spot_price: float | None = 2650.0):
        self.urls: list[str] = []
        self.yahoo_payload = yahoo_payload
        self.yahoo_status = yahoo_status
        self.spot_price = spot_price

    def get(self, url: str, timeout: int = 5, **kwargs):
        self.urls.append(url)
        if "query1.finance.yahoo.com" in url:
            return FakeHTTPResponse(self.yahoo_payload or {}, status_code=self.yahoo_status)
        if "swissquote" in url:
            if self.spot_price is None:
                return FakeHTTPResponse([], status_code=503)
            return FakeHTTPResponse(
                [{"spreadProfilePrices": [{"bid": self.spot_price - 0.21, "ask": self.spot_price + 0.21}]}],
                status_code=200,
            )
        if "gold-api" in url:
            if self.spot_price is None:
                return FakeHTTPResponse({}, status_code=503)
            return FakeHTTPResponse({"price": self.spot_price}, status_code=200)
        raise AssertionError(f"Unexpected URL: {url}")


@pytest.mark.tier1
def test_f7_t1_h1_web_fetch_requests_range_1mo(monkeypatch):
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    ts = [now_h - timedelta(hours=i) for i in range(150, 0, -1)]
    sess = _FakeWebSession(_make_yahoo_payload(ts, 2650.0))
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    df = live_data.fetch_live_candles_web("XAUUSD", "H1", bars=220)
    assert not df.empty
    yahoo_urls = [u for u in sess.urls if "query1.finance.yahoo.com" in u]
    assert len(yahoo_urls) == 1
    assert "interval=1h" in yahoo_urls[0]
    assert "range=1mo" in yahoo_urls[0]


@pytest.mark.tier1
def test_f7_t1_m5_web_fetch_keeps_range_5d(monkeypatch):
    now_m5 = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None)
    now_m5 = now_m5 - timedelta(minutes=now_m5.minute % 5)
    ts = [now_m5 - timedelta(minutes=5 * i) for i in range(60, 0, -1)]
    sess = _FakeWebSession(_make_yahoo_payload(ts, 2650.0))
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    live_data.fetch_live_candles_web("XAUUSD", "M5", bars=288)
    yahoo_urls = [u for u in sess.urls if "query1.finance.yahoo.com" in u]
    assert "interval=5m" in yahoo_urls[0]
    assert "range=5d" in yahoo_urls[0]


@pytest.mark.tier1
def test_f7_t1_m15_web_fetch_keeps_range_5d(monkeypatch):
    now_m15 = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None)
    now_m15 = now_m15 - timedelta(minutes=now_m15.minute % 15)
    ts = [now_m15 - timedelta(minutes=15 * i) for i in range(40, 0, -1)]
    sess = _FakeWebSession(_make_yahoo_payload(ts, 2650.0))
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    live_data.fetch_live_candles_web("XAUUSD", "M15", bars=100)
    yahoo_urls = [u for u in sess.urls if "query1.finance.yahoo.com" in u]
    assert "interval=15m" in yahoo_urls[0]
    assert "range=5d" in yahoo_urls[0]


@pytest.mark.tier1
def test_f7_t1_h1_range_1mo_returns_over_120_bars_for_ema50_and_h1_cta(monkeypatch):
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    ts = [now_h - timedelta(hours=i) for i in range(250, 0, -1)]
    sess = _FakeWebSession(_make_yahoo_payload(ts, 2650.0))
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    df = live_data.fetch_live_candles("XAUUSD", "H1", bars=220)
    assert len(df) >= 220
    assert "range=1mo" in sess.urls[0]


@pytest.mark.tier1
def test_f7_t1_m1_web_fetch_uses_range_1d(monkeypatch):
    now_m1 = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None)
    ts = [now_m1 - timedelta(minutes=i) for i in range(30, 0, -1)]
    sess = _FakeWebSession(_make_yahoo_payload(ts, 2650.0))
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    live_data.fetch_live_candles_web("XAUUSD", "M1", bars=30)
    assert "interval=1m" in sess.urls[0]
    assert "range=1d" in sess.urls[0]


@pytest.mark.tier2
def test_f7_t2_h1_web_fetch_case_insensitive_timeframe(monkeypatch):
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    ts = [now_h - timedelta(hours=i) for i in range(30, 0, -1)]
    sess = _FakeWebSession(_make_yahoo_payload(ts, 2650.0))
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    live_data.fetch_live_candles_web("XAUUSD", "h1", bars=50)
    assert "interval=1h" in sess.urls[0]
    assert "range=1mo" in sess.urls[0]


@pytest.mark.tier2
def test_f7_t2_h1_web_fetch_drops_forming_current_hour_bar(monkeypatch):
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    # Include current forming bar at now_h (closes at now_h + 1h > now_utc)
    ts = [now_h - timedelta(hours=i) for i in range(25, 0, -1)] + [now_h]
    sess = _FakeWebSession(_make_yahoo_payload(ts, 2650.0))
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    df = live_data.fetch_live_candles_web("XAUUSD", "H1", bars=50)
    assert pd.to_datetime(df["timestamp"].iloc[-1]) < pd.Timestamp(now_h)


@pytest.mark.tier2
def test_f7_t2_h1_web_fetch_http_error_returns_empty_dataframe(monkeypatch):
    sess = _FakeWebSession({}, yahoo_status=500)
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    df = live_data.fetch_live_candles("XAUUSD", "H1", bars=220)
    assert df.empty


@pytest.mark.tier2
def test_f7_t2_h1_web_fetch_spot_rebased_vs_futures_proxy_tagging(monkeypatch):
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    ts = [now_h - timedelta(hours=i) for i in range(25, 0, -1)]
    sess_spot = _FakeWebSession(_make_yahoo_payload(ts, 2650.0), spot_price=2660.0)
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess_spot)
    df_spot = live_data.fetch_live_candles_web("XAUUSD", "H1", bars=30)
    assert df_spot["data_source"].iloc[-1] == "LIVE_WEB_SPOT_XAUUSD"
    assert bool(df_spot["is_futures_proxy"].iloc[-1]) is False

    sess_prox = _FakeWebSession(_make_yahoo_payload(ts, 2650.0), spot_price=None)
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess_prox)
    df_prox = live_data.fetch_live_candles_web("XAUUSD", "H1", bars=30)
    assert df_prox["data_source"].iloc[-1] == "YAHOO_GC_F_FUTURES_PROXY"
    assert bool(df_prox["is_futures_proxy"].iloc[-1]) is True


@pytest.mark.tier2
def test_f7_t2_h1_validation_rejects_stale_h1_feed(monkeypatch):
    now_h = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    # Latest bar closed 4 hours ago (> 90 min freshness limit for H1)
    ts = [now_h - timedelta(hours=i + 4) for i in range(25, 0, -1)]
    sess = _FakeWebSession(_make_yahoo_payload(ts, 2650.0), spot_price=None)
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    df = live_data.fetch_live_candles("XAUUSD", "H1", bars=220)
    assert df.empty


@pytest.mark.tier2
@pytest.mark.parametrize(
    "bad_payload",
    [
        {"chart": {"result": []}},
        {
            "chart": {
                "result": [
                    {
                        "meta": {"regularMarketPrice": 2650.0, "regularMarketTime": 1764662400},
                        "timestamp": [1764658800, 1764662400],
                        "indicators": {
                            "quote": [
                                {
                                    "open": [None, None],
                                    "high": [None, None],
                                    "low": [None, None],
                                    "close": [None, None],
                                    "volume": [None, None],
                                }
                            ]
                        },
                    }
                ]
            }
        },
    ],
)
def test_f7_t2_malformed_yahoo_json_empty_result_or_none_quotes_returns_empty(monkeypatch, bad_payload):
    sess = _FakeWebSession(bad_payload, yahoo_status=200, spot_price=None)
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)

    df = live_data.fetch_live_candles("XAUUSD", "H1", bars=220)
    assert df.empty


# =============================================================================
# F8: Removal of < 3000.0 Guard (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f8_t1_no_less_than_3000_price_guard_in_autonomous_live_trader_or_repo():
    def _num_val(expr: ast.AST) -> float | None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
            return float(expr.value)
        return None

    for folder in (ROOT / "src", ROOT / "scripts"):
        for py_file in folder.rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    terms = [node.left] + list(node.comparators)
                    for lhs, op, rhs in zip(terms[:-1], node.ops, terms[1:]):
                        rval = _num_val(rhs)
                        if isinstance(op, (ast.Lt, ast.LtE)) and rval is not None and 2500.0 <= rval <= 3500.0:
                            raise AssertionError(f"Forbidden < {rval} price guard found in {py_file}:{node.lineno}")
                        lval = _num_val(lhs)
                        if isinstance(op, (ast.Gt, ast.GtE)) and lval is not None and 2500.0 <= lval <= 3500.0:
                            raise AssertionError(f"Forbidden {lval} > price guard found in {py_file}:{node.lineno}")


@pytest.mark.tier1
@pytest.mark.parametrize("price", [2650.00, 2999.99])
def test_f8_t1_validate_candle_dataframe_accepts_gold_2650_and_2999_99(price):
    now_m5 = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None)
    now_m5 = now_m5 - timedelta(minutes=now_m5.minute % 5) - timedelta(minutes=5)
    ts = pd.date_range(end=now_m5, periods=35, freq="5min")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [price] * 35,
            "high": [price + 1.0] * 35,
            "low": [price - 1.0] * 35,
            "close": [price] * 35,
        }
    )
    ok, msg = live_data.validate_candle_dataframe(df, timeframe="M5")
    assert ok is True, msg


@pytest.mark.tier1
def test_f8_t1_run_24_7_service_processes_valid_gold_2650_candles_without_skipping(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tmp_path = isolated_e2e_env["tmp_path"]
    broker = isolated_e2e_env["broker"]
    broker.record_deposit(959.32, "Seed")

    ens = build_constant_prob_ensemble(tmp_path / "models/f8_svc.pkl", prob=0.72)
    monkeypatch.setattr(alt, "meta_filter", alt.MLMetaFilter(model_path=ens, require_calibration=True))
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    router = FakeTelegramRouter(stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    jfile = isolated_e2e_env["journal"].journal_file
    assert jfile.exists() and len(jfile.read_text(encoding="utf-8").strip()) > 0


@pytest.mark.tier1
def test_f8_t1_analyze_with_6_master_upgrades_scores_gold_2650(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: df_h1)

    setup = alt.analyze_with_6_master_upgrades(df_m5, alt.ProductionRuntimeManager())
    assert 2640.0 <= setup["price"] <= 2660.0
    assert setup["strategy"] != "FEED_RECOVERY_HOLD"


@pytest.mark.tier1
def test_f8_t1_fetch_live_spot_quote_accepts_sub_3000_spot_prices(monkeypatch):
    sess = _FakeWebSession(spot_price=2650.0)
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)
    q = live_data.fetch_live_spot_quote("XAUUSD")
    assert q is not None
    assert q["mid"] == 2650.0


@pytest.mark.tier2
@pytest.mark.parametrize("bad_price", [0.0, -5.0])
def test_f8_t2_validate_candle_dataframe_rejects_zero_and_negative_prices(bad_price):
    now_m5 = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None) - timedelta(minutes=5)
    ts = pd.date_range(end=now_m5, periods=25, freq="5min")
    df = pd.DataFrame({"timestamp": ts, "open": [2650.0] * 25, "high": [2651.0] * 25, "low": [2649.0] * 25, "close": [2650.0] * 25})
    df.loc[df.index[-1], "close"] = bad_price
    ok, _ = live_data.validate_candle_dataframe(df, timeframe="M5")
    assert ok is False


@pytest.mark.tier2
def test_f8_t2_validate_candle_dataframe_rejects_nan_prices():
    now_m5 = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None) - timedelta(minutes=5)
    ts = pd.date_range(end=now_m5, periods=25, freq="5min")
    df = pd.DataFrame({"timestamp": ts, "open": [2650.0] * 25, "high": [2651.0] * 25, "low": [2649.0] * 25, "close": [2650.0] * 25})
    df.loc[df.index[-1], "low"] = np.nan
    ok, _ = live_data.validate_candle_dataframe(df, timeframe="M5")
    assert ok is False


@pytest.mark.tier2
def test_f8_t2_run_24_7_service_still_skips_empty_or_short_df_under_30_bars(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111222")
    short_df = make_m5_pullback_candles(20, 2650.0, "BUY")
    monkeypatch.setattr(alt, "fetch_live_candles", lambda *a, **kw: short_df)

    router = FakeTelegramRouter(stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert not isolated_e2e_env["journal"].journal_file.exists()


@pytest.mark.tier2
def test_f8_t2_fetch_live_spot_quote_rejects_corrupt_sub_1000_price(monkeypatch):
    sess = _FakeWebSession(spot_price=500.0)
    monkeypatch.setattr(live_data, "get_web_session", lambda: sess)
    assert live_data.fetch_live_spot_quote("XAUUSD") is None


@pytest.mark.tier2
@pytest.mark.parametrize("price", [1001.00, 3000.00])
def test_f8_t2_validate_candle_dataframe_accepts_positive_gold_boundaries(price):
    now_m5 = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None)
    now_m5 = now_m5 - timedelta(minutes=now_m5.minute % 5) - timedelta(minutes=5)
    ts = pd.date_range(end=now_m5, periods=25, freq="5min")
    df = pd.DataFrame({"timestamp": ts, "open": [price] * 25, "high": [price + 1.0] * 25, "low": [price - 1.0] * 25, "close": [price] * 25})
    ok, msg = live_data.validate_candle_dataframe(df, timeframe="M5")
    assert ok is True, msg


# =============================================================================
# F9: Telegram Whitelist Enforcement (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.tier1
def test_f9_t1_get_allowed_telegram_chat_ids_parses_comma_list_and_primary_chat_id(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "111, 222 ,333")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    allowed = alt.get_allowed_telegram_chat_ids()
    assert allowed == {"111", "222", "333", "999"}


@pytest.mark.tier1
def test_f9_t1_live_trader_allows_whitelisted_chat_text_command(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "222,333")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    updates = [[{"update_id": 1, "message": {"chat": {"id": 222}, "text": "/pnl"}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, timestamps=[0.0, 0.0, 0.0], max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert any(str(m["chat_id"]) == "222" and "PNL" in m["text"] for m in router.sent_messages)


@pytest.mark.tier1
def test_f9_t1_live_trader_allows_whitelisted_callback_query(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "222")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    updates = [[{"update_id": 1, "callback_query": {"id": "cb1", "data": "cmd_pnl", "message": {"chat": {"id": 222}}}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, timestamps=[0.0, 0.0, 0.0], max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert any(str(m["chat_id"]) == "222" and "PNL" in m["text"] for m in router.sent_messages)


@pytest.mark.tier1
def test_f9_t1_control_bot_allows_whitelisted_chat_message_and_callback(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tcb = isolated_e2e_env["tcb"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "555")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    updates = [[
        {"update_id": 1, "message": {"chat": {"id": 555}, "text": "/macro"}},
        {"update_id": 2, "callback_query": {"id": "cb_ok", "data": "cmd_pnl", "message": {"chat": {"id": 555}}}},
    ]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=0)
    monkeypatch.setattr(tcb.requests, "get", router.get)
    monkeypatch.setattr(tcb.requests, "post", router.post)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)

    with pytest.raises(StopServiceLoop):
        tcb.run_telegram_vip_bot()

    sent_555 = [m for m in router.sent_messages if str(m["chat_id"]) == "555"]
    assert len(sent_555) == 2


@pytest.mark.tier1
def test_f9_t1_live_trader_supports_legacy_chat_id_env_var(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    monkeypatch.setenv("CHAT_ID", "777")
    allowed = alt.get_allowed_telegram_chat_ids()
    assert "777" in allowed


@pytest.mark.tier2
def test_f9_t2_live_trader_rejects_unauthorized_text_command_without_mutating_state_or_subscribers(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    # Unauthorized chat 999999 tries /end to disable alerts and subscribe to broadcasts
    updates = [[{"update_id": 1, "message": {"chat": {"id": 999999}, "text": "/end"}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert not any(str(m["chat_id"]) == "999999" for m in router.sent_messages)
    mgr_after = alt.ProductionRuntimeManager()
    assert mgr_after.is_alerts_enabled() is True


@pytest.mark.tier2
def test_f9_t2_live_trader_rejects_unauthorized_callback_query(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    freeze_alt_now(monkeypatch, alt, datetime(2026, 12, 2, 8, 35, 0, tzinfo=timezone.utc))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")

    df_h1 = make_h1_candles(120, 2650.0, "bull", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    df_m5 = make_m5_pullback_candles(300, 2650.0, "BUY", data_source="LIVE_WEB_SPOT_XAUUSD", is_broker_spot=False)
    monkeypatch.setattr(alt, "fetch_live_candles", lambda sym, tf="M5", bars=100, **kw: df_h1 if tf == "H1" else df_m5)

    updates = [[{"update_id": 1, "callback_query": {"id": "cb_bad", "data": "cmd_signal", "message": {"chat": {"id": 999999}}}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=1)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    install_fake_time(monkeypatch, alt, max_sleeps=1)

    with pytest.raises(StopServiceLoop):
        alt.run_24_7_service()

    assert not any(str(m["chat_id"]) == "999999" for m in router.sent_messages)


@pytest.mark.tier2
def test_f9_t2_control_bot_rejects_unauthorized_text_command(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tcb = isolated_e2e_env["tcb"]
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111")

    called = {"analyze": 0}
    monkeypatch.setattr(tcb, "analyze_with_6_master_upgrades", lambda *a, **kw: called.__setitem__("analyze", called["analyze"] + 1))

    updates = [[{"update_id": 1, "message": {"chat": {"id": 888888}, "text": "/trade"}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=0)
    monkeypatch.setattr(tcb.requests, "get", router.get)
    monkeypatch.setattr(tcb.requests, "post", router.post)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)

    with pytest.raises(StopServiceLoop):
        tcb.run_telegram_vip_bot()

    assert router.sent_messages == []
    assert called["analyze"] == 0


@pytest.mark.tier2
def test_f9_t2_control_bot_rejects_unauthorized_callback_query(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tcb = isolated_e2e_env["tcb"]
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "111")

    updates = [[{"update_id": 1, "callback_query": {"id": "cb_x", "data": "cmd_signal", "message": {"chat": {"id": 888888}}}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=0)
    monkeypatch.setattr(tcb.requests, "get", router.get)
    monkeypatch.setattr(tcb.requests, "post", router.post)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)

    with pytest.raises(StopServiceLoop):
        tcb.run_telegram_vip_bot()

    assert router.sent_messages == []


@pytest.mark.tier2
def test_f9_t2_control_bot_denies_all_when_allowlist_empty_and_whitespace(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tcb = isolated_e2e_env["tcb"]
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "tok123")
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", " , , ")

    updates = [[{"update_id": 1, "message": {"chat": {"id": 111}, "text": "/start"}}]]
    router = FakeTelegramRouter(updates_batches=updates, stop_after_empty=0)
    monkeypatch.setattr(tcb.requests, "get", router.get)
    monkeypatch.setattr(tcb.requests, "post", router.post)
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)

    with pytest.raises(StopServiceLoop):
        tcb.run_telegram_vip_bot()

    assert router.sent_messages == []


@pytest.mark.tier2
def test_f9_t2_bool_none_and_negative_group_chat_ids(isolated_e2e_env, monkeypatch):
    alt = isolated_e2e_env["alt"]
    tcb = isolated_e2e_env["tcb"]
    monkeypatch.setenv("TELEGRAM_ALLOWED_CHAT_IDS", "-1001234567890,True,1")

    router = FakeTelegramRouter()
    monkeypatch.setattr(alt.requests, "get", router.get)
    monkeypatch.setattr(alt.requests, "post", router.post)
    monkeypatch.setattr(tcb.requests, "get", router.get)
    monkeypatch.setattr(tcb.requests, "post", router.post)

    mgr = alt.ProductionRuntimeManager()
    subs: set[str] = set()

    # Boolean True / False and None chat.id must ALWAYS be rejected even if "True"/"1" in allowlist
    for bad_id in (True, False, None):
        upd = {"update_id": 1, "message": {"chat": {"id": bad_id}, "text": "/pnl"}}
        assert alt.handle_telegram_update(upd, token="tok123", mgr=mgr, subscribers=subs) is False
        assert tcb.handle_vip_update(upd, base_url="https://api.telegram.org/bottok123", mgr=mgr) is False
    assert subs == set()
    assert router.sent_messages == []

    # Negative Telegram supergroup chat.id allowed iff present in TELEGRAM_ALLOWED_CHAT_IDS
    grp_upd = {"update_id": 2, "message": {"chat": {"id": -1001234567890}, "text": "/pnl"}}
    assert alt.handle_telegram_update(grp_upd, token="tok123", mgr=mgr, subscribers=subs) is True
    assert "-1001234567890" in subs
    assert tcb.handle_vip_update(grp_upd, base_url="https://api.telegram.org/bottok123", mgr=mgr) is True
    assert len([m for m in router.sent_messages if str(m["chat_id"]) == "-1001234567890"]) == 2

    # Unlisted negative group chat.id is rejected
    other_grp = {"update_id": 3, "message": {"chat": {"id": -1009999999999}, "text": "/pnl"}}
    assert alt.handle_telegram_update(other_grp, token="tok123", mgr=mgr, subscribers=subs) is False
    assert tcb.handle_vip_update(other_grp, base_url="https://api.telegram.org/bottok123", mgr=mgr) is False
