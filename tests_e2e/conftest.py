from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import requests
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import broker_adapter, live_data, macro_compass, ml_meta_filter, signal_journal
from src.broker_adapter import OctaBrokerAdapter
from src.feature_pipeline import FEATURE_COLUMNS
from src.macro_compass import MacroSnapshot
from src.ml_meta_filter import MLMetaFilter
from src.realtime.economic_calendar import NewsStatus
from src.realtime.live_news_feed import LiveNewsSnapshot
from src.risk_governor import RiskGovernor
from src.signal_journal import SignalJournal


class StopServiceLoop(BaseException):
    """Sentinel BaseException used to terminate while-True service loops cleanly."""


def freeze_alt_now(monkeypatch: pytest.MonkeyPatch, module: Any, fixed_utc: datetime) -> None:
    """Deterministically freezes `module.datetime.now(...)` without altering global datetime."""
    if fixed_utc.tzinfo is None:
        fixed_utc = fixed_utc.replace(tzinfo=timezone.utc)

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return fixed_utc.replace(tzinfo=None)
            return fixed_utc.astimezone(tz)

    monkeypatch.setattr(module, "datetime", _FrozenDateTime)


def install_fake_time(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    timestamps: list[float] | None = None,
    max_sleeps: int = 1,
    step_sec: float = 30.0,
):
    """
    Replaces `module.time` with an isolated proxy (never mutating global `time` module)
    so `while True` loops advance deterministically and exit via StopServiceLoop.
    """
    ts_list = list(timestamps) if timestamps is not None else [1000.0 + i * step_sec for i in range(100)]
    state = {"idx": 0, "sleeps": 0}

    class _FakeTime:
        @staticmethod
        def time() -> float:
            i = state["idx"]
            if i < len(ts_list):
                state["idx"] += 1
                return ts_list[i]
            return ts_list[-1] + (i - len(ts_list) + 1) * step_sec

        @staticmethod
        def sleep(_secs: float) -> None:
            state["sleeps"] += 1
            if state["sleeps"] >= max_sleeps:
                raise StopServiceLoop("Max fake sleeps reached")

    fake_t = _FakeTime()
    monkeypatch.setattr(module, "time", fake_t)
    return state


def pytest_configure(config):
    for marker_desc in [
        "tier1: Tier 1 category-partition happy-path tests",
        "tier2: Tier 2 boundary, corner, and negative tests",
        "tier3: Tier 3 pairwise cross-feature integration tests",
        "tier4: Tier 4 realistic end-to-end application scenarios",
    ]:
        config.addinivalue_line("markers", marker_desc)


class FakeHTTPResponse:
    def __init__(self, payload: Any = None, status_code: int = 200, text: str = ""):
        self._payload = payload
        self.status_code = status_code
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeTelegramRouter:
    """In-memory fake Telegram Bot API router for getUpdates/sendMessage/answerCallbackQuery."""

    def __init__(self, updates_batches: list[list[dict]] | None = None, stop_after_empty: int = 1):
        self.updates_batches = list(updates_batches or [])
        self.stop_after_empty = stop_after_empty
        self.empty_polls = 0
        self.sent_messages: list[dict] = []
        self.callback_answers: list[dict] = []
        self.get_urls: list[str] = []

    def get(self, url: str, timeout: int = 5, **kwargs):
        self.get_urls.append(url)
        if "getUpdates" in url:
            if self.updates_batches:
                batch = self.updates_batches.pop(0)
                return FakeHTTPResponse({"ok": True, "result": batch}, 200)
            self.empty_polls += 1
            if self.empty_polls > self.stop_after_empty:
                raise StopServiceLoop("Telegram poll limit reached")
            return FakeHTTPResponse({"ok": True, "result": []}, 200)
        raise AssertionError(f"Unexpected GET URL in FakeTelegramRouter: {url}")

    def post(self, url: str, json: dict | None = None, timeout: int = 10, **kwargs):
        payload = json or {}
        if "sendMessage" in url:
            self.sent_messages.append({"url": url, **payload})
            return FakeHTTPResponse({"ok": True, "result": {"message_id": len(self.sent_messages)}}, 200)
        if "answerCallbackQuery" in url:
            self.callback_answers.append({"url": url, **payload})
            return FakeHTTPResponse({"ok": True, "result": True}, 200)
        raise AssertionError(f"Unexpected POST URL in FakeTelegramRouter: {url}")


def make_h1_candles(
    n: int = 120,
    base_price: float = 2650.0,
    trend: str = "bull",
    end_time: datetime | None = None,
    data_source: str = "BROKER_MT5_SPOT",
    is_broker_spot: bool = True,
    is_futures_proxy: bool = False,
) -> pd.DataFrame:
    """Builds closed H1 OHLCV bars with clean monotonic timestamps."""
    if end_time is None:
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        end_time = now - timedelta(hours=1)
    else:
        end_time = end_time.replace(minute=0, second=0, microsecond=0, tzinfo=None)
    timestamps = pd.date_range(end=end_time, periods=n, freq="1h")
    step = 0.45 if trend == "bull" else (-0.45 if trend == "bear" else 0.0)
    closes = np.array([base_price + (i - n + 1) * step for i in range(n)], dtype=float)
    if trend == "bull":
        closes[-1] = base_price + 12.0
    elif trend == "bear":
        closes[-1] = base_price - 12.0
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - step
    highs = np.maximum(opens, closes) + 2.2
    lows = np.minimum(opens, closes) - 2.2
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": np.full(n, 1200.0),
            "tick_volume": np.full(n, 1200.0),
            "data_source": data_source,
            "is_broker_spot": is_broker_spot,
            "is_futures_proxy": is_futures_proxy,
        }
    )
    return df


def make_m5_pullback_candles(
    n: int = 300,
    base_price: float = 2650.0,
    side: str = "BUY",
    end_time: datetime | None = None,
    data_source: str = "BROKER_MT5_SPOT",
    is_broker_spot: bool = True,
    is_futures_proxy: bool = False,
) -> pd.DataFrame:
    """
    Constructs n M5 bars (default 300 >= 288) that trigger H1TrendM5PullbackStrategy
    on the final bar (with RSI in [42, 58] and close inside EMA20/EMA50 value zone).
    """
    if end_time is None:
        # Use a valid London killzone timestamp (08:35 UTC) today or recent valid time
        end_time = datetime(2026, 12, 2, 8, 35, 0)
    timestamps = pd.date_range(end=end_time, periods=n, freq="5min")
    # Build steady plateau with gentle oscillation so RSI ~ 50 and price sits near EMA20/EMA50
    idx = np.arange(n, dtype=float)
    osc = np.sin(idx * 0.45) * 1.4
    if side == "BUY":
        closes = base_price + osc
        opens = closes - 0.15
        # Last few bars dip slightly then close bullish right on EMA20/EMA50
        closes[-4] = base_price - 1.2
        closes[-3] = base_price - 1.5
        closes[-2] = base_price - 0.8
        opens[-1] = base_price - 0.4
        closes[-1] = base_price + 0.1
    else:
        closes = base_price + osc
        opens = closes + 0.15
        closes[-4] = base_price + 1.2
        closes[-3] = base_price + 1.5
        closes[-2] = base_price + 0.8
        opens[-1] = base_price + 0.4
        closes[-1] = base_price - 0.1

    highs = np.maximum(opens, closes) + 1.1
    lows = np.minimum(opens, closes) - 1.1
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": np.full(n, 350.0),
            "tick_volume": np.full(n, 350.0),
            "data_source": data_source,
            "is_broker_spot": is_broker_spot,
            "is_futures_proxy": is_futures_proxy,
        }
    )
    return df


def make_m5_for_m15_breakout_candles(
    n_m15: int = 100,
    base_price: float = 2650.0,
    side: str = "BUY",
    end_m15_start: datetime | None = None,
    data_source: str = "BROKER_MT5_SPOT",
    is_broker_spot: bool = True,
    is_futures_proxy: bool = False,
) -> pd.DataFrame:
    """
    Constructs n_m15 * 3 M5 bars whose resampled M15 bars trigger SessionBreakoutContinuationStrategy
    at a London session bar (08:30 UTC -> M5 bars 08:30, 08:35, 08:40).
    """
    if end_m15_start is None:
        end_m15_start = datetime(2026, 12, 2, 8, 30, 0)
    end_m5 = end_m15_start + timedelta(minutes=10)
    n_m5 = n_m15 * 3
    timestamps = pd.date_range(end=end_m5, periods=n_m5, freq="5min")

    opens = np.full(n_m5, base_price, dtype=float)
    highs = np.full(n_m5, base_price + 1.0, dtype=float)
    lows = np.full(n_m5, base_price - 1.0, dtype=float)
    closes = np.full(n_m5, base_price, dtype=float)

    for k in range(n_m5 - 3):
        delta = 0.25 if (k % 2 == 0) else -0.25
        opens[k] = base_price + delta * 0.5
        closes[k] = base_price - delta * 0.5
        highs[k] = base_price + 1.2
        lows[k] = base_price - 1.2

    # Final 3 M5 bars form a strong M15 expansion bar breaking 12-bar M15 high/low
    if side == "BUY":
        opens[-3:] = [base_price + 0.1, base_price + 2.0, base_price + 4.0]
        highs[-3:] = [base_price + 2.2, base_price + 4.2, base_price + 6.5]
        lows[-3:] = [base_price - 0.5, base_price + 1.8, base_price + 3.8]
        closes[-3:] = [base_price + 2.0, base_price + 4.0, base_price + 6.0]
    else:
        opens[-3:] = [base_price - 0.1, base_price - 2.0, base_price - 4.0]
        highs[-3:] = [base_price + 0.5, base_price - 1.8, base_price - 3.8]
        lows[-3:] = [base_price - 2.2, base_price - 4.2, base_price - 6.5]
        closes[-3:] = [base_price - 2.0, base_price - 4.0, base_price - 6.0]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": np.full(n_m5, 400.0),
            "tick_volume": np.full(n_m5, 400.0),
            "data_source": data_source,
            "is_broker_spot": is_broker_spot,
            "is_futures_proxy": is_futures_proxy,
        }
    )


def make_training_dataset(
    n_m5: int = 900,
    base_price: float = 2650.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generates synthetic M5 and H1 DataFrames spanning multiple days with alternating
    bull/bear swings, sweeps, breakouts, and pullbacks so both WIN and LOSS outcomes
    appear in both chronological dev and test splits.
    """
    rng = np.random.default_rng(seed)
    start_m5 = datetime(2026, 11, 20, 0, 0, 0)
    m5_ts = pd.date_range(start=start_m5, periods=n_m5, freq="5min")

    # Multi-regime sinusoidal + sawtooth wave with noise so trends reverse & trades both win and lose
    t = np.arange(n_m5, dtype=float)
    macro_wave = 18.0 * np.sin(2.0 * np.pi * t / 180.0) + 7.0 * np.sin(2.0 * np.pi * t / 47.0)
    noise = rng.normal(0.0, 1.35, size=n_m5)
    closes = base_price + macro_wave + noise
    opens = np.roll(closes, 1)
    opens[0] = base_price

    # Inject periodic liquidity sweep wicks and expansion bars
    spreads = np.abs(rng.normal(2.2, 0.9, size=n_m5)) + 0.8
    highs = np.maximum(opens, closes) + spreads * 0.65
    lows = np.minimum(opens, closes) - spreads * 0.65
    for idx in range(55, n_m5 - 10, 29):
        if idx % 2 == 0:
            highs[idx] = np.max(highs[idx - 48 : idx]) + 3.5
            closes[idx] = opens[idx] - 1.5
        else:
            lows[idx] = np.min(lows[idx - 48 : idx]) - 3.5
            closes[idx] = opens[idx] + 1.5

    vols = rng.integers(150, 900, size=n_m5).astype(float)
    df_m5 = pd.DataFrame(
        {
            "timestamp": m5_ts,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": vols,
        }
    )

    # H1 covering 80 hours before start_m5 through end of m5_ts
    h1_start = start_m5 - timedelta(hours=80)
    h1_end = m5_ts[-1].to_pydatetime()
    h1_ts = pd.date_range(start=h1_start, end=h1_end, freq="1h")
    ht = np.arange(len(h1_ts), dtype=float)
    h1_closes = base_price + 16.0 * np.sin(2.0 * np.pi * (ht - 80.0) / 15.0) + rng.normal(0.0, 0.8, size=len(h1_ts))
    h1_opens = np.roll(h1_closes, 1)
    h1_opens[0] = base_price
    df_h1 = pd.DataFrame(
        {
            "timestamp": h1_ts,
            "open": np.round(h1_opens, 2),
            "high": np.round(np.maximum(h1_opens, h1_closes) + 3.0, 2),
            "low": np.round(np.minimum(h1_opens, h1_closes) - 3.0, 2),
            "close": np.round(h1_closes, 2),
            "volume": rng.integers(800, 3000, size=len(h1_ts)).astype(float),
        }
    )
    return df_m5, df_h1


class ConstantProbCalibrator:
    """Picklable deterministic calibrator returning a fixed probability."""

    def __init__(self, prob: float):
        self.prob = float(prob)

    def predict(self, arr):
        return np.full(len(arr), self.prob, dtype=float)


_CACHED_TEMPLATE_PKG: dict | None = None


def _get_template_ensemble_pkg() -> dict:
    global _CACHED_TEMPLATE_PKG
    if _CACHED_TEMPLATE_PKG is None:
        rng = np.random.default_rng(7)
        n_samples = 60
        X = rng.normal(0.0, 1.0, size=(n_samples, len(FEATURE_COLUMNS)))
        y = np.array([1 if i < int(n_samples * 0.65) else 0 for i in range(n_samples)], dtype=int)
        rng.shuffle(y)

        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)

        xgb_clf = xgb.XGBClassifier(
            n_estimators=10, max_depth=2, learning_rate=0.1, random_state=42, eval_metric="logloss"
        )
        xgb_clf.fit(X_sc, y)

        lgb_clf = lgb.LGBMClassifier(
            n_estimators=10, max_depth=2, learning_rate=0.1, random_state=42, verbosity=-1
        )
        lgb_clf.fit(X_sc, y)

        p_raw = (xgb_clf.predict_proba(X_sc)[:, 1] * 0.55) + (lgb_clf.predict_proba(X_sc)[:, 1] * 0.45)
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(np.concatenate([[0.0], p_raw, [1.0]]), np.concatenate([[0.0], y, [1.0]]))

        _CACHED_TEMPLATE_PKG = {
            "model_type": "Dual_XGB_LGB_Purged_WalkForward",
            "xgb_model": xgb_clf,
            "lgb_model": lgb_clf,
            "calibrator": calibrator,
            "scaler": scaler,
            "feature_cols": list(FEATURE_COLUMNS),
            "metrics": {"test_roc_auc": 0.65},
            "created_at": datetime.now(timezone.utc).isoformat(),
            "train_samples": n_samples,
            "data_sha256": "synthetic_test_sha256",
        }
    return dict(_CACHED_TEMPLATE_PKG)


def build_deterministic_ensemble(model_path: Path, target_prob: float = 0.65) -> Path:
    """Persists a lightweight real XGBoost + LightGBM + IsotonicRegression ensemble dict."""
    pkg = _get_template_ensemble_pkg()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pkg, model_path)
    return model_path


def build_constant_prob_ensemble(model_path: Path, prob: float) -> Path:
    """Creates a real ensemble file with XGB+LGB+Scaler and a deterministic calibrated probability."""
    pkg = _get_template_ensemble_pkg()
    pkg["calibrator"] = ConstantProbCalibrator(prob)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pkg, model_path)
    return model_path


@pytest.fixture(scope="session")
def session_ensemble_path(tmp_path_factory) -> Path:
    return build_deterministic_ensemble(tmp_path_factory.mktemp("e2e_models") / "e2e_ensemble.pkl")


@pytest.fixture(autouse=True)
def isolated_e2e_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, session_ensemble_path: Path):
    """
    Strict hermetic isolation for every E2E test:
    - Clears .env variables and forces USE_MT5="0"
    - Redirects all file paths, singletons, and caches to tmp_path
    - Stubs network HTTP calls (requests, Yahoo, Swissquote, ForexFactory, Telegram)
    """
    env_keys = [
        "TELEGRAM_BOT_TOKEN",
        "BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "CHAT_ID",
        "TELEGRAM_ALLOWED_CHAT_IDS",
        "LIVE_ACCOUNT_EQUITY",
        "SHADOW_DEMO_EQUITY",
        "SWEEP_ONLY_MODE",
        "ENABLE_H1_CTA_SIGNALS",
        "ENABLE_M15_VWAP",
        "TELEMETRY_PULSE_INTERVAL_SEC",
        "FINNHUB_API_KEY",
    ]
    for k in env_keys:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("USE_MT5", "0")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)

    # Redirect module-level default paths before/after importing scripts
    monkeypatch.setattr(broker_adapter, "DEMO_TRADES_CSV", tmp_path / "default_demo_trades.csv")
    monkeypatch.setattr(broker_adapter, "DEMO_LEDGER_CSV", tmp_path / "default_account_ledger.csv")
    monkeypatch.setattr(signal_journal, "JOURNAL_PATH", tmp_path / "default_signal_journal.jsonl")
    monkeypatch.setattr(ml_meta_filter, "ENSEMBLE_PATH", tmp_path / "default_ensemble.pkl")

    monkeypatch.setattr(live_data, "is_terminal_process_active", lambda: False)
    live_data._SPOT_BAR_CACHE.clear()
    monkeypatch.setattr(live_data, "_WEB_SESSION", None)
    monkeypatch.setattr(macro_compass, "_MACRO_SESSION", None)

    def _blocked_network(*args, **kwargs):
        raise RuntimeError(f"Hermetic E2E test attempted unstubbed network call: args={args}")

    monkeypatch.setattr(requests, "get", _blocked_network)
    monkeypatch.setattr(requests, "post", _blocked_network)
    monkeypatch.setattr(requests.Session, "get", _blocked_network)
    monkeypatch.setattr(requests.Session, "post", _blocked_network)

    if "scripts.autonomous_live_trader" not in sys.modules:
        imp_dir = tmp_path / "_import_bootstrap"
        imp_dir.mkdir(parents=True, exist_ok=True)
        _orig_sj_init = SignalJournal.__init__
        _orig_ob_init = OctaBrokerAdapter.__init__
        with monkeypatch.context() as imp_mp:
            imp_mp.setattr(ml_meta_filter.MLMetaFilter, "_load_model", lambda self: None)
            imp_mp.setattr(
                signal_journal.SignalJournal,
                "__init__",
                lambda self, journal_file=None: _orig_sj_init(self, journal_file=imp_dir / "imp_journal.jsonl"),
            )
            imp_mp.setattr(
                broker_adapter.OctaBrokerAdapter,
                "__init__",
                lambda self, *a, csv_file=None, ledger_file=None, **kw: _orig_ob_init(
                    self,
                    *a,
                    csv_file=imp_dir / f"imp_{kw.get('mode', 'auto')}_trades.csv",
                    ledger_file=imp_dir / f"imp_{kw.get('mode', 'auto')}_ledger.csv",
                    **kw,
                ),
            )
            import scripts.autonomous_live_trader as alt
            import scripts.telegram_control_bot as tcb
            import scripts.train_master_model as tmm
    else:
        import scripts.autonomous_live_trader as alt
        import scripts.telegram_control_bot as tcb
        import scripts.train_master_model as tmm

    # Isolate autonomous_live_trader disk paths and singletons
    state_file = tmp_path / "bot_runtime_state.json"
    audit_file = tmp_path / "live_predictions_audit.jsonl"
    ens_path = session_ensemble_path
    trades_csv = tmp_path / "octa_demo_trades.csv"
    ledger_csv = tmp_path / "octa_account_ledger.csv"
    shadow_trades_csv = tmp_path / "octa_shadow_trades.csv"
    shadow_ledger_csv = tmp_path / "octa_shadow_ledger.csv"
    journal_jsonl = tmp_path / "signal_journal.jsonl"

    monkeypatch.setattr(alt, "STATE_FILE", state_file)
    monkeypatch.setattr(alt, "AUDIT_LOG_FILE", audit_file)
    monkeypatch.setattr(alt, "ENSEMBLE_PATH", ens_path)

    isolated_broker = OctaBrokerAdapter(
        initial_demo_equity=40.68,
        partial_tp1=True,
        csv_file=trades_csv,
        ledger_file=ledger_csv,
    )
    isolated_shadow_broker = OctaBrokerAdapter(
        initial_demo_equity=5000.0,
        mode="SHADOW_DEMO",
        partial_tp1=True,
        csv_file=shadow_trades_csv,
        ledger_file=shadow_ledger_csv,
    )
    isolated_journal = SignalJournal(journal_file=journal_jsonl)
    isolated_news = alt.NewsCalendarFilter()
    isolated_macro = alt.MacroCompass()
    isolated_live_news = alt.LiveNewsFeed()
    isolated_risk = RiskGovernor(
        max_risk_pct=1.0,
        max_spread_pips=35.0,
        news_filter=isolated_news,
        use_empirical_trap_hours=True,
    )
    isolated_meta = MLMetaFilter(model_path=ens_path, require_calibration=True)

    monkeypatch.setattr(alt, "broker", isolated_broker)
    monkeypatch.setattr(alt, "shadow_broker", isolated_shadow_broker)
    monkeypatch.setattr(tcb, "broker", isolated_broker)
    monkeypatch.setattr(alt, "signal_journal", isolated_journal)
    monkeypatch.setattr(alt, "news_filter", isolated_news)
    monkeypatch.setattr(alt, "macro_compass", isolated_macro)
    monkeypatch.setattr(alt, "live_news_feed", isolated_live_news)
    monkeypatch.setattr(alt, "risk_governor", isolated_risk)
    monkeypatch.setattr(alt, "meta_filter", isolated_meta)

    monkeypatch.setattr(
        alt,
        "_H1_CACHE",
        {"timestamp": 0.0, "df": None, "source": "", "spot": False},
    )
    monkeypatch.setattr(alt, "_M5_USER_CACHE", {"timestamp": 0.0, "df": None})

    orig_edge_throttle = alt.get_strategy_edge_throttle

    def _isolated_edge_throttle(strategy_name: str, journal_path: Path = journal_jsonl, window: int = 20, min_expectancy_R: float = -0.10):
        return orig_edge_throttle(strategy_name, journal_path=journal_path, window=window, min_expectancy_R=min_expectancy_R)

    monkeypatch.setattr(alt, "get_strategy_edge_throttle", _isolated_edge_throttle)

    # Stub external macro/news snapshots to avoid network
    monkeypatch.setattr(
        isolated_macro,
        "get_snapshot",
        lambda force_refresh=False: MacroSnapshot(
            dxy_price=104.20,
            dxy_change_pct=0.0,
            us10y_yield=4.25,
            us10y_change_bps=0.0,
            concordance_score=0.0,
            regime="NEUTRAL",
            summary="Neutral",
            timestamp="2026-12-02T08:35:00Z",
            is_live=False,
        ),
    )
    monkeypatch.setattr(
        isolated_news,
        "get_news_status",
        lambda current_dt=None: NewsStatus(
            is_locked=False,
            active_event=None,
            minutes_to_event=None,
            reason="CLEAR",
            summary="CLEAR",
            upcoming_events_today=[],
        ),
    )
    monkeypatch.setattr(
        isolated_live_news,
        "get_live_news",
        lambda force_refresh=False: LiveNewsSnapshot(
            headlines=[],
            gold_bias="NEUTRAL",
            source_used="STUB",
            summary="No headlines",
        ),
    )

    # Isolate train_master_model ROOT
    (tmp_path / "data/raw").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tmm, "ROOT", tmp_path)

    yield {
        "tmp_path": tmp_path,
        "alt": alt,
        "tcb": tcb,
        "tmm": tmm,
        "broker": isolated_broker,
        "shadow_broker": isolated_shadow_broker,
        "journal": isolated_journal,
        "risk_governor": isolated_risk,
        "meta_filter": isolated_meta,
        "ensemble_path": ens_path,
    }
    live_data._SPOT_BAR_CACHE.clear()
