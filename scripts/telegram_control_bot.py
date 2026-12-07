from __future__ import annotations

"""
VIP Interactive Telegram Trading Bot for @AMARREDDYBOT.
Unified with 24/7 Master Production Engine:
- Instant Next-Trade Signals with Exact Entry, Stop Loss, TP1, TP2, and Lot Size
- Institutional Pre-Sweep Liquidity Pool Watchlist (BSL & SSL)
- Session Timing Windows (UTC & IST) and Dynamic Sweep Arrival ETA
- Exclusive Liquidity Sweep Strategy (Generic chop trades 100% muted)
"""

import logging
import os
import sys
import time
from pathlib import Path
import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.live_data import fetch_live_candles
from scripts.autonomous_live_trader import (
    ProductionRuntimeManager,
    analyze_with_6_master_upgrades,
    format_card,
    format_macro_card,
    format_news_card,
    format_liquidity_card,
    format_pnl_card,
    format_telemetry_pulse,
    get_allowed_telegram_chat_ids,
    _normalize_telegram_chat_id,
    get_institutional_keyboard,
    get_fast_m5,
    broker,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("TelegramVIPBot")


def handle_vip_update(
    update: dict,
    base_url: str,
    mgr: ProductionRuntimeManager,
    allowed_chat_ids: set[str] | None = None,
) -> bool:
    """Process a single Telegram VIP update after verifying chat_id against the fail-closed allowlist."""
    if not isinstance(update, dict):
        return False

    if allowed_chat_ids is None:
        allowed_ids = get_allowed_telegram_chat_ids()
    else:
        allowed_ids = {
            norm
            for cid in allowed_chat_ids
            if (norm := _normalize_telegram_chat_id(cid))
        }

    # 1. Handle Inline Button Clicks
    if "callback_query" in update:
        cq = update.get("callback_query") or {}
        cq_id = cq.get("id")
        chat_obj = (cq.get("message") or {}).get("chat") or {}
        raw_chat_id = chat_obj.get("id")
        chat_id_str = _normalize_telegram_chat_id(raw_chat_id)
        c_data = cq.get("data", "")

        if not chat_id_str or chat_id_str not in allowed_ids:
            logger.warning("Unauthorized VIP Telegram callback_query rejected from chat_id=%r", raw_chat_id)
            return False

        if cq_id is not None:
            try:
                requests.post(
                    f"{base_url}/answerCallbackQuery",
                    json={"callback_query_id": cq_id, "cache_time": 1},
                    timeout=2,
                )
            except Exception:
                pass

        mgr.state = mgr.load_state()
        df = get_fast_m5()
        setup = analyze_with_6_master_upgrades(df, mgr)

        if c_data == "cmd_signal":
            send_msg(base_url, raw_chat_id, format_card(setup, "INSTANT MASTER SETUP"), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_pulse":
            send_msg(base_url, raw_chat_id, format_telemetry_pulse(setup, broker, mgr), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_liquidity":
            send_msg(base_url, raw_chat_id, format_liquidity_card(setup.get("watchlist", {})), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_macro":
            send_msg(base_url, raw_chat_id, format_macro_card(setup.get("macro_snapshot")), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_news":
            send_msg(base_url, raw_chat_id, format_news_card(setup.get("news_status"), setup.get("live_news")), reply_markup=get_institutional_keyboard())
        elif c_data == "cmd_pnl":
            send_msg(base_url, raw_chat_id, format_pnl_card(broker, mgr), reply_markup=get_institutional_keyboard())
        return True

    # 2. Handle Text Commands
    msg = update.get("message") or {}
    if not msg:
        return False
    chat_obj = msg.get("chat") or {}
    raw_chat_id = chat_obj.get("id")
    chat_id_str = _normalize_telegram_chat_id(raw_chat_id)

    if not chat_id_str or chat_id_str not in allowed_ids:
        logger.warning("Unauthorized VIP Telegram message rejected from chat_id=%r", raw_chat_id)
        return False

    text = (msg.get("text") or "").strip()
    if not text:
        return False

    cmd = text.lower()
    df = get_fast_m5()
    setup = analyze_with_6_master_upgrades(df, mgr)

    if cmd.startswith("/start"):
        reply = (
            "👑 *VIP XAUUSD JPMorgan Institutional Desk Online!*\n\n"
            "Upgraded with Macro Compass (DXY & US10Y), News Blackout & HTF Pools.\n\n"
            "Tap the quick buttons below or use commands:\n"
            "⚡ `/trade` or `/signal` - Live Institutional Liquidity Setup & Arrival ETA\n"
            "🧭 `/macro` - DXY & US 10Y Yield Concordance Regime\n"
            "📅 `/news` - High-Impact Red-Folder Economic Calendar\n"
            "🎯 `/liquidity` - PDH, PDL, PWH, PWL & Resting Stop-Run Pools\n"
            "📈 `/pnl` - Verified Win Rate & Performance Summary\n"
            "📊 `/status` - Current Market Regime & Killzone\n"
            "ℹ️ `/help` - Rules of engagement and execution guide"
        )
        send_msg(base_url, raw_chat_id, reply, reply_markup=get_institutional_keyboard())
        send_msg(base_url, raw_chat_id, format_card(setup, "LIVE MARKET SETUP"), reply_markup=get_institutional_keyboard())

    elif any(cmd.startswith(c) for c in ["/prediction", "/predict", "/signal", "/trade", "/next", "/entry"]):
        reply = format_card(setup, "INSTANT MASTER SETUP")
        send_msg(base_url, raw_chat_id, reply, reply_markup=get_institutional_keyboard())

    elif cmd.startswith("/macro"):
        reply = format_macro_card(setup.get("macro_snapshot"))
        send_msg(base_url, raw_chat_id, reply, reply_markup=get_institutional_keyboard())

    elif cmd.startswith("/news"):
        reply = format_news_card(setup.get("news_status"), setup.get("live_news"))
        send_msg(base_url, raw_chat_id, reply, reply_markup=get_institutional_keyboard())

    elif cmd.startswith("/liquidity"):
        reply = format_liquidity_card(setup.get("watchlist", {}))
        send_msg(base_url, raw_chat_id, reply, reply_markup=get_institutional_keyboard())

    elif cmd.startswith("/pnl"):
        reply = format_pnl_card(broker, mgr)
        send_msg(base_url, raw_chat_id, reply, reply_markup=get_institutional_keyboard())

    elif cmd.startswith("/status") or cmd.startswith("/bias"):
        reply = format_card(setup, "LIVE MARKET PULSE")
        send_msg(base_url, raw_chat_id, reply, reply_markup=get_institutional_keyboard())

    elif cmd.startswith("/help"):
        reply = (
            "📖 *JPMorgan Institutional Execution Rules:*\n\n"
            "1. **Exclusive Liquidity Sweeps**: We ONLY trade confirmed sweeps of resting high/low liquidity pools.\n"
            "2. **Macro Concordance Alignment**: Gold shorts are prohibited during strong dollar/yield sell-offs.\n"
            "3. **Strict News Blackout**: Stand aside 30 minutes before and after Tier-1 USD news events.\n"
            "4. **Volatility-Targeted Sizing**: Lot sizes dynamically scale down when ATR spikes.\n"
            "5. **TP1 De-Risking**: Close 50% at TP1 and advance SL to Entry (Break-Even).\n"
            "6. **Strict 1.0% Risk Ceiling**: Capital is never risked above 1.0% per trade."
        )
        send_msg(base_url, raw_chat_id, reply, reply_markup=get_institutional_keyboard())

    return True


def run_telegram_vip_bot():
    token = os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("BOT_TOKEN")
    if not token:
        print("[!] Error: TELEGRAM_BOT_TOKEN is not set in .env")
        return

    allowed_chat_ids = get_allowed_telegram_chat_ids()
    if not allowed_chat_ids:
        logger.warning(
            "No allowed Telegram chat IDs configured (TELEGRAM_ALLOWED_CHAT_IDS / TELEGRAM_CHAT_ID / CHAT_ID); "
            "all inbound VIP updates will be rejected (fail-closed)."
        )

    mgr = ProductionRuntimeManager()
    last_update_id = 0
    base_url = f"https://api.telegram.org/bot{token}"

    print(f"[*] Starting Telegram VIP Institutional Trading Desk for @AMARREDDYBOT...")

    while True:
        try:
            url = f"{base_url}/getUpdates?offset={last_update_id + 1}&timeout=1"
            resp = requests.get(url, timeout=5).json()
            if not resp.get("ok"):
                time.sleep(1)
                continue

            current_allowed = get_allowed_telegram_chat_ids()
            for update in resp.get("result", []):
                last_update_id = update["update_id"]
                handle_vip_update(
                    update=update,
                    base_url=base_url,
                    mgr=mgr,
                    allowed_chat_ids=current_allowed,
                )

        except Exception as exc:
            logger.error("Polling error: %s", exc)
            time.sleep(3)


def send_msg(base_url: str, chat_id: int | str, text: str, reply_markup: dict | None = None):
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    for attempt in range(3):
        try:
            r = requests.post(f"{base_url}/sendMessage", json=payload, timeout=10)
            if r.status_code == 200:
                return True
            if r.status_code == 400:
                plain_payload = {"chat_id": chat_id, "text": text}
                if reply_markup is not None:
                    plain_payload["reply_markup"] = reply_markup
                r2 = requests.post(f"{base_url}/sendMessage", json=plain_payload, timeout=10)
                return r2.status_code == 200
        except Exception as e:
            logger.warning("send_msg retry %d/3 error: %s", attempt + 1, e)
        time.sleep(1.0 * (attempt + 1))
    return False


if __name__ == "__main__":
    run_telegram_vip_bot()

