from __future__ import annotations

"""
High-Impact Economic News Filter & Red Folder Lockout.

Protects against catastrophic slippage and spread spikes during:
- Non-Farm Payrolls (NFP)
- Consumer Price Index (CPI)
- Federal Reserve Interest Rate Decisions (FOMC)
- Core PPI, Retail Sales, and GDP
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from zoneinfo import ZoneInfo
import requests

logger = logging.getLogger(__name__)
TZ_NY = ZoneInfo("America/New_York")

_TIER_ORDER = {"TIER_1A": 4, "TIER_1B": 3, "TIER_1C": 2, "TIER_2": 1}


def classify_news_event_tier(title: str) -> tuple[str, int, int, str]:
    """Return (tier, pre_min, post_min, veto_reason_code) for a USD event title."""
    t = (title or "").lower()
    if any(k in t for k in ("fomc", "federal funds rate", "fed press conference", "fomc statement", "fomc economic projections")):
        return "TIER_1A", 30, 60, "NEWS_BLACKOUT_TIER1A_FOMC"
    if any(k in t for k in ("non-farm", "nonfarm", "nfp", "unemployment rate")):
        return "TIER_1B", 30, 45, "NEWS_BLACKOUT_TIER1B_NFP"
    if any(k in t for k in ("cpi", "core cpi", "core pce", "pce price index")):
        return "TIER_1C", 15, 30, "NEWS_BLACKOUT_TIER1C_CPI"
    return "TIER_2", 15, 30, "NEWS_BLACKOUT_TIER2"


@dataclass
class NewsStatus:
    is_locked: bool
    active_event: str | None
    minutes_to_event: float | None
    reason: str
    summary: str
    upcoming_events_today: list[dict]
    tier: str | None = None
    veto_reason_code: str | None = None
    calendar_stale: bool = False


class NewsCalendarFilter:
    def __init__(
        self,
        lockout_before_min: int = 30,
        lockout_after_min: int = 30,
        lockout_minutes: int | None = None,
        tiered_blackouts: bool = True,
    ):
        self._explicit_lockout = lockout_minutes is not None
        if lockout_minutes is not None:
            self.lockout_before = lockout_minutes
            self.lockout_after = lockout_minutes
        else:
            self.lockout_before = lockout_before_min
            self.lockout_after = lockout_after_min
        self.tiered_blackouts = tiered_blackouts
        self.cached_events: list[dict] = []
        self.last_fetch_time: datetime | None = None
        self.last_fetch_attempt_time: datetime | None = None
        self.last_successful_fetch: datetime | None = None

    def fetch_high_impact_news(self) -> list[dict]:
        """Fetches upcoming high-impact USD economic events."""
        now = datetime.now(timezone.utc)
        self.last_fetch_attempt_time = now
        try:
            url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                events = resp.json()
                high_impact_usd = [
                    e for e in events
                    if e.get("country") == "USD" and e.get("impact") in ["High", "Holiday"]
                ]
                self.cached_events = high_impact_usd
                self.last_fetch_time = now
                self.last_successful_fetch = now
                return high_impact_usd
        except Exception as exc:
            logger.debug("Could not fetch remote economic calendar: %s. Using cached/heuristic rules.", exc)
        return self.cached_events

    def get_news_status(self, current_dt: datetime | None = None) -> NewsStatus:
        """
        Evaluates full economic calendar status and returns structured NewsStatus.
        """
        now = current_dt or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        else:
            now = now.astimezone(timezone.utc)

        # Refresh cache hourly; enforce 300s negative-cache cooldown when failed & empty
        needs_refresh = (
            self.last_fetch_time is None
            or (now - self.last_fetch_time).total_seconds() > 3600
        )
        attempt_recent = (
            self.last_fetch_attempt_time is not None
            and (now - self.last_fetch_attempt_time).total_seconds() < 300
        )
        if not self.cached_events:
            if not attempt_recent and (self.last_fetch_time is None or needs_refresh):
                self.fetch_high_impact_news()
        elif needs_refresh and not attempt_recent:
            self.fetch_high_impact_news()

        upcoming_today = []
        now_date_str = now.strftime("%Y-%m-%d")

        is_locked = False
        active_event = None
        min_diff = None
        lockout_reason = ""
        active_tier = None
        active_code = None

        for event in self.cached_events:
            date_str = event.get("date")
            if not date_str:
                continue
            try:
                event_dt = datetime.fromisoformat(date_str)
                if event_dt.tzinfo is None:
                    event_dt = event_dt.replace(tzinfo=timezone.utc)
                else:
                    event_dt = event_dt.astimezone(timezone.utc)
                event_ist = event_dt + timedelta(hours=5, minutes=30)
                title = event.get("title", "High-Impact USD News")
                tier, tier_pre, tier_post, tier_code = classify_news_event_tier(title)

                if event_dt.strftime("%Y-%m-%d") == now_date_str:
                    upcoming_today.append({
                        "title": title,
                        "time_utc": event_dt.strftime("%H:%M UTC"),
                        "time_ist": event_ist.strftime("%H:%M IST"),
                        "impact": event.get("impact", "High"),
                        "tier": tier,
                        "forecast": event.get("forecast", ""),
                        "previous": event.get("previous", ""),
                    })

                diff_min = (event_dt - now).total_seconds() / 60.0
                if self.tiered_blackouts and not self._explicit_lockout:
                    pre_win = max(tier_pre, self.lockout_before) if tier in ("TIER_1A", "TIER_1B") else tier_pre
                    post_win = tier_post
                else:
                    pre_win = self.lockout_before
                    post_win = self.lockout_after

                if -post_win < diff_min <= pre_win:
                    if (
                        not is_locked
                        or _TIER_ORDER.get(tier, 0) > _TIER_ORDER.get(active_tier or "", 0)
                    ):
                        is_locked = True
                        active_event = title
                        min_diff = round(diff_min, 1)
                        active_tier = tier
                        active_code = tier_code
                        lockout_reason = (
                            f"NEWS LOCKOUT ({tier}): {active_event} at "
                            f"{event_dt.strftime('%H:%M UTC')} / {event_ist.strftime('%H:%M IST')} "
                            f"(In {diff_min:.0f}m)"
                        )
            except Exception:
                continue

        # DST-Aware Heuristic Fallback ONLY when remote calendar is empty/unavailable
        if not is_locked and not self.cached_events:
            now_et = now.astimezone(TZ_NY)
            et_hm = now_et.hour * 60 + now_et.minute
            if (8 * 60 + 15) <= et_hm <= (8 * 60 + 45):
                is_locked = True
                active_event = "08:30 AM ET US Major Data Release (Fallback)"
                min_diff = round((8 * 60 + 30) - et_hm, 1)
                active_tier = "TIER_1B"
                active_code = "NEWS_BLACKOUT_TIER1B_NFP"
                lockout_reason = "HEURISTIC NEWS WINDOW (ET): 08:30 AM ET US Major Data Release (CPI/NFP/PPI)."
            elif now_et.weekday() == 2 and (13 * 60 + 30) <= et_hm <= (15 * 60):
                is_locked = True
                active_event = "02:00 PM ET FOMC Rate Decision (Fallback)"
                min_diff = round((14 * 60) - et_hm, 1)
                active_tier = "TIER_1A"
                active_code = "NEWS_BLACKOUT_TIER1A_FOMC"
                lockout_reason = "HEURISTIC NEWS WINDOW (ET): 02:00 PM ET FOMC Rate Decision Window."

        ref_fetch = self.last_successful_fetch or self.last_fetch_time
        calendar_stale = (
            ref_fetch is None
            or (now - ref_fetch).total_seconds() > 3600
        )
        if calendar_stale and not is_locked:
            is_locked = True
            active_event = "Economic calendar unavailable or stale"
            active_tier = "TIER_1A"
            active_code = "NEWS_BLACKOUT_STALE_CALENDAR"
            lockout_reason = "NEWS BLACKOUT: Calendar has no successful fetch within the last hour."

        if is_locked:
            summary = f"🔴 *News Blackout*: `ACTIVE` ({active_event} | {lockout_reason})"
        else:
            event_count = len(upcoming_today)
            summary = f"🟢 *News Blackout*: `CLEAR` ({event_count} high-impact USD events today)"

        return NewsStatus(
            is_locked=is_locked,
            active_event=active_event,
            minutes_to_event=min_diff,
            reason=lockout_reason if is_locked else "Clear of high-impact news events.",
            summary=summary,
            upcoming_events_today=upcoming_today,
            tier=active_tier,
            veto_reason_code=active_code,
            calendar_stale=calendar_stale,
        )

    def is_news_lockout(self, current_dt: datetime | None = None) -> tuple[bool, str]:
        """
        Backward-compatible check returning (is_locked, reason).
        """
        status = self.get_news_status(current_dt)
        return status.is_locked, status.reason
