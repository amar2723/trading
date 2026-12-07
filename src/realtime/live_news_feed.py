"""
Live Breaking News Feed (Zero-Key RSS + Optional Finnhub API).

Fetches real-time Gold / XAUUSD / USD / Federal Reserve headlines with exact
UTC and IST timestamps, classifies directional Gold bias and volatility alerts,
and caches responses to respect rate limits.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import List, Optional

logger = logging.getLogger("LiveNewsFeed")

IST_OFFSET = timedelta(hours=5, minutes=30)

GOOGLE_NEWS_GOLD_RSS = (
    "https://news.google.com/rss/search?"
    "q=XAUUSD+OR+%22gold+price%22+OR+%22Federal+Reserve%22+when:1d"
    "&hl=en-US&gl=US&ceid=US:en"
)
FXSTREET_RSS = "https://www.fxstreet.com/rss/news"

BULLISH_GOLD_KEYWORDS = (
    "gold rises",
    "gold surges",
    "gold rallies",
    "gold climbs",
    "gold jumps",
    "gold gains",
    "safe haven",
    "safe-haven",
    "rate cut",
    "dovish",
    "dollar falls",
    "dollar weakens",
    "dollar drops",
    "yields fall",
    "geopolitical",
    "war",
    "missile",
    "conflict",
    "recession",
)

BEARISH_GOLD_KEYWORDS = (
    "gold falls",
    "gold drops",
    "gold slides",
    "gold slips",
    "gold retreats",
    "gold declines",
    "rate hike",
    "hawkish",
    "dollar rises",
    "dollar strengthens",
    "dollar rallies",
    "yields surge",
    "yields rise",
    "strong payrolls",
)

VOLATILITY_ALERT_KEYWORDS = (
    "emergency",
    "breaking",
    "war",
    "missile",
    "tariff",
    "fomc",
    "powell",
    "rate cut",
    "rate hike",
    "nfp",
    "payrolls",
    "cpi",
    "inflation",
    "surge",
    "plunge",
    "crash",
)

RELEVANCE_KEYWORDS = (
    "gold",
    "xau",
    "federal reserve",
    "fed",
    "fomc",
    "powell",
    "us dollar",
    "usd",
    "dxy",
    "treasury",
    "yield",
    "inflation",
    "cpi",
    "nfp",
    "payroll",
    "jobs",
    "tariff",
)


@dataclass
class BreakingHeadline:
    title: str
    source: str
    published_utc: str
    published_ist: str
    age_minutes: float
    sentiment: str
    url: str = ""


@dataclass
class LiveNewsSnapshot:
    headlines: List[BreakingHeadline] = field(default_factory=list)
    gold_bias: str = "NEUTRAL"
    risk_alert: bool = False
    source_used: str = "UNAVAILABLE"
    fetched_at_utc: str = ""
    summary: str = "📰 *Live Headlines*: Unavailable"


def _classify_headline(title: str, age_minutes: float) -> tuple[str, bool]:
    """Return (sentiment, is_volatility_alert) for a headline."""
    lower = title.lower()
    bull_hits = sum(1 for kw in BULLISH_GOLD_KEYWORDS if kw in lower)
    bear_hits = sum(1 for kw in BEARISH_GOLD_KEYWORDS if kw in lower)
    is_alert = age_minutes <= 60.0 and any(kw in lower for kw in VOLATILITY_ALERT_KEYWORDS)

    if bull_hits > bear_hits:
        return "BULLISH_GOLD", is_alert
    if bear_hits > bull_hits:
        return "BEARISH_GOLD", is_alert
    if is_alert:
        return "RISK_ALERT", True
    return "NEUTRAL", False


def _is_relevant(title: str) -> bool:
    lower = title.lower()
    return any(kw in lower for kw in RELEVANCE_KEYWORDS)


class LiveNewsFeed:
    """
    Real-time financial headline aggregator for XAUUSD & USD Macro.
    Uses Finnhub API automatically when FINNHUB_API_KEY is set, and falls
    back to zero-key Google News Gold/Fed RSS + FXStreet RSS.
    """

    def __init__(
        self,
        cache_minutes: int = 10,
        max_items: int = 5,
        finnhub_api_key: Optional[str] = None,
    ):
        self.cache_minutes = cache_minutes
        self.max_items = max_items
        self.finnhub_api_key = finnhub_api_key or os.environ.get("FINNHUB_API_KEY", "").strip()
        self._cached_snapshot: Optional[LiveNewsSnapshot] = None
        self._last_fetch: Optional[datetime] = None

    def _fetch_finnhub(self, now_utc: datetime) -> List[tuple[datetime, str, str, str]]:
        if not self.finnhub_api_key:
            return []
        url = f"https://finnhub.io/api/v1/news?category=forex&token={self.finnhub_api_key}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out: List[tuple[datetime, str, str, str]] = []
        for item in data:
            title = str(item.get("headline") or "").strip()
            if not title or not _is_relevant(title):
                continue
            ts = item.get("datetime")
            if not ts:
                continue
            dt_utc = datetime.fromtimestamp(float(ts), tz=timezone.utc)
            src = str(item.get("source") or "Finnhub").strip()
            link = str(item.get("url") or "").strip()
            out.append((dt_utc, title, src, link))
        return out

    def _fetch_rss(self, url: str, default_source: str) -> List[tuple[datetime, str, str, str]]:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        out: List[tuple[datetime, str, str, str]] = []
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not title or not pub_raw:
                continue
            try:
                dt = parsedate_to_datetime(pub_raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)
            except Exception:
                continue
            src_el = item.find("source")
            src_name = (src_el.text.strip() if src_el is not None and src_el.text else default_source)
            out.append((dt, title, src_name, link))
        return out

    def parse_raw_articles(
        self,
        raw_articles: List[tuple[datetime, str, str, str]],
        now_utc: datetime,
        source_used: str,
    ) -> LiveNewsSnapshot:
        """Convert raw (dt_utc, title, source, url) tuples into a scored LiveNewsSnapshot."""
        seen_titles: set[str] = set()
        headlines: List[BreakingHeadline] = []
        bull_count = 0
        bear_count = 0
        any_alert = False

        # Sort newest first
        sorted_items = sorted(raw_articles, key=lambda x: x[0], reverse=True)
        for dt_utc, title, src, link in sorted_items:
            if dt_utc.tzinfo is None:
                dt_utc = dt_utc.replace(tzinfo=timezone.utc)
            else:
                dt_utc = dt_utc.astimezone(timezone.utc)

            norm_key = " ".join(title.lower().split())[:70]
            if norm_key in seen_titles:
                continue
            seen_titles.add(norm_key)

            diff_sec = (now_utc - dt_utc).total_seconds()
            if diff_sec < 0:
                continue  # Headline is from after now_utc (e.g. historical replay)
            age_min = diff_sec / 60.0
            sentiment, is_alert = _classify_headline(title, age_min)
            if sentiment == "BULLISH_GOLD":
                bull_count += 1
            elif sentiment == "BEARISH_GOLD":
                bear_count += 1
            if is_alert:
                any_alert = True

            dt_ist = dt_utc + IST_OFFSET
            headlines.append(
                BreakingHeadline(
                    title=title,
                    source=src,
                    published_utc=dt_utc.strftime("%Y-%m-%d %H:%M UTC"),
                    published_ist=dt_ist.strftime("%Y-%m-%d %H:%M IST"),
                    age_minutes=round(age_min, 1),
                    sentiment=sentiment,
                    url=link,
                )
            )
            if len(headlines) >= self.max_items:
                break

        if bull_count > bear_count:
            gold_bias = "BULLISH"
        elif bear_count > bull_count:
            gold_bias = "BEARISH"
        elif bull_count > 0 and bear_count > 0:
            gold_bias = "MIXED"
        else:
            gold_bias = "NEUTRAL"

        if headlines:
            top = headlines[0]
            alert_prefix = "🚨 " if any_alert else "📰 "
            summary = (
                f"{alert_prefix}*Live Headlines* ({gold_bias}): "
                f"`{top.published_ist}` — {top.title[:95]}"
            )
        else:
            summary = "📰 *Live Headlines*: No recent Gold/USD headlines."

        return LiveNewsSnapshot(
            headlines=headlines,
            gold_bias=gold_bias,
            risk_alert=any_alert,
            source_used=source_used,
            fetched_at_utc=now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            summary=summary,
        )

    def get_live_news(
        self,
        now_utc: Optional[datetime] = None,
        force_refresh: bool = False,
    ) -> LiveNewsSnapshot:
        """Fetch and cache live breaking Gold/USD/Macro headlines."""
        if now_utc is None:
            now_utc = datetime.now(timezone.utc)

        if (
            not force_refresh
            and self._cached_snapshot is not None
            and self._last_fetch is not None
            and self._cached_snapshot.source_used != "UNAVAILABLE"
            and (now_utc - self._last_fetch) < timedelta(minutes=self.cache_minutes)
        ):
            # Recompute age_minutes and risk_alert dynamically against now_utc
            any_alert = False
            for h in self._cached_snapshot.headlines:
                try:
                    pub_dt = datetime.strptime(h.published_utc, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
                    diff_sec = (now_utc - pub_dt).total_seconds()
                    if diff_sec < 0:
                        continue
                    age_min = diff_sec / 60.0
                    h.age_minutes = round(age_min, 1)
                    _, is_alert = _classify_headline(h.title, age_min)
                    if is_alert:
                        any_alert = True
                except Exception:
                    continue
            self._cached_snapshot.risk_alert = any_alert
            return self._cached_snapshot

        raw: List[tuple[datetime, str, str, str]] = []
        source_used = "UNAVAILABLE"

        # 1. Optional Finnhub API (if FINNHUB_API_KEY is configured)
        if self.finnhub_api_key:
            try:
                raw.extend(self._fetch_finnhub(now_utc))
                if raw:
                    source_used = "FINNHUB"
            except Exception as e:
                logger.warning("Finnhub news fetch failed: %s", e)

        # 2. Zero-key Google News (XAUUSD / Gold / Fed) + FXStreet RSS
        rss_sources = [
            (GOOGLE_NEWS_GOLD_RSS, "Google News"),
            (FXSTREET_RSS, "FXStreet"),
        ]
        for rss_url, label in rss_sources:
            try:
                items = self._fetch_rss(rss_url, label)
                if label == "FXStreet":
                    items = [it for it in items if _is_relevant(it[1])]
                if items:
                    raw.extend(items)
                    if source_used == "UNAVAILABLE":
                        source_used = "RSS_AGGREGATOR"
                    elif source_used == "FINNHUB":
                        source_used = "FINNHUB+RSS"
            except Exception as e:
                logger.warning("%s RSS fetch failed: %s", label, e)

        snapshot = self.parse_raw_articles(raw, now_utc, source_used)
        if snapshot.source_used != "UNAVAILABLE":
            self._cached_snapshot = snapshot
            self._last_fetch = now_utc
        return snapshot
