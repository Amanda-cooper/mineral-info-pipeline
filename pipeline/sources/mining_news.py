"""mining.com RSS + article full-text + keyword-based structured extraction."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import feedparser
from bs4 import BeautifulSoup

from pipeline import config
from pipeline.models import RawItem
from pipeline.sources.base import BaseSource


def _strip_html(html: str) -> str:
    return BeautifulSoup(html or "", "lxml").get_text(" ", strip=True)


def _extract_meta(text: str) -> dict:
    t = text.lower()
    return {
        "companies": [c for c in config.COMPANIES if c in t],
        "commodities": [c for c in config.COMMODITIES if c in t],
        "regions": [r for r in config.REGIONS if r in t],
    }


class MiningNewsSource(BaseSource):
    source_type = "news"
    source = "mining.com"

    def __init__(self, fetcher=None, rss_url=config.MINING_RSS_URL,
                 since_days=config.SINCE_DAYS, max_items=250, clock=None):
        super().__init__(fetcher)
        self.rss_url = rss_url
        self.since_days = since_days
        self.max_items = max_items
        self._now = clock or (lambda: datetime.now(timezone.utc))

    def _fetch_full_text(self, url: str) -> str:
        try:
            html = self.fetcher.get(url)
        except Exception:
            return ""
        soup = BeautifulSoup(html, "lxml")
        for sel in (".td-post-content", "article", ".entry-content", "main"):
            node = soup.select_one(sel)
            if node:
                return node.get_text(" ", strip=True)
        return ""

    def fetch(self) -> list[RawItem]:
        xml = self.fetcher.get(self.rss_url)
        feed = feedparser.parse(xml)
        cutoff = self._now() - timedelta(days=self.since_days)
        items: list[RawItem] = []
        for entry in feed.entries[: self.max_items]:
            title = (entry.get("title") or "").strip()
            link = entry.get("link") or ""
            summary = _strip_html(entry.get("summary") or entry.get("description") or "")
            published = ""
            if entry.get("published_parsed"):
                published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc).isoformat()
            if published:
                try:
                    if datetime.fromisoformat(published) < cutoff:
                        continue
                except ValueError:
                    pass
            content = self._fetch_full_text(link) or summary
            if not title and not content:
                continue
            meta = _extract_meta(f"{title} {content} {summary}")
            items.append(RawItem(
                source_type=self.source_type, source=self.source, title=title,
                content=content or summary, published_at=published, url=link,
                meta=meta,
            ))
        return items
