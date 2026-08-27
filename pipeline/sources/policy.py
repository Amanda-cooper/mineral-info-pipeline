"""Policy adapters: Australia DISR Critical Minerals + China Rare Earth Group."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from pipeline import config
from pipeline.models import RawItem
from pipeline.sources.base import BaseSource

_POLICY_TOPICS = [
    ("lithium", "lithium"), ("rare earth", "rare_earth"),
    ("critical minerals", "critical_minerals"), ("稀土", "rare_earth"),
    ("储备", "stockpile"), ("export", "export"), ("出口", "export"),
]

_DATE_RE = re.compile(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})")


def _classify_topic(text: str) -> str:
    t = text.lower()
    for keyword, topic in _POLICY_TOPICS:
        if keyword in t:
            return topic
    return "other"


def _extract_date(text: str) -> str:
    m = _DATE_RE.search(text or "")
    if not m:
        return ""
    y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
    return f"{y}-{mo:02d}-{d:02d}"


def _strip_html(html: str) -> str:
    return BeautifulSoup(html or "", "lxml").get_text(" ", strip=True)


def _stale(published: str, cutoff: datetime) -> bool:
    """True if a parseable `YYYY-MM-DD` date falls before the retention cutoff."""
    if not published:
        return False
    try:
        return datetime.fromisoformat(published).replace(tzinfo=timezone.utc) < cutoff
    except ValueError:
        return False


class DisrSource(BaseSource):
    source_type = "policy"
    source = "disr"

    def __init__(self, fetcher=None, list_url=config.DISR_LIST_URL,
                 since_days=config.SINCE_DAYS, clock=None):
        super().__init__(fetcher)
        self.list_url = list_url
        self.since_days = since_days
        self._now = clock or (lambda: datetime.now(timezone.utc))

    def fetch(self) -> list[RawItem]:
        html = self.fetcher.get(self.list_url)
        soup = BeautifulSoup(html, "lxml")
        cutoff = self._now() - timedelta(days=self.since_days)
        items: list[RawItem] = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            text = a.get_text(" ", strip=True)
            if not text or not re.search(r"critical|lithium|rare earth|export", text, re.I):
                continue
            url = urljoin(self.list_url, href)
            detail = ""
            try:
                detail = _strip_html(self.fetcher.get(url))
            except Exception:
                detail = text
            published = _extract_date(text)
            if _stale(published, cutoff):
                continue
            meta = {
                "country": "australia",
                "topic": _classify_topic(f"{text} {detail}"),
                "effective_date": _extract_date(detail) or "",
            }
            items.append(RawItem(
                source_type=self.source_type, source=self.source, title=text,
                content=detail or text, published_at=published, url=url, lang="en",
                meta=meta,
            ))
        return items


class ChinaRareEarthSource(BaseSource):
    source_type = "policy"
    source = "china_rare_earth"

    def __init__(self, fetcher=None, list_url=config.CHINA_RE_LIST_URL,
                 since_days=config.SINCE_DAYS, clock=None):
        super().__init__(fetcher)
        self.list_url = list_url
        self.since_days = since_days
        self._now = clock or (lambda: datetime.now(timezone.utc))

    def fetch(self) -> list[RawItem]:
        html = self.fetcher.get(self.list_url)
        soup = BeautifulSoup(html, "lxml")
        cutoff = self._now() - timedelta(days=self.since_days)
        items: list[RawItem] = []
        for a in soup.find_all("a", href=True):
            text = a.get_text(" ", strip=True)
            if not text or not re.search(r"稀土|出口|储备|政策|公告", text):
                continue
            url = urljoin(self.list_url, a["href"])
            # Date from the sibling <span> following the anchor.
            sib = a.find_next_sibling("span")
            date_text = sib.get_text(" ", strip=True) if sib else a.parent.get_text(" ", strip=True)
            published = _extract_date(date_text)
            if _stale(published, cutoff):
                continue
            meta = {"country": "china", "topic": _classify_topic(text),
                    "effective_date": _extract_date(date_text)}
            items.append(RawItem(
                source_type=self.source_type, source=self.source, title=text,
                content=text, published_at=published, url=url, lang="zh", meta=meta,
            ))
        return items
