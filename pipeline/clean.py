"""Normalize RawItem -> Document: HTML stripping, date/language normalization, id assignment."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from bs4 import BeautifulSoup

from pipeline.models import Document, RawItem, build_id

_CJK_RE = re.compile(r"[一-鿿]")


def strip_html(html: str) -> str:
    if not html:
        return ""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    return " ".join(soup.get_text(" ", strip=True).split())


def normalize_date(s: str) -> str:
    if not s:
        return ""
    s = s.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s, fmt)
            # Naive formats ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d") are UTC, not
            # machine-local: attach UTC directly rather than shifting via
            # astimezone (which is off-by-a-day on a UTC+8 host).
            dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
            return dt.isoformat()
        except ValueError:
            continue
    try:
        return parsedate_to_datetime(s).astimezone(timezone.utc).isoformat()
    except (ValueError, TypeError):
        pass
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return m.group(0)
    return ""


def detect_lang(text: str) -> str:
    if not text:
        return "en"
    cjk = len(_CJK_RE.findall(text))
    return "zh" if cjk > max(2, len(text) * 0.05) else "en"


def clean_item(raw: RawItem) -> Document:
    content = strip_html(raw.content)
    title = " ".join((raw.title or "").split())
    published = normalize_date(raw.published_at)
    # Always re-detect from content: price adapters hardcode lang="en" even
    # for Chinese SHFE/Mysteel rows, so raw.lang cannot be trusted as an override.
    lang = detect_lang(f"{title} {content}")
    meta = raw.meta or {}
    return Document(
        id=build_id(raw),
        source_type=raw.source_type,
        source=raw.source,
        title=title,
        content=content,
        published_at=published,
        url=raw.url,
        lang=lang,
        meta=meta,
    )
