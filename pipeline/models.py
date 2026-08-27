"""Core data types and id/hash helpers shared across the pipeline."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field


class SourceError(RuntimeError):
    """Raised when a source cannot be fetched or parsed."""


@dataclass
class RawItem:
    """A raw, un-normalized item emitted by a source adapter."""

    source_type: str  # news | policy | price
    source: str       # mining.com | disr | china_rare_earth | lme | shfe | mysteel
    title: str
    content: str
    published_at: str = ""  # raw date string, normalized later in clean.py
    url: str = ""
    lang: str = ""          # empty -> detected in clean.py
    meta: dict = field(default_factory=dict)


@dataclass
class Document:
    """A cleaned, validated, de-duplication-ready record."""

    id: str
    source_type: str
    source: str
    title: str
    content: str
    published_at: str  # ISO8601
    url: str = ""
    lang: str = "en"
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_hex16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _normalize_for_hash(text: str) -> str:
    return " ".join(text.split()).lower()


def content_hash(text: str) -> str:
    """Full sha256 of normalized text, used for news content-hash de-dup."""
    return hashlib.sha256(_normalize_for_hash(text).encode("utf-8")).hexdigest()


def stable_key(raw: RawItem) -> str:
    """Stable, per-source-unique key. Price keys embed commodity + trading day."""
    if raw.source_type == "price":
        commodity = (raw.meta.get("commodity") or "unknown").lower()
        date = (raw.published_at or "")[:10]  # YYYY-MM-DD
        return f"{raw.source}:{commodity}:{date}"
    if raw.url:
        return sha256_hex16(raw.url)
    return sha256_hex16(f"{raw.title}|{raw.published_at}")


def build_id(raw: RawItem) -> str:
    return f"{raw.source_type}:{stable_key(raw)}"
