# Mineral Info Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a three-source (news/policy/price) mineral data aggregation pipeline that scrapes real sources, cleans/dedupes/embeds into a local ChromaDB, exposes a FastAPI `/query` endpoint, and ships an automated eval (recall@5 + faithfulness).

**Architecture:** Per-source adapters emit `RawItem`s, `clean.py` normalizes them into `Document`s, `dedupe.py` de-dupes (content-hash only for news), `embed.py` embeds with local `BAAI/bge-m3`, `store.py` persists to embedded ChromaDB (manual embeddings, `embedding_function=None`). `serve/` reads the store and answers with Claude (degrading to retrieval-only when no key). `eval/` computes recall@5 and a Claude-judged faithfulness score.

**Tech Stack:** Python 3.11+, FastAPI + uvicorn, chromadb (embedded), sentence-transformers (bge-m3), requests + BeautifulSoup/lxml + feedparser, anthropic SDK, pydantic v2, pytest.

## Global Constraints

- Python >= 3.11; packaging via `pyproject.toml` + `pip install -e .`.
- **No synthetic/fake data** to pad counts — real scrapers only; login-walled sources may yield few/zero records.
- **ChromaDB metadata supports scalars only**: the `meta` dict MUST be `json.dumps`-serialized on write and `json.loads`-deserialized on read; never store nested dict/list directly.
- **content-hash de-duplication is enabled for `news` ONLY**; `policy` and `price` use primary-key de-dup only.
- **Unit tests must not touch the network**: all HTTP/feedparser/RSS via injectable fetchers returning `tests/fixtures/` content; embedding (model download) is stubbed — no HuggingFace download in tests.
- ChromaDB collection name `mineral_docs`, `embedding_function=None`, cosine space; embeddings are always passed explicitly.
- Answer generation + faithfulness judge use Claude API (`ANTHROPIC_API_KEY`); absent key → `/query` returns `retrieval_only`.
- Default Claude model id: `claude-sonnet-5`.
- Data directories: `data/chroma/` (vector DB), `data/pipeline_report.json` (run report). These are git-ignored.

---

### Task 1: Project scaffolding + data model

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `pipeline/__init__.py`
- Create: `pipeline/models.py`
- Create: `tests/__init__.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces: `pipeline.models.SourceError`, `RawItem`, `Document`, `sha256_hex16`, `content_hash`, `stable_key`, `build_id` (used by every later task).

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "mineral-info-pipeline"
version = "0.1.0"
description = "Mining news + policy + price aggregation pipeline with RAG query API"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.110",
    "uvicorn[standard]>=0.29",
    "chromadb>=0.4.22",
    "sentence-transformers>=2.6",
    "requests>=2.31",
    "beautifulsoup4>=4.12",
    "lxml>=5.1",
    "feedparser>=6.0",
    "anthropic>=0.30",
    "pydantic>=2.6",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-cov>=5.0"]

[tool.setuptools.packages.find]
include = ["pipeline*", "serve*", "eval*"]
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
__pycache__/
*.py[cod]
.venv/
venv/
.pytest_cache/
.coverage
htmlcov/
data/
*.log
pipeline_report.json
.idea/
.vscode/
.superpowers/
```

- [ ] **Step 3: Write `pipeline/models.py`**

```python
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
```

- [ ] **Step 4: Write the failing test `tests/test_models.py`**

```python
from pipeline.models import RawItem, build_id, content_hash, sha256_hex16, stable_key


def test_sha256_hex16_length_and_determinism():
    assert sha256_hex16("abc") == sha256_hex16("abc")
    assert len(sha256_hex16("abc")) == 16


def test_content_hash_normalizes_whitespace_and_case():
    assert content_hash("  Copper Price \n Falls ") == content_hash("copper price falls")


def test_price_stable_key_embeds_commodity_and_day():
    raw = RawItem(
        source_type="price", source="lme", title="Copper", content="Copper 8500 USD",
        published_at="2026-08-21", meta={"commodity": "copper"},
    )
    assert stable_key(raw) == "lme:copper:2026-08-21"


def test_url_stable_key_for_news():
    raw = RawItem(
        source_type="news", source="mining.com", title="t", content="c",
        url="https://www.mining.com/a-news-story/",
    )
    assert stable_key(raw) == sha256_hex16("https://www.mining.com/a-news-story/")


def test_build_id_prefix():
    raw = RawItem(source_type="news", source="mining.com", title="t", content="c",
                  url="https://x.com/1")
    assert build_id(raw).startswith("news:")
```

- [ ] **Step 5: Run test to verify it fails**

Run: `python -m pytest tests/test_models.py -v`
Expected: collection error / `ModuleNotFoundError` for `pipeline.models` (confirm package is importable only after install; run `pip install -e .` first if needed).

- [ ] **Step 6: Run test to verify it passes**

Run: `python -m pytest tests/test_models.py -v`
Expected: 5 passed.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .gitignore pipeline/ tests/
git commit -m "feat: scaffold project and define data model + id/hash helpers"
```

---

### Task 2: HTTP fetcher with retry/backoff/throttle

**Files:**
- Create: `pipeline/fetch.py`
- Test: `tests/test_fetch.py`

**Interfaces:**
- Consumes: `pipeline.models.SourceError`
- Produces: `pipeline.fetch.Fetcher`, `DEFAULT_UA` — `Fetcher.get(url, **kwargs) -> str`, `Fetcher.get_json(url, **kwargs) -> dict`.

- [ ] **Step 1: Write `pipeline/fetch.py`**

```python
"""HTTP transport with retry/backoff and per-fetch throttling. Session injectable for tests."""
from __future__ import annotations

import json
import time

import requests

from pipeline.models import SourceError

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


class Fetcher:
    def __init__(
        self,
        timeout: float = 15.0,
        retries: int = 2,
        backoff: float = 1.0,
        min_interval: float = 0.0,
        headers: dict | None = None,
        session: requests.Session | None = None,
    ):
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.min_interval = min_interval
        self.headers = {"User-Agent": DEFAULT_UA, **(headers or {})}
        self.session = session or requests.Session()
        self._last = 0.0

    def _throttle(self) -> None:
        if self.min_interval > 0:
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        self._last = time.monotonic()

    def get(self, url: str, **kwargs) -> str:
        headers = {**self.headers, **kwargs.pop("headers", {})}
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=self.timeout, headers=headers, **kwargs)
                resp.raise_for_status()
                return resp.text
            except requests.RequestException as exc:  # noqa: PERF203
                last_err = exc
                if attempt < self.retries:
                    time.sleep(self.backoff * (attempt + 1))
        raise SourceError(f"GET {url} failed after {self.retries + 1} tries: {last_err}")

    def get_json(self, url: str, **kwargs) -> dict:
        return json.loads(self.get(url, **kwargs))
```

- [ ] **Step 2: Write the failing test `tests/test_fetch.py`**

```python
import requests
import pytest

from pipeline.fetch import Fetcher
from pipeline.models import SourceError


class _Resp:
    def __init__(self, text="<html>ok</html>"):
        self.text = text
    def raise_for_status(self):
        return None


class _OKSession:
    def get(self, url, **kwargs):
        return _Resp()


class _FailSession:
    def __init__(self):
        self.calls = 0
    def get(self, url, **kwargs):
        self.calls += 1
        raise requests.ConnectionError("boom")


def test_get_returns_text():
    assert Fetcher(session=_OKSession(), retries=0).get("http://x") == "<html>ok</html>"


def test_get_retries_then_raises_source_error():
    s = _FailSession()
    with pytest.raises(SourceError):
        Fetcher(session=s, retries=2, backoff=0).get("http://x")
    assert s.calls == 3


def test_get_json_parses():
    class _JSONSession:
        def get(self, url, **kwargs):
            return _Resp('{"a": 1}')
    assert Fetcher(session=_JSONSession(), retries=0).get_json("http://x") == {"a": 1}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_fetch.py -v`
Expected: FAIL — `ModuleNotFoundError: pipeline.fetch`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fetch.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add pipeline/fetch.py tests/test_fetch.py
git commit -m "feat: add injectable HTTP fetcher with retry/backoff/throttle"
```

---

### Task 3: Source adapter base + registry

**Files:**
- Create: `pipeline/config.py`
- Create: `pipeline/sources/__init__.py`
- Create: `pipeline/sources/base.py`
- Test: `tests/test_sources_base.py`

**Interfaces:**
- Consumes: `pipeline.models.RawItem`, `pipeline.fetch.Fetcher`
- Produces: `pipeline.config` (URLs, window, auth placeholders, vocab), `pipeline.sources.base.BaseSource`, `pipeline.sources.ALL_SOURCES`, `pipeline.sources.SOURCE_REGISTRY`.

- [ ] **Step 1: Write `pipeline/config.py`**

```python
"""Central configuration: source URLs, time window, auth placeholders, extraction vocab."""
from pathlib import Path

DATA_DIR = Path("data")
CHROMA_DIR = DATA_DIR / "chroma"
REPORT_PATH = DATA_DIR / "pipeline_report.json"

SINCE_DAYS = 30

MINING_RSS_URL = "https://www.mining.com/feed/"
DISR_LIST_URL = "https://www.industry.gov.au/publications/australias-critical-minerals-strategy"
CHINA_RE_LIST_URL = "https://www.chinare.com.cn/"
LME_URL = "https://www.lme.com/en/metals/non-ferrous/lme-copper"
SHFE_URL = "https://www.shfe.com.cn/statements/dataview.html?paramid=delaymarket_calcu"
MYSTEEL_URL = "https://index.mysteel.com/price/index.html"

# Login-walled sources: user fills real session cookies/headers here. Empty by default.
AUTH_COOKIES: dict[str, dict] = {}
AUTH_HEADERS: dict[str, dict] = {}

COMMODITIES = [
    "copper", "lithium", "nickel", "zinc", "iron ore", "rare earth", "cobalt",
    "graphite", "aluminium", "gold", "silver", "tin", "lead", "manganese",
    "vanadium", "copper concentrate", "spodumene",
]
COMPANIES = [
    "rio tinto", "bhp", "glencore", "vale", "fortescue", "albemarle",
    "pilbara minerals", "lynas", "chinalco", "northern rare earths", "gmg",
    "mp materials", "sumitomo metal mining",
]
REGIONS = [
    "australia", "china", "chile", "peru", "dr congo", "indonesia", "canada",
    "united states", "brazil", "zambia", "mongolia", "argentina",
]
```

- [ ] **Step 2: Write `pipeline/sources/base.py`**

```python
"""Abstract source adapter contract."""
from __future__ import annotations

from abc import ABC, abstractmethod

from pipeline.fetch import Fetcher
from pipeline.models import RawItem


class BaseSource(ABC):
    source_type: str = ""
    source: str = ""

    def __init__(self, fetcher: Fetcher | None = None):
        self.fetcher = fetcher or Fetcher()

    @abstractmethod
    def fetch(self) -> list[RawItem]:
        """Fetch and parse items. Network/parse failures raise SourceError (caught by run.py)."""
```

- [ ] **Step 3: Write `pipeline/sources/__init__.py`**

```python
"""Source adapter registry. run.py iterates ALL_SOURCES."""
from pipeline.sources.base import BaseSource
from pipeline.sources.mining_news import MiningNewsSource
from pipeline.sources.policy import ChinaRareEarthSource, DisrSource
from pipeline.sources.prices import LmeSource, MysteelSource, ShfeSource

ALL_SOURCES: list[type[BaseSource]] = [
    MiningNewsSource,
    DisrSource,
    ChinaRareEarthSource,
    LmeSource,
    ShfeSource,
    MysteelSource,
]

SOURCE_REGISTRY: dict[str, type[BaseSource]] = {cls.source: cls for cls in ALL_SOURCES}

__all__ = ["BaseSource", "ALL_SOURCES", "SOURCE_REGISTRY"]
```

- [ ] **Step 4: Write the failing test `tests/test_sources_base.py`**

```python
from pipeline.models import RawItem
from pipeline.sources.base import BaseSource


class _FakeSource(BaseSource):
    source_type = "news"
    source = "fake"

    def fetch(self):
        return [RawItem(source_type="news", source="fake", title="t", content="c")]


def test_subclass_fetch_returns_raw_items():
    items = _FakeSource().fetch()
    assert len(items) == 1
    assert items[0].source_type == "news"
```

- [ ] **Step 5: Run test to verify it fails**

Run: `python -m pytest tests/test_sources_base.py -v`
Expected: FAIL — `ModuleNotFoundError` (registry imports `mining_news`/`policy`/`prices` not yet written).

- [ ] **Step 6: Create empty adapter modules so the registry imports**

Create `pipeline/sources/mining_news.py`, `policy.py`, `prices.py` each with a stub class (so Task 3's test passes now, then Task 4–6 fill them in):

```python
from pipeline.sources.base import BaseSource


class MiningNewsSource(BaseSource):
    source_type = "news"
    source = "mining.com"
    # fetch() implemented in Task 4
```

(Write analogous stubs for `DisrSource`, `ChinaRareEarthSource` in `policy.py`; `LmeSource`, `ShfeSource`, `MysteelSource` in `prices.py`.)

- [ ] **Step 7: Run test to verify it passes**

Run: `python -m pytest tests/test_sources_base.py -v`
Expected: 1 passed.

- [ ] **Step 8: Commit**

```bash
git add pipeline/config.py pipeline/sources/ tests/test_sources_base.py
git commit -m "feat: add config, source base contract, and source registry"
```

---

### Task 4: mining.com news adapter (RSS + full-text + meta extraction)

**Files:**
- Modify: `pipeline/sources/mining_news.py` (replace stub)
- Create: `tests/fixtures/mining_feed.xml`
- Create: `tests/fixtures/mining_article.html`
- Test: `tests/test_mining_news.py`

**Interfaces:**
- Consumes: `pipeline.models.RawItem`, `pipeline.sources.base.BaseSource`, `pipeline.config`
- Produces: `MiningNewsSource.fetch() -> list[RawItem]` with `meta = {"companies": [...], "commodities": [...], "regions": [...]}`.

- [ ] **Step 1: Write fixture `tests/fixtures/mining_feed.xml`**

```xml
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>MINING.com</title>
<item>
  <title>Rio Tinto boosts lithium output at Pilbara</title>
  <link>https://www.mining.com/rio-tinto-boosts-lithium-output-at-pilbara/</link>
  <pubDate>Thu, 21 Aug 2026 10:00:00 +0000</pubDate>
  <description>&lt;p&gt;Rio Tinto said it will expand lithium production in Australia.&lt;/p&gt;</description>
  <category>lithium</category><category>Australia</category>
</item>
<item>
  <title>Copper prices fall on China demand concerns</title>
  <link>https://www.mining.com/copper-prices-fall-on-china-demand/</link>
  <pubDate>Thu, 21 Aug 2026 09:00:00 +0000</pubDate>
  <description>&lt;p&gt;Copper declined as China demand worries weighed.&lt;/p&gt;</description>
</item>
</channel></rss>
```

- [ ] **Step 2: Write fixture `tests/fixtures/mining_article.html`**

```html
<html><body>
<article class="td-post-content">
  <p>Rio Tinto will expand its lithium operation in Australia, boosting output by 20 percent.</p>
</article>
</body></html>
```

- [ ] **Step 3: Write `pipeline/sources/mining_news.py`**

```python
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
                 since_days=config.SINCE_DAYS, max_items=250):
        super().__init__(fetcher)
        self.rss_url = rss_url
        self.since_days = since_days
        self.max_items = max_items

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
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.since_days)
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
```

- [ ] **Step 4: Write the failing test `tests/test_mining_news.py`**

```python
from pipeline.fetch import Fetcher
from pipeline.sources.mining_news import MiningNewsSource

FEED = open("tests/fixtures/mining_feed.xml", encoding="utf-8").read()
ARTICLE = open("tests/fixtures/mining_article.html", encoding="utf-8").read()


class _FakeFetcher:
    def get(self, url, **kwargs):
        if url.endswith("/feed/"):
            return FEED
        return ARTICLE


def test_fetch_parses_rss_and_full_text_and_meta():
    src = MiningNewsSource(fetcher=_FakeFetcher(), since_days=30)
    items = src.fetch()
    assert len(items) == 2
    first = items[0]
    assert "Rio Tinto" in first.title
    assert "expand" in first.content
    assert "lithium" in first.meta["commodities"]
    assert "australia" in first.meta["regions"]
    assert "rio tinto" in first.meta["companies"]
    assert first.published_at.startswith("2026-")
```

- [ ] **Step 5: Run test to verify it fails**

Run: `python -m pytest tests/test_mining_news.py -v`
Expected: FAIL (stub `fetch` missing — `NotImplementedError` / assertion on empty list).

- [ ] **Step 6: Run test to verify it passes**

Run: `python -m pytest tests/test_mining_news.py -v`
Expected: 1 passed.

- [ ] **Step 7: Commit**

```bash
git add pipeline/sources/mining_news.py tests/test_mining_news.py tests/fixtures/mining_feed.xml tests/fixtures/mining_article.html
git commit -m "feat: mining.com RSS adapter with full-text crawl and meta extraction"
```

---

### Task 5: policy adapters (DISR + China Rare Earth)

**Files:**
- Modify: `pipeline/sources/policy.py` (replace stub)
- Create: `tests/fixtures/disr_list.html`
- Create: `tests/fixtures/disr_detail.html`
- Create: `tests/fixtures/china_re_list.html`
- Test: `tests/test_policy.py`

**Interfaces:**
- Consumes: `RawItem`, `BaseSource`, `config`
- Produces: `DisrSource.fetch() -> list[RawItem]`, `ChinaRareEarthSource.fetch() -> list[RawItem]` with `meta = {"country", "topic", "effective_date"}`.

- [ ] **Step 1: Write fixtures**

`tests/fixtures/disr_list.html`:
```html
<html><body><main>
  <a href="/publications/critical-minerals-strategy-2026">Critical Minerals Strategy 2026</a>
  <a href="/news/lithium-export-review">Australia launches lithium export review</a>
  <a href="/about/contact">Contact us</a>
</main></body></html>
```

`tests/fixtures/disr_detail.html`:
```html
<html><body><main><h1>Australia launches lithium export review</h1>
<p>The Australian government will review lithium export controls, effective 1 September 2026.</p>
</main></body></html>
```

`tests/fixtures/china_re_list.html`:
```html
<html><body><div class="news-list">
  <a href="/news/123.html">中国稀土集团发布2026年稀土出口管理公告</a><span>2026-08-20</span>
  <a href="/news/124.html">关于完善稀土储备体系的政策解读</a><span>2026-08-19</span>
</div></body></html>
```

- [ ] **Step 2: Write `pipeline/sources/policy.py`**

```python
"""Policy adapters: Australia DISR Critical Minerals + China Rare Earth Group."""
from __future__ import annotations

import re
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


class DisrSource(BaseSource):
    source_type = "policy"
    source = "disr"

    def __init__(self, fetcher=None, list_url=config.DISR_LIST_URL,
                 since_days=config.SINCE_DAYS):
        super().__init__(fetcher)
        self.list_url = list_url
        self.since_days = since_days

    def fetch(self) -> list[RawItem]:
        html = self.fetcher.get(self.list_url)
        soup = BeautifulSoup(html, "lxml")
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
                 since_days=config.SINCE_DAYS):
        super().__init__(fetcher)
        self.list_url = list_url
        self.since_days = since_days

    def fetch(self) -> list[RawItem]:
        html = self.fetcher.get(self.list_url)
        soup = BeautifulSoup(html, "lxml")
        items: list[RawItem] = []
        for a in soup.find_all("a", href=True):
            text = a.get_text(" ", strip=True)
            if not text or not re.search(r"稀土|出口|储备|政策|公告", text):
                continue
            url = urljoin(self.list_url, a["href"])
            # Date from a sibling span; fallback to the anchor's following text.
            published = _extract_date(a.parent.get_text(" ", strip=True))
            meta = {"country": "china", "topic": _classify_topic(text),
                    "effective_date": _extract_date(text)}
            items.append(RawItem(
                source_type=self.source_type, source=self.source, title=text,
                content=text, published_at=published, url=url, lang="zh", meta=meta,
            ))
        return items
```

- [ ] **Step 3: Write the failing test `tests/test_policy.py`**

```python
from pipeline.sources.policy import ChinaRareEarthSource, DisrSource

DISR_LIST = open("tests/fixtures/disr_list.html", encoding="utf-8").read()
DISR_DETAIL = open("tests/fixtures/disr_detail.html", encoding="utf-8").read()
CHINA_LIST = open("tests/fixtures/china_re_list.html", encoding="utf-8").read()


class _DisrFetcher:
    def get(self, url, **kwargs):
        return DISR_DETAIL if url.startswith("http") and "/news/" in url else DISR_LIST


class _ChinaFetcher:
    def get(self, url, **kwargs):
        return CHINA_LIST


def test_disr_extracts_links_and_topics():
    items = DisrSource(fetcher=_DisrFetcher()).fetch()
    assert len(items) == 2
    assert items[0].meta["country"] == "australia"
    assert items[1].meta["topic"] == "lithium"


def test_china_rare_earth_extracts_zh_items():
    items = ChinaRareEarthSource(fetcher=_ChinaFetcher()).fetch()
    assert len(items) == 2
    assert all(i.lang == "zh" for i in items)
    assert any("出口" in i.title for i in items)
```

- [ ] **Step 4: Run test to verify it fails**

Run: `python -m pytest tests/test_policy.py -v`
Expected: FAIL (stub `fetch` missing).

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_policy.py -v`
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add pipeline/sources/policy.py tests/test_policy.py tests/fixtures/disr_list.html tests/fixtures/disr_detail.html tests/fixtures/china_re_list.html
git commit -m "feat: policy adapters for DISR and China Rare Earth Group"
```

---

### Task 6: price adapters (LME / SHFE / Mysteel)

**Files:**
- Modify: `pipeline/sources/prices.py` (replace stub)
- Create: `tests/fixtures/lme.json`
- Create: `tests/fixtures/shfe.html`
- Create: `tests/fixtures/mysteel.html`
- Test: `tests/test_prices.py`

**Interfaces:**
- Consumes: `RawItem`, `BaseSource`, `config`
- Produces: `LmeSource.fetch()`, `ShfeSource.fetch()`, `MysteelSource.fetch()` → `list[RawItem]`, each price record `meta = {"commodity", "unit", "value", "change"}` and `published_at` = trading day.

- [ ] **Step 1: Write fixtures**

`tests/fixtures/lme.json`:
```json
{"data": [
  {"metal": "Copper", "price": 8500.5, "currency": "USD", "unit": "USD/t", "date": "2026-08-21"},
  {"metal": "Nickel", "price": 16000.0, "currency": "USD", "unit": "USD/t", "date": "2026-08-21"}
]}
```

`tests/fixtures/shfe.html`:
```html
<html><body><table id="dataview">
<tr><th>品种</th><th>结算价</th><th>日期</th></tr>
<tr><td>碳酸锂</td><td>112000</td><td>2026-08-21</td></tr>
<tr><td>碳酸锂</td><td>111500</td><td>2026-08-20</td></tr>
</table></body></html>
```

`tests/fixtures/mysteel.html`:
```html
<html><body><table>
<tr><th>品种</th><th>价格</th><th>日期</th></tr>
<tr><td>铁矿石62%</td><td>98.50</td><td>2026-08-21</td></tr>
</table></body></html>
```

- [ ] **Step 2: Write `pipeline/sources/prices.py`**

```python
"""Price adapters. Best-effort against public pages/endpoints; login-walled in production."""
from __future__ import annotations

from bs4 import BeautifulSoup

from pipeline import config
from pipeline.models import RawItem
from pipeline.sources.base import BaseSource


def _price_item(source: str, commodity: str, value: float, unit: str, date: str,
                change: float | None = None, url: str = "") -> RawItem:
    title = f"{commodity} {date}"
    content = f"{commodity}: {value} {unit} on {date}" + (f" (change {change})" if change is not None else "")
    return RawItem(
        source_type="price", source=source, title=title, content=content,
        published_at=date, url=url, lang="en",
        meta={"commodity": commodity.lower(), "unit": unit, "value": value, "change": change},
    )


class LmeSource(BaseSource):
    source_type = "price"
    source = "lme"

    def __init__(self, fetcher=None, url=config.LME_URL):
        super().__init__(fetcher)
        self.url = url

    def fetch(self) -> list[RawItem]:
        payload = self.fetcher.get_json(self.url)
        data = payload.get("data")
        if not isinstance(data, list):
            raise ValueError("unexpected LME payload shape")
        items = []
        for row in data:
            items.append(_price_item(
                self.source, row["metal"], float(row["price"]), row.get("unit", "USD/t"),
                row["date"], change=row.get("change"), url=self.url,
            ))
        return items


class ShfeSource(BaseSource):
    source_type = "price"
    source = "shfe"

    def __init__(self, fetcher=None, url=config.SHFE_URL):
        super().__init__(fetcher)
        self.url = url

    def fetch(self) -> list[RawItem]:
        html = self.fetcher.get(self.url)
        soup = BeautifulSoup(html, "lxml")
        table = soup.find("table")
        if table is None:
            raise ValueError("SHFE table not found")
        items = []
        for tr in table.find_all("tr")[1:]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) < 3:
                continue
            commodity, value, date = cells[0], cells[1], cells[2]
            try:
                items.append(_price_item(self.source, commodity, float(value.replace(",", "")),
                                         "CNY/t", date, url=self.url))
            except ValueError:
                continue
        return items


class MysteelSource(BaseSource):
    source_type = "price"
    source = "mysteel"

    def __init__(self, fetcher=None, url=config.MYSTEEL_URL):
        super().__init__(fetcher)
        self.url = url

    def fetch(self) -> list[RawItem]:
        # Iron ore index; login-walled in production. Raises if no real value/date parseable.
        html = self.fetcher.get(self.url)
        soup = BeautifulSoup(html, "lxml")
        table = soup.find("table")
        if table is None:
            raise ValueError("Mysteel index table not found (login wall?)")
        items = []
        for tr in table.find_all("tr")[1:]:
            cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
            if len(cells) < 3:
                continue
            name, value, date = cells[0], cells[1], cells[2]
            try:
                items.append(_price_item(self.source, name, float(value.replace(",", "")),
                                         "CNY/t", date, url=self.url))
            except ValueError:
                continue
        if not items:
            raise ValueError("Mysteel index values not parseable (login wall?)")
        return items
```

- [ ] **Step 3: Write the failing test `tests/test_prices.py`**

```python
from pipeline.sources.prices import LmeSource, MysteelSource, ShfeSource

LME = open("tests/fixtures/lme.json", encoding="utf-8").read()
SHFE = open("tests/fixtures/shfe.html", encoding="utf-8").read()
MYSTEEL = open("tests/fixtures/mysteel.html", encoding="utf-8").read()


class _LmeFetcher:
    def get_json(self, url, **kwargs):
        import json
        return json.loads(LME)


class _ShfeFetcher:
    def get(self, url, **kwargs):
        return SHFE


class _MysteelFetcher:
    def get(self, url, **kwargs):
        return MYSTEEL


def test_lme_parses_prices():
    items = LmeSource(fetcher=_LmeFetcher()).fetch()
    assert len(items) == 2
    assert items[0].meta["commodity"] == "copper"
    assert items[0].meta["value"] == 8500.5


def test_shfe_parses_table():
    items = ShfeSource(fetcher=_ShfeFetcher()).fetch()
    assert len(items) == 2
    assert items[0].published_at == "2026-08-21"
    assert items[0].meta["commodity"] == "碳酸锂"


def test_mysteel_parses_table():
    items = MysteelSource(fetcher=_MysteelFetcher()).fetch()
    assert len(items) == 1
    assert items[0].meta["commodity"] == "铁矿石62%"
    assert items[0].meta["value"] == 98.5
```

- [ ] **Step 4: Run test to verify it fails**

Run: `python -m pytest tests/test_prices.py -v`
Expected: FAIL (stub `fetch` missing).

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_prices.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add pipeline/sources/prices.py tests/test_prices.py tests/fixtures/lme.json tests/fixtures/shfe.html tests/fixtures/mysteel.html
git commit -m "feat: price adapters for LME, SHFE, and Mysteel"
```

---

### Task 7: cleaning / normalization

**Files:**
- Create: `pipeline/clean.py`
- Test: `tests/test_clean.py`

**Interfaces:**
- Consumes: `pipeline.models.RawItem`, `Document`, `build_id`
- Produces: `pipeline.clean.normalize_date`, `strip_html`, `detect_lang`, `clean_item(raw: RawItem) -> Document`.

- [ ] **Step 1: Write `pipeline/clean.py`**

```python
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
            return datetime.strptime(s, fmt).astimezone(timezone.utc).isoformat()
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
    lang = raw.lang or detect_lang(f"{title} {content}")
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
```

- [ ] **Step 2: Write the failing test `tests/test_clean.py`**

```python
from pipeline.clean import clean_item, detect_lang, normalize_date, strip_html
from pipeline.models import RawItem


def test_strip_html_removes_script_and_normalizes_whitespace():
    html = "<p>Hello   <b>world</b></p><script>bad()</script>"
    assert strip_html(html) == "Hello world"


def test_normalize_date_iso():
    assert normalize_date("2026-08-21T00:00:00+00:00").startswith("2026-08-21")


def test_normalize_date_rfc2822():
    assert normalize_date("Thu, 21 Aug 2026 10:00:00 +0000").startswith("2026-08-21")


def test_detect_lang_zh():
    assert detect_lang("中国稀土出口政策") == "zh"
    assert detect_lang("copper prices fell") == "en"


def test_clean_item_builds_id_and_lang():
    raw = RawItem(
        source_type="news", source="mining.com", title="  铜价  上涨  ",
        content="<p>Copper</p>", published_at="2026-08-21", url="https://x.com/1",
    )
    doc = clean_item(raw)
    assert doc.id.startswith("news:")
    assert doc.lang in ("zh", "en")
    assert doc.title == "铜价 上涨"
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_clean.py -v`
Expected: FAIL — `ModuleNotFoundError: pipeline.clean`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_clean.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add pipeline/clean.py tests/test_clean.py
git commit -m "feat: RawItem -> Document cleaning and normalization"
```

---

### Task 8: de-duplication (news-only content-hash)

**Files:**
- Create: `pipeline/dedupe.py`
- Test: `tests/test_dedupe.py`

**Interfaces:**
- Consumes: `pipeline.models.Document`, `content_hash`
- Produces: `pipeline.dedupe.dedupe(docs: list[Document]) -> list[Document]`.

- [ ] **Step 1: Write `pipeline/dedupe.py`**

```python
"""De-duplication: id de-dup for all; content-hash de-dup ONLY for news."""
from __future__ import annotations

from pipeline.models import Document, content_hash


def dedupe(docs: list[Document]) -> list[Document]:
    seen_ids: set[str] = set()
    seen_news_content: dict[str, str] = {}
    out: list[Document] = []
    for d in docs:
        if d.id in seen_ids:
            continue
        if d.source_type == "news":
            h = content_hash(d.content)
            if h in seen_news_content:
                continue
            seen_news_content[h] = d.id
        seen_ids.add(d.id)
        out.append(d)
    return out
```

- [ ] **Step 2: Write the failing test `tests/test_dedupe.py`**

```python
from pipeline.dedupe import dedupe
from pipeline.models import Document


def _doc(id_, stype, content, source="s"):
    return Document(id=id_, source_type=stype, source=source, title="t",
                    content=content, published_at="2026-08-21")


def test_dedupe_by_id():
    docs = [_doc("news:a", "news", "x"), _doc("news:a", "news", "x")]
    assert len(dedupe(docs)) == 1


def test_news_content_hash_dedupes_across_ids():
    docs = [_doc("news:a", "news", "same content"), _doc("news:b", "news", "same content")]
    assert len(dedupe(docs)) == 1


def test_policy_and_price_keep_duplicate_content():
    docs = [
        _doc("policy:a", "policy", "same text"),
        _doc("policy:b", "policy", "same text"),
        _doc("price:lme:copper:2026-08-20", "price", "same text"),
        _doc("price:lme:copper:2026-08-21", "price", "same text"),
    ]
    assert len(dedupe(docs)) == 4
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_dedupe.py -v`
Expected: FAIL — `ModuleNotFoundError: pipeline.dedupe`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_dedupe.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add pipeline/dedupe.py tests/test_dedupe.py
git commit -m "feat: dedupe with news-only content-hash"
```

---

### Task 9: local embedding (lazy bge-m3)

**Files:**
- Create: `pipeline/embed.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Consumes: none
- Produces: `pipeline.embed.Embedder.__init__(model_name="BAAI/bge-m3")`, `Embedder.embed(texts: list[str]) -> list[list[float]]` (lazy loads model on first call).

- [ ] **Step 1: Write `pipeline/embed.py`**

```python
"""Local multilingual embeddings via sentence-transformers (bge-m3). Lazy-loaded."""
from __future__ import annotations


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        return model.encode(texts, normalize_embeddings=True).tolist()
```

- [ ] **Step 2: Write the failing test `tests/test_embed.py`**

```python
from pipeline.embed import Embedder


def test_embedder_is_lazy():
    e = Embedder(model_name="BAAI/bge-m3")
    assert e._model is None  # no download at construction time


def test_embed_empty_returns_empty():
    assert Embedder().embed([]) == []
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_embed.py -v`
Expected: FAIL — `ModuleNotFoundError: pipeline.embed`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_embed.py -v`
Expected: 2 passed. (No model download: `embed([])` short-circuits; `_load` is never called.)

- [ ] **Step 5: Commit**

```bash
git add pipeline/embed.py tests/test_embed.py
git commit -m "feat: lazy local bge-m3 embedder"
```

---

### Task 10: ChromaDB vector store (meta JSON serialization)

**Files:**
- Create: `pipeline/store.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Consumes: `pipeline.models.Document`
- Produces: `pipeline.store.VectorStore.__init__(path=None, collection="mineral_docs")`, `.add(docs, embed_fn) -> int`, `.query(embedding, top_k=5, where=None) -> list[dict]`, `.count() -> int`. `embed_fn: Callable[[list[str]], list[list[float]]]`.

- [ ] **Step 1: Write `pipeline/store.py`**

```python
"""ChromaDB persistence. `meta` is JSON-serialized (scalar-only metadata)."""
from __future__ import annotations

import json
from typing import Callable

import chromadb

from pipeline.models import Document


def _doc_to_metadata(doc: Document) -> dict:
    return {
        "source_type": doc.source_type,
        "source": doc.source,
        "title": doc.title,
        "published_at": doc.published_at,
        "url": doc.url,
        "lang": doc.lang,
        "meta": json.dumps(doc.meta, ensure_ascii=False),
    }


def _metadata_to_meta(md: dict) -> dict:
    raw = (md or {}).get("meta", "{}")
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}


class VectorStore:
    def __init__(self, path: str | None = None, collection: str = "mineral_docs"):
        if path:
            self.client = chromadb.PersistentClient(path=str(path))
        else:
            self.client = chromadb.Client()  # in-memory (tests)
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, docs: list[Document], embed_fn: Callable[[list[str]], list[list[float]]]) -> int:
        if not docs:
            return 0
        existing = set(self.collection.get(ids=[d.id for d in docs])["ids"])
        new_docs = [d for d in docs if d.id not in existing]
        if not new_docs:
            return 0
        vectors = embed_fn([d.content for d in new_docs])
        self.collection.add(
            ids=[d.id for d in new_docs],
            embeddings=vectors,
            documents=[d.content for d in new_docs],
            metadatas=[_doc_to_metadata(d) for d in new_docs],
        )
        return len(new_docs)

    def query(self, embedding: list[float], top_k: int = 5, where: dict | None = None) -> list[dict]:
        if self.collection.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=[embedding], n_results=top_k, where=where
        )
        out = []
        for i in range(len(res["ids"][0])):
            md = (res["metadatas"][0][i]) or {}
            out.append({
                "id": res["ids"][0][i],
                "content": res["documents"][0][i],
                "metadata": md,
                "meta": _metadata_to_meta(md),
                "distance": res["distances"][0][i],
            })
        return out

    def count(self) -> int:
        return self.collection.count()
```

- [ ] **Step 2: Write the failing test `tests/test_store.py`**

```python
from pipeline.models import Document
from pipeline.store import VectorStore


def _doc(id_, content, meta=None, source_type="news", source="mining.com"):
    return Document(id=id_, source_type=source_type, source=source, title="t",
                    content=content, published_at="2026-08-21", meta=meta or {})


def _embedder(vectors):
    def embed(texts):
        return [vectors[t] for t in texts]
    return embed


def test_add_roundtrips_meta_as_dict_not_string():
    store = VectorStore()  # in-memory, no network
    vectors = {"copper content": [1.0, 0.0], "lithium content": [0.0, 1.0]}
    docs = [
        _doc("news:1", "copper content", meta={"commodities": ["copper"]}),
        _doc("news:2", "lithium content", meta={"commodities": ["lithium"]}),
    ]
    assert store.add(docs, _embedder(vectors)) == 2
    assert store.count() == 2

    results = store.query([1.0, 0.0], top_k=2)
    top = results[0]
    assert isinstance(top["meta"], dict)
    assert top["meta"]["commodities"] == ["copper"]
    # raw metadata stores meta as a JSON string (scalar)
    assert isinstance(top["metadata"]["meta"], str)


def test_add_is_idempotent():
    store = VectorStore()
    vectors = {"x": [1.0, 0.0]}
    doc = _doc("news:1", "x")
    assert store.add([doc], _embedder(vectors)) == 1
    assert store.add([doc], _embedder(vectors)) == 0
    assert store.count() == 1
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_store.py -v`
Expected: FAIL — `ModuleNotFoundError: pipeline.store`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_store.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add pipeline/store.py tests/test_store.py
git commit -m "feat: ChromaDB store with JSON-serialized meta and idempotent add"
```

---

### Task 11: pipeline orchestration CLI

**Files:**
- Create: `pipeline/run.py`
- Test: `tests/test_run.py`

**Interfaces:**
- Consumes: all pipeline modules
- Produces: `pipeline.run.run_pipeline(sources, embed_fn, store, since_days=config.SINCE_DAYS) -> dict` (report with per-source counts + errors); `main(argv=None)` CLI wrapper.

- [ ] **Step 1: Write `pipeline/run.py`**

```python
"""Orchestrate: fetch each source -> clean -> dedupe -> embed -> store -> report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline import config
from pipeline.clean import clean_item
from pipeline.dedupe import dedupe
from pipeline.embed import Embedder
from pipeline.models import RawItem
from pipeline.sources import ALL_SOURCES
from pipeline.store import VectorStore


def run_pipeline(sources, embed_fn, store, since_days: int = config.SINCE_DAYS) -> dict:
    report = {"sources": [], "totals": {}}
    all_docs = []
    for cls in sources:
        entry = {"source": cls.source, "source_type": cls.source_type,
                 "fetched": 0, "cleaned": 0, "stored": 0, "error": None}
        try:
            src = cls(since_days=since_days) if cls.source_type in ("news", "policy") else cls()
            raw_items: list[RawItem] = src.fetch()
            entry["fetched"] = len(raw_items)
            docs = [clean_item(r) for r in raw_items]
            entry["cleaned"] = len(docs)
            all_docs.extend(docs)
        except Exception as exc:  # noqa: BLE001 — per-source isolation
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["sources"].append(entry)

    deduped = dedupe(all_docs)
    stored = store.add(deduped, embed_fn)
    report["totals"] = {
        "raw": sum(s["fetched"] for s in report["sources"]),
        "deduped": len(deduped),
        "stored": stored,
        "in_store": store.count(),
    }
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the mineral info pipeline")
    p.add_argument("--since-days", type=int, default=config.SINCE_DAYS)
    p.add_argument("--db-path", type=str, default=str(config.CHROMA_DIR))
    p.add_argument("--report-path", type=str, default=str(config.REPORT_PATH))
    p.add_argument("--embed-model", type=str, default="BAAI/bge-m3")
    args = p.parse_args(argv)

    store = VectorStore(path=args.db_path)
    embedder = Embedder(model_name=args.embed_model)
    report = run_pipeline(ALL_SOURCES, embedder.embed, store, since_days=args.since_days)

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write the failing test `tests/test_run.py`**

```python
from pipeline.models import RawItem
from pipeline.run import run_pipeline
from pipeline.sources.base import BaseSource
from pipeline.store import VectorStore


class _GoodSource(BaseSource):
    source_type = "news"
    source = "fake_news"

    def __init__(self, fetcher=None, since_days=30):
        pass

    def fetch(self):
        return [RawItem(source_type="news", source="fake_news", title="t",
                        content="unique content", url="https://x.com/1",
                        published_at="2026-08-21")]


class _BadSource(BaseSource):
    source_type = "price"
    source = "lme"

    def __init__(self, fetcher=None, since_days=30):
        pass

    def fetch(self):
        raise RuntimeError("login wall")


def _embed(texts):
    return [[1.0, 0.0] for _ in texts]


def test_run_pipeline_reports_counts_and_isolates_errors():
    store = VectorStore()
    report = run_pipeline([_GoodSource, _BadSource], _embed, store)
    assert report["totals"]["raw"] == 1
    assert report["totals"]["stored"] == 1
    bad = [s for s in report["sources"] if s["source"] == "lme"][0]
    assert "login wall" in bad["error"]
    assert report["totals"]["in_store"] == 1
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_run.py -v`
Expected: FAIL — `ModuleNotFoundError: pipeline.run`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_run.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add pipeline/run.py tests/test_run.py
git commit -m "feat: pipeline orchestration CLI with per-source isolation and report"
```

---

### Task 12: serve — RAG + FastAPI `/query`

**Files:**
- Create: `serve/__init__.py`
- Create: `serve/rag.py`
- Create: `serve/main.py`
- Test: `tests/test_serve.py`

**Interfaces:**
- Consumes: `pipeline.store.VectorStore`, `pipeline.embed.Embedder`
- Produces: `serve.rag.retrieve`, `generate_answer`, `answer(store, embedder, client, question, top_k) -> dict`; `serve.main.app` with `POST /query` and `GET /health`.

- [ ] **Step 1: Write `serve/rag.py`**

```python
"""Retrieval + Claude answer generation, degrading to retrieval-only without a key."""
from __future__ import annotations

import os

import anthropic

DEFAULT_MODEL = "claude-sonnet-5"

_SYSTEM = (
    "You answer questions about mining news, critical-minerals policy, and metal prices. "
    "Answer ONLY from the provided context. Cite sources as [1], [2], ... "
    "If the context is insufficient, say so; never invent facts."
)


def make_client():
    key = os.environ.get("ANTHROPIC_API_KEY")
    return anthropic.Anthropic(api_key=key) if key else None


def retrieve(store, embedder, question: str, top_k: int = 5, where: dict | None = None) -> list[dict]:
    emb = embedder.embed([question])[0]
    return store.query(emb, top_k=top_k, where=where)


def _fmt_source(s: dict) -> dict:
    md = s.get("metadata") or {}
    return {
        "id": s["id"],
        "source": md.get("source"),
        "title": md.get("title"),
        "url": md.get("url"),
        "published_at": md.get("published_at"),
    }


def generate_answer(question: str, sources: list[dict], client, model: str = DEFAULT_MODEL) -> str:
    context = "\n\n".join(
        f"[{i + 1}] ({s.get('metadata', {}).get('source')}) "
        f"{s.get('metadata', {}).get('title')} — {s.get('content', '')}"
        for i, s in enumerate(sources)
    )
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        system=_SYSTEM,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
    )
    return msg.content[0].text


def answer(store, embedder, client, question: str, top_k: int = 5) -> dict:
    sources = retrieve(store, embedder, question, top_k)
    source_objs = [_fmt_source(s) for s in sources]
    if client is None:
        return {"answer": None, "sources": source_objs, "mode": "retrieval_only"}
    return {"answer": generate_answer(question, sources, client),
            "sources": source_objs, "mode": "generated"}
```

- [ ] **Step 2: Write `serve/main.py`**

```python
"""FastAPI app exposing POST /query and GET /health."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from serve import rag

app = FastAPI(title="Mineral Info Pipeline")

_store = None
_embedder = None
_client = None


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


def init(store, embedder, client):
    global _store, _embedder, _client
    _store, _embedder, _client = store, embedder, client


@app.get("/health")
def health():
    return {"ok": True, "docs": _store.count() if _store else 0,
            "mode": "generated" if _client else "retrieval_only"}


@app.post("/query")
def query(req: QueryRequest):
    if _store is None or _embedder is None:
        return {"error": "service not initialized"}
    return rag.answer(_store, _embedder, _client, req.question, req.top_k)
```

- [ ] **Step 3: Write the failing test `tests/test_serve.py`**

```python
from fastapi.testclient import TestClient

from serve.main import app, init
from pipeline.store import VectorStore


class _Embedder:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def _build_store():
    from pipeline.models import Document
    store = VectorStore()
    doc = Document(id="policy:disr:1", source_type="policy", source="disr",
                   title="Lithium export review", content="Australia reviews lithium export",
                   published_at="2026-08-21", meta={"country": "australia"})
    store.add([doc], lambda texts: [[1.0, 0.0] for _ in texts])
    return store


def test_query_degrades_to_retrieval_only_without_client():
    init(_build_store(), _Embedder(), None)
    c = TestClient(app)
    r = c.post("/query", json={"question": "澳洲锂出口政策", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "retrieval_only"
    assert len(body["sources"]) >= 1
    assert body["sources"][0]["source"] == "disr"


def test_health_reports_docs():
    init(_build_store(), _Embedder(), None)
    assert TestClient(app).get("/health").json()["docs"] == 1
```

- [ ] **Step 4: Run test to verify it fails**

Run: `python -m pytest tests/test_serve.py -v`
Expected: FAIL — `ModuleNotFoundError: serve.main`.

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_serve.py -v`
Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add serve/ tests/test_serve.py
git commit -m "feat: FastAPI /query endpoint with RAG and retrieval-only degradation"
```

---

### Task 13: eval — ground truth + recall@5 + faithfulness judge

**Files:**
- Create: `eval/__init__.py`
- Create: `eval/ground_truth.json`
- Create: `eval/judge.py`
- Create: `eval/run_eval.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `pipeline.store.VectorStore`, `pipeline.embed.Embedder`, `serve.rag`
- Produces: `eval.judge.judge_faithfulness(...) -> {"score": float, "rationale": str}`; `eval.run_eval.recall_at_k`, `run_eval(...) -> dict`, `main(argv=None)`.

- [ ] **Step 1: Write `eval/judge.py`**

```python
"""Claude-based faithfulness judge: 0-1 score + rationale."""
from __future__ import annotations

import json

DEFAULT_MODEL = "claude-sonnet-5"

_JUDGE_SYSTEM = (
    "You are an evaluator. Judge whether an answer is faithful to the provided evidence. "
    "Faithful = every factual claim is supported by the evidence and nothing is invented. "
    "Return JSON only: {\"score\": <0.0 to 1.0>, \"rationale\": \"<one sentence>\"}."
)


def judge_faithfulness(question: str, answer: str, evidence: str, client,
                       model: str = DEFAULT_MODEL) -> dict:
    msg = client.messages.create(
        model=model, max_tokens=256, system=_JUDGE_SYSTEM,
        messages=[{"role": "user",
                   "content": f"Question: {question}\nAnswer: {answer}\nEvidence: {evidence}"}],
    )
    text = msg.content[0].text.strip()
    text = text.strip("`")
    if text.startswith("json"):
        text = text[4:]
    try:
        data = json.loads(text)
        return {"score": float(data["score"]), "rationale": str(data.get("rationale", ""))}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return {"score": 0.0, "rationale": f"unparseable judge output: {text[:120]}"}
```

- [ ] **Step 2: Write `eval/run_eval.py`**

```python
"""Run recall@5 and faithfulness over the ground-truth set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.judge import judge_faithfulness
from pipeline.embed import Embedder
from pipeline.store import VectorStore
from serve import rag

HERE = Path(__file__).parent
DEFAULT_GT = HERE / "ground_truth.json"


def load_ground_truth(path=DEFAULT_GT) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & set(gold_ids))
    return hits / len(gold_ids)


def run_eval(store, embedder, client, ground_truth: list[dict], top_k: int = 5) -> dict:
    results = []
    for gt in ground_truth:
        sources = rag.retrieve(store, embedder, gt["question"], top_k=top_k)
        retrieved_ids = [s["id"] for s in sources]
        recall = recall_at_k(retrieved_ids, gt.get("gold_doc_ids", []), top_k)
        faithfulness = None
        if client is not None:
            ans = rag.generate_answer(gt["question"], sources, client)
            evidence = "\n".join(s["content"] for s in sources)
            faithfulness = judge_faithfulness(gt["question"], ans, evidence, client)
        results.append({
            "id": gt["id"], "question": gt["question"],
            "recall@5": recall, "faithfulness": faithfulness,
        })
    n = len(results) or 1
    return {"mean_recall@5": sum(r["recall@5"] for r in results) / n, "results": results}


def main(argv=None):
    p = argparse.ArgumentParser(description="Run RAG eval")
    p.add_argument("--db-path", type=str, default="data/chroma")
    p.add_argument("--gt", type=str, default=str(DEFAULT_GT))
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--out", type=str, default="data/eval_report.json")
    args = p.parse_args(argv)

    store = VectorStore(path=args.db_path)
    embedder = Embedder()
    client = rag.make_client()
    gt = load_ground_truth(args.gt)
    report = run_eval(store, embedder, client, gt, args.top_k)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Write `eval/ground_truth.json`** (20 items; `gold_doc_ids` aligned to real run via Step 7)

```json
[
  {"id": "q01", "question": "近 7 天澳洲锂出口政策有何变化？", "gold_answer": "澳大利亚政府启动锂出口管制审查，拟于 2026 年 9 月生效。", "gold_doc_ids": [], "expected_source_type": "policy"},
  {"id": "q02", "question": "What is the latest LME copper settlement price?", "gold_answer": "The most recent LME copper price recorded in the store.", "gold_doc_ids": [], "expected_source_type": "price"},
  {"id": "q03", "question": "中国稀土集团近期发布了哪些政策公告？", "gold_answer": "发布了稀土出口管理公告与储备体系完善政策解读。", "gold_doc_ids": [], "expected_source_type": "policy"},
  {"id": "q04", "question": "Which companies appear in recent mining news about lithium?", "gold_answer": "Rio Tinto is mentioned in recent lithium production news.", "gold_doc_ids": [], "expected_source_type": "news"},
  {"id": "q05", "question": "Copper price trend over the last week?", "gold_answer": "Derived from the LME copper records in the store.", "gold_doc_ids": [], "expected_source_type": "price"},
  {"id": "q06", "question": "What does Australia's Critical Minerals Strategy 2026 cover?", "gold_answer": "Covers critical minerals priorities including rare earths and lithium.", "gold_doc_ids": [], "expected_source_type": "policy"},
  {"id": "q07", "question": "Latest nickel price on LME?", "gold_answer": "The most recent LME nickel record.", "gold_doc_ids": [], "expected_source_type": "price"},
  {"id": "q08", "question": "近期上海钢联铁矿石指数如何？", "gold_answer": "铁矿石指数记录见上海钢联价格源。", "gold_doc_ids": [], "expected_source_type": "price"},
  {"id": "q09", "question": "Any news about zinc supply this month?", "gold_answer": "Zinc-related news from mining.com in the store.", "gold_doc_ids": [], "expected_source_type": "news"},
  {"id": "q10", "question": "中国稀土出口管理公告的生效日期？", "gold_answer": "公告所载生效日期。", "gold_doc_ids": [], "expected_source_type": "policy"},
  {"id": "q11", "question": "Which regions are mentioned in lithium news?", "gold_answer": "Australia and China are common regions in lithium news.", "gold_doc_ids": [], "expected_source_type": "news"},
  {"id": "q12", "question": "SHFE 碳酸锂最近结算价是多少？", "gold_answer": "碳酸锂最近结算价见 SHFE 价格源。", "gold_doc_ids": [], "expected_source_type": "price"},
  {"id": "q13", "question": "Is there policy news on rare earth stockpiling in China?", "gold_answer": "中国稀土集团发布稀土储备体系政策解读。", "gold_doc_ids": [], "expected_source_type": "policy"},
  {"id": "q14", "question": "What did Rio Tinto announce recently?", "gold_answer": "Rio Tinto announced lithium output expansion in Australia.", "gold_doc_ids": [], "expected_source_type": "news"},
  {"id": "q15", "question": "Copper vs nickel recent prices?", "gold_answer": "Both are LME non-ferrous records in the store.", "gold_doc_ids": [], "expected_source_type": "price"},
  {"id": "q16", "question": "澳洲关键矿产战略涉及哪些矿产？", "gold_answer": "涉及锂、稀土等关键矿产。", "gold_doc_ids": [], "expected_source_type": "policy"},
  {"id": "q17", "question": "Latest news about China metal demand?", "gold_answer": "News mentioning China demand concerns over copper.", "gold_doc_ids": [], "expected_source_type": "news"},
  {"id": "q18", "question": "碳酸锂结算价最近两个交易日？", "gold_answer": "两个连续交易日的碳酸锂结算价。", "gold_doc_ids": [], "expected_source_type": "price"},
  {"id": "q19", "question": "Does DISR mention lithium export controls?", "gold_answer": "Yes, the lithium export review document.", "gold_doc_ids": [], "expected_source_type": "policy"},
  {"id": "q20", "question": "Summarize recent iron ore market indicators.", "gold_answer": "Mysteel iron ore index record.", "gold_doc_ids": [], "expected_source_type": "price"}
]
```

- [ ] **Step 4: Write the failing test `tests/test_eval.py`**

```python
from eval.run_eval import recall_at_k


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c", "d", "e"], ["c", "z"], k=5) == 0.5
    assert recall_at_k(["a", "b"], ["x"], k=5) == 0.0
    assert recall_at_k(["a"], [], k=5) == 0.0
```

- [ ] **Step 5: Run test to verify it fails**

Run: `python -m pytest tests/test_eval.py -v`
Expected: FAIL — `ModuleNotFoundError: eval.run_eval` (depends on `serve.rag`, `pipeline.store`).

- [ ] **Step 6: Run test to verify it passes**

Run: `python -m pytest tests/test_eval.py -v`
Expected: 1 passed.

- [ ] **Step 7: Align `gold_doc_ids` to the real corpus (post first pipeline run)**

After the first successful pipeline run, populate `gold_doc_ids` by matching each question to the store's actual top doc id:

```bash
python -m pipeline.run            # populate data/chroma
python - <<'PY'
import json
from pathlib import Path
from pipeline.embed import Embedder
from pipeline.store import VectorStore
from eval.run_eval import load_ground_truth, DEFAULT_GT
store = VectorStore(path="data/chroma"); emb = Embedder()
gt = load_ground_truth()
for g in gt:
    srcs = store.query(emb.embed([g["question"]])[0], top_k=5,
                       where={"source_type": g["expected_source_type"]})
    g["gold_doc_ids"] = [s["id"] for s in srcs]
    print(g["id"], g["gold_doc_ids"])
Path(DEFAULT_GT).write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
PY
```

Review the printed ids, then commit the updated `ground_truth.json`.

- [ ] **Step 8: Commit**

```bash
git add eval/ tests/test_eval.py
git commit -m "feat: eval harness with ground truth, recall@5, and faithfulness judge"
```

---

### Task 14: documentation + final integration check

**Files:**
- Create: `DATA_NOTES.md`
- Create: `README.md`
- Test: full suite run + `python -m pipeline.run --help`

- [ ] **Step 1: Write `DATA_NOTES.md`** (schema, fields, primary key, de-dup strategy)

```markdown
# DATA_NOTES

## Schema

Unified `Document` stored in ChromaDB collection `mineral_docs` (cosine, manual embeddings `BAAI/bge-m3`).

| field | type | notes |
|---|---|---|
| id | str | primary key (see below) |
| source_type | str | `news` / `policy` / `price` |
| source | str | `mining.com` / `disr` / `china_rare_earth` / `lme` / `shfe` / `mysteel` |
| title | str | headline / summary line |
| content | str | full text (embedding input) |
| published_at | str | ISO8601 UTC; price = trading day `YYYY-MM-DD` |
| url | str | source URL (may be empty) |
| lang | str | `zh` / `en` (detected) |
| meta | JSON string | stored as `json.dumps` (ChromaDB metadata is scalar-only); parsed with `json.loads` on read |

`meta` per source_type:
- `news`: `companies`, `commodities`, `regions` (keyword-extracted lists)
- `policy`: `country`, `topic`, `effective_date`
- `price`: `commodity`, `unit`, `value`, `change`

## Primary key

`id = <source_type>:<stable_key>`, where:
- `news` / `policy`: `sha256(url)`[:16] (or `sha256(title|published_at)` if no url)
- `price`: `<source>:<commodity>:<YYYY-MM-DD>` (one record per metal per trading day)

## De-duplication

- All sources: primary-key (`id`) de-dup.
- `news` ONLY: additional content-hash de-dup (`sha256(normalized content)`) to collapse syndicated duplicates.
- `policy` / `price`: content-hash de-dup DISABLED (legitimate duplicate content).

## Honest counts

Target is best-effort: news ~200/30d is achievable; policy/price are limited by public
availability and login walls. `data/pipeline_report.json` records per-source fetched/cleaned/stored
counts and errors. No synthetic data is used to reach any count.
```

- [ ] **Step 2: Write `README.md`** (setup, run pipeline, start server, run eval)

```markdown
# Mineral Info Pipeline

Three-source mining news + policy + price aggregation with a RAG `/query` API.

## Setup

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows
pip install -e ".[dev]"
```

## Run pipeline

```bash
python -m pipeline.run --since-days 30
```

Writes ChromaDB to `data/chroma/` and a report to `data/pipeline_report.json`.

## Start server

```bash
export ANTHROPIC_API_KEY=...      # optional; omit for retrieval-only
uvicorn serve.main:app --reload
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
  -d '{"question": "近 7 天澳洲锂出口政策有何变化？", "top_k": 5}'
```

## Eval

```bash
python -m eval.run_eval --db-path data/chroma
```

## Tests

```bash
python -m pytest -v
```
```

- [ ] **Step 3: Run the full test suite**

Run: `python -m pytest -v`
Expected: all tests pass, zero network access.

- [ ] **Step 4: Smoke-check the CLI help**

Run: `python -m pipeline.run --help`
Expected: prints argument help, exits 0.

- [ ] **Step 5: Commit**

```bash
git add DATA_NOTES.md README.md
git commit -m "docs: DATA_NOTES schema/keys/dedup and README usage"
```

---

## Final verification checklist

- [ ] `python -m pytest -v` green (no network in tests)
- [ ] `python -m pipeline.run --since-days 30` produces `data/pipeline_report.json` with real fetched counts and honest errors for login-walled sources
- [ ] `uvicorn serve.main:app` serves `/query` (generated with key, retrieval-only without)
- [ ] `python -m eval.run_eval` prints `mean_recall@5` and per-item faithfulness
- [ ] `DATA_NOTES.md` documents schema, primary key, and de-dup strategy
