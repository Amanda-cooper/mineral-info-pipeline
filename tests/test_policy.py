from datetime import datetime, timezone

from pipeline.sources.policy import ChinaRareEarthSource, DisrSource

DISR_LIST = open("tests/fixtures/disr_list.html", encoding="utf-8").read()
DISR_DETAIL = open("tests/fixtures/disr_detail.html", encoding="utf-8").read()
CHINA_LIST = open("tests/fixtures/china_re_list.html", encoding="utf-8").read()

_CLOCK = lambda: datetime(2026, 8, 21, tzinfo=timezone.utc)


class _DisrFetcher:
    def get(self, url, **kwargs):
        return DISR_DETAIL if url.startswith("http") and "/news/" in url else DISR_LIST


class _ChinaFetcher:
    def get(self, url, **kwargs):
        return CHINA_LIST


def test_disr_extracts_links_and_topics():
    items = DisrSource(fetcher=_DisrFetcher(), clock=_CLOCK).fetch()
    assert len(items) == 2
    assert items[0].meta["country"] == "australia"
    assert items[1].meta["topic"] == "lithium"
    assert items[1].meta["effective_date"] == "2026-09-01"


def test_china_rare_earth_extracts_zh_items():
    items = ChinaRareEarthSource(fetcher=_ChinaFetcher(), clock=_CLOCK).fetch()
    assert len(items) == 2
    assert all(i.lang == "zh" for i in items)
    assert any("出口" in i.title for i in items)
    assert items[0].published_at == "2026-08-20"
    assert items[1].published_at == "2026-08-19"
    assert items[0].meta["effective_date"] == "2026-08-20"


def test_china_rare_earth_drops_stale_items():
    # Clock 40 days past the fixture dates (2026-08-20/19): both fall outside since_days=30.
    clock = lambda: datetime(2026, 10, 1, tzinfo=timezone.utc)
    items = ChinaRareEarthSource(fetcher=_ChinaFetcher(), clock=clock).fetch()
    assert items == []
