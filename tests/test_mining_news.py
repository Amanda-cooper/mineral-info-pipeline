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
