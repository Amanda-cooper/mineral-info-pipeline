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
