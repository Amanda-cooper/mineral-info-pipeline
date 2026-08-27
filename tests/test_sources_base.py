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
