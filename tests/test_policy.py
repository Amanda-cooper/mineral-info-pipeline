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
