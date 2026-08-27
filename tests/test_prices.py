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


class _LmeBadRowFetcher:
    def get_json(self, url, **kwargs):
        import json
        return json.loads('{"data": ['
                          '{"metal": "Copper", "price": 8500.5, "unit": "USD/t", "date": "2026-08-21"},'
                          '{"metal": "Zinc", "price": "oops", "unit": "USD/t", "date": "2026-08-21"},'
                          '{"price": 100.0, "unit": "USD/t", "date": "2026-08-21"}'
                          ']}')


def test_lme_skips_malformed_rows():
    items = LmeSource(fetcher=_LmeBadRowFetcher()).fetch()
    assert len(items) == 1
    assert items[0].meta["commodity"] == "copper"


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
