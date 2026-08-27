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
