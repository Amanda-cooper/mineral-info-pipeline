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
