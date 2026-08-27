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
