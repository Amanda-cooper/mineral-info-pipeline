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
