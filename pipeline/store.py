"""ChromaDB persistence. `meta` is JSON-serialized (scalar-only metadata)."""
from __future__ import annotations

import json
from typing import Callable

import chromadb

from pipeline.models import Document


def _doc_to_metadata(doc: Document) -> dict:
    return {
        "source_type": doc.source_type,
        "source": doc.source,
        "title": doc.title,
        "published_at": doc.published_at,
        "url": doc.url,
        "lang": doc.lang,
        "meta": json.dumps(doc.meta, ensure_ascii=False),
    }


def _metadata_to_meta(md: dict) -> dict:
    raw = (md or {}).get("meta", "{}")
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}


class VectorStore:
    def __init__(self, path: str | None = None, collection: str = "mineral_docs"):
        if path:
            self.client = chromadb.PersistentClient(path=str(path))
        else:
            # chromadb >=1.x keys every non-persistent Client to one process-global
            # "ephemeral" system (SharedSystemClient), so successive in-memory
            # clients would share state. Clearing the cache gives each VectorStore()
            # its own isolated in-memory database (needed for test isolation).
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
            self.client = chromadb.Client()  # in-memory (tests)
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def add(self, docs: list[Document], embed_fn: Callable[[list[str]], list[list[float]]]) -> int:
        if not docs:
            return 0
        existing = set(self.collection.get(ids=[d.id for d in docs])["ids"])
        new_docs = [d for d in docs if d.id not in existing]
        if not new_docs:
            return 0
        vectors = embed_fn([d.content for d in new_docs])
        self.collection.add(
            ids=[d.id for d in new_docs],
            embeddings=vectors,
            documents=[d.content for d in new_docs],
            metadatas=[_doc_to_metadata(d) for d in new_docs],
        )
        return len(new_docs)

    def query(self, embedding: list[float], top_k: int = 5, where: dict | None = None) -> list[dict]:
        if self.collection.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=[embedding], n_results=top_k, where=where
        )
        out = []
        for i in range(len(res["ids"][0])):
            md = (res["metadatas"][0][i]) or {}
            out.append({
                "id": res["ids"][0][i],
                "content": res["documents"][0][i],
                "metadata": md,
                "meta": _metadata_to_meta(md),
                "distance": res["distances"][0][i],
            })
        return out

    def count(self) -> int:
        return self.collection.count()
