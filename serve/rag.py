"""Retrieval + Claude answer generation, degrading to retrieval-only without a key."""
from __future__ import annotations

import os

import anthropic

DEFAULT_MODEL = "claude-sonnet-5"

_SYSTEM = (
    "You answer questions about mining news, critical-minerals policy, and metal prices. "
    "Answer ONLY from the provided context. Cite sources as [1], [2], ... "
    "If the context is insufficient, say so; never invent facts."
)


def make_client():
    key = os.environ.get("ANTHROPIC_API_KEY")
    return anthropic.Anthropic(api_key=key) if key else None


def retrieve(store, embedder, question: str, top_k: int = 5, where: dict | None = None) -> list[dict]:
    emb = embedder.embed([question])[0]
    return store.query(emb, top_k=top_k, where=where)


def _fmt_source(s: dict) -> dict:
    md = s.get("metadata") or {}
    return {
        "id": s["id"],
        "source": md.get("source"),
        "title": md.get("title"),
        "url": md.get("url"),
        "published_at": md.get("published_at"),
    }


def generate_answer(question: str, sources: list[dict], client, model: str = DEFAULT_MODEL) -> str:
    context = "\n\n".join(
        f"[{i + 1}] ({s.get('metadata', {}).get('source')}) "
        f"{s.get('metadata', {}).get('title')} — {s.get('content', '')}"
        for i, s in enumerate(sources)
    )
    msg = client.messages.create(
        model=model,
        max_tokens=1024,
        system=_SYSTEM,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
    )
    return msg.content[0].text


def answer(store, embedder, client, question: str, top_k: int = 5) -> dict:
    sources = retrieve(store, embedder, question, top_k)
    source_objs = [_fmt_source(s) for s in sources]
    if client is None:
        return {"answer": None, "sources": source_objs, "mode": "retrieval_only"}
    return {"answer": generate_answer(question, sources, client),
            "sources": source_objs, "mode": "generated"}
