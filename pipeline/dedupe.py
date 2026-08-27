"""De-duplication: id de-dup for all; content-hash de-dup ONLY for news."""
from __future__ import annotations

from pipeline.models import Document, content_hash


def dedupe(docs: list[Document]) -> list[Document]:
    seen_ids: set[str] = set()
    seen_news_content: dict[str, str] = {}
    out: list[Document] = []
    for d in docs:
        if d.id in seen_ids:
            continue
        if d.source_type == "news":
            h = content_hash(d.content)
            if h in seen_news_content:
                continue
            seen_news_content[h] = d.id
        seen_ids.add(d.id)
        out.append(d)
    return out
