"""FastAPI app exposing POST /query and GET /health."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from pipeline import config
from pipeline.embed import Embedder
from pipeline.store import VectorStore
from serve import rag

_store = None
_embedder = None
_client = None


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


def init(store, embedder, client):
    global _store, _embedder, _client
    _store, _embedder, _client = store, embedder, client


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Wire store/embedder/client on startup; degrades to retrieval-only without a key.
    init(VectorStore(path=str(config.CHROMA_DIR)), Embedder(), rag.make_client())
    yield


app = FastAPI(title="Mineral Info Pipeline", lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": True, "docs": _store.count() if _store else 0,
            "mode": "generated" if _client else "retrieval_only"}


@app.post("/query")
def query(req: QueryRequest):
    if _store is None or _embedder is None:
        return {"error": "service not initialized"}
    return rag.answer(_store, _embedder, _client, req.question, req.top_k)
