"""Orchestrate: fetch each source -> clean -> dedupe -> embed -> store -> report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline import config
from pipeline.clean import clean_item
from pipeline.dedupe import dedupe
from pipeline.embed import Embedder
from pipeline.models import RawItem
from pipeline.sources import ALL_SOURCES
from pipeline.store import VectorStore


def run_pipeline(sources, embed_fn, store, since_days: int = config.SINCE_DAYS) -> dict:
    report = {"sources": [], "totals": {}}
    all_docs = []
    for cls in sources:
        entry = {"source": cls.source, "source_type": cls.source_type,
                 "fetched": 0, "cleaned": 0, "stored": 0, "error": None}
        try:
            src = cls(since_days=since_days) if cls.source_type in ("news", "policy") else cls()
            raw_items: list[RawItem] = src.fetch()
            entry["fetched"] = len(raw_items)
            docs = [clean_item(r) for r in raw_items]
            entry["cleaned"] = len(docs)
            all_docs.extend(docs)
        except Exception as exc:  # noqa: BLE001 — per-source isolation
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["sources"].append(entry)

    deduped = dedupe(all_docs)
    stored = store.add(deduped, embed_fn)
    report["totals"] = {
        "raw": sum(s["fetched"] for s in report["sources"]),
        "deduped": len(deduped),
        "stored": stored,
        "in_store": store.count(),
    }
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the mineral info pipeline")
    p.add_argument("--since-days", type=int, default=config.SINCE_DAYS)
    p.add_argument("--db-path", type=str, default=str(config.CHROMA_DIR))
    p.add_argument("--report-path", type=str, default=str(config.REPORT_PATH))
    p.add_argument("--embed-model", type=str, default="BAAI/bge-m3")
    args = p.parse_args(argv)

    store = VectorStore(path=args.db_path)
    embedder = Embedder(model_name=args.embed_model)
    report = run_pipeline(ALL_SOURCES, embedder.embed, store, since_days=args.since_days)

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
