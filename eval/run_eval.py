"""Run recall@5 and faithfulness over the ground-truth set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.judge import judge_faithfulness
from pipeline.embed import Embedder
from pipeline.store import VectorStore
from serve import rag

HERE = Path(__file__).parent
DEFAULT_GT = HERE / "ground_truth.json"


def load_ground_truth(path=DEFAULT_GT) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & set(gold_ids))
    return hits / len(gold_ids)


def run_eval(store, embedder, client, ground_truth: list[dict], top_k: int = 5) -> dict:
    results = []
    for gt in ground_truth:
        where = ({"source_type": gt["expected_source_type"]}
                 if gt.get("expected_source_type") else None)
        sources = rag.retrieve(store, embedder, gt["question"], top_k=top_k, where=where)
        retrieved_ids = [s["id"] for s in sources]
        recall = recall_at_k(retrieved_ids, gt.get("gold_doc_ids", []), top_k)
        faithfulness = None
        if client is not None:
            ans = rag.generate_answer(gt["question"], sources, client)
            evidence = "\n".join(s["content"] for s in sources)
            faithfulness = judge_faithfulness(gt["question"], ans, evidence, client)
        results.append({
            "id": gt["id"], "question": gt["question"],
            "recall@5": recall, "faithfulness": faithfulness,
        })
    n = len(results) or 1
    return {"mean_recall@5": sum(r["recall@5"] for r in results) / n, "results": results}


def main(argv=None):
    p = argparse.ArgumentParser(description="Run RAG eval")
    p.add_argument("--db-path", type=str, default="data/chroma")
    p.add_argument("--gt", type=str, default=str(DEFAULT_GT))
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--out", type=str, default="data/eval_report.json")
    args = p.parse_args(argv)

    store = VectorStore(path=args.db_path)
    embedder = Embedder()
    client = rag.make_client()
    gt = load_ground_truth(args.gt)
    report = run_eval(store, embedder, client, gt, args.top_k)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
