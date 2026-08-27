# Mineral Info Pipeline

Three-source mining news + policy + price aggregation with a RAG `/query` API.

## Setup

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows
pip install -e ".[dev]"
```

## Run pipeline

```bash
python -m pipeline.run --since-days 30
```

Writes ChromaDB to `data/chroma/` and a report to `data/pipeline_report.json`.

## Start server

```bash
export ANTHROPIC_API_KEY=...      # optional; omit for retrieval-only
uvicorn serve.main:app --reload
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
  -d '{"question": "近 7 天澳洲锂出口政策有何变化？", "top_k": 5}'
```

## Eval

```bash
python -m eval.run_eval --db-path data/chroma
```

## Tests

```bash
python -m pytest -v
```
