# DATA_NOTES

## Schema

Unified `Document` stored in ChromaDB collection `mineral_docs` (cosine, manual embeddings `BAAI/bge-m3`).

| field | type | notes |
|---|---|---|
| id | str | primary key (see below) |
| source_type | str | `news` / `policy` / `price` |
| source | str | `mining.com` / `disr` / `china_rare_earth` / `lme` / `shfe` / `mysteel` |
| title | str | headline / summary line |
| content | str | full text (embedding input) |
| published_at | str | ISO8601 UTC; price = trading day `YYYY-MM-DD` |
| url | str | source URL (may be empty) |
| lang | str | `zh` / `en` (detected) |
| meta | JSON string | stored as `json.dumps` (ChromaDB metadata is scalar-only); parsed with `json.loads` on read |

`meta` per source_type:
- `news`: `companies`, `commodities`, `regions` (keyword-extracted lists)
- `policy`: `country`, `topic`, `effective_date`
- `price`: `commodity`, `unit`, `value`, `change`

## Primary key

`id = <source_type>:<stable_key>`, where:
- `news` / `policy`: `sha256(url)`[:16] (or `sha256(title|published_at)` if no url)
- `price`: `<source>:<commodity>:<YYYY-MM-DD>` (one record per metal per trading day)

## De-duplication

- All sources: primary-key (`id`) de-dup.
- `news` ONLY: additional content-hash de-dup (`sha256(normalized content)`) to collapse syndicated duplicates.
- `policy` / `price`: content-hash de-dup DISABLED (legitimate duplicate content).

## Honest counts

Target is best-effort: news ~200/30d is achievable; policy/price are limited by public
availability and login walls. `data/pipeline_report.json` records per-source fetched/cleaned/stored
counts and errors. No synthetic data is used to reach any count.
