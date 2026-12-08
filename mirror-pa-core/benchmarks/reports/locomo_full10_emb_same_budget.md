# LoCoMo Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-08T09:11:03.085460+00:00`
- **Mode**: `retrieval` | **PA Top-K**: `8` | **RAG Top-K**: `15` | **Consolidation**: `none`
- **Scope**: `10` conversations, `5882` turns, `1986` QAs
- **Embedding**: `text-embedding-v4:1024` | **LLM**: `none`

## 1. Head-to-Head Summary (Non-Adversarial QAs: Cat 1–4)

| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Context Preserved | Avg Excerpts | Avg Context Chars | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | **82.0%** | **75.2%** | 0.525 | 75.2% | 13.91 | 2924.9 | 12.63 / 14.87 |
| **Pure-RAG baseline** | **82.0%** | **74.8%** | 0.528 | 74.8% | 14.98 | 2958.2 | 18.0 / 21.21 |

## 2. Per-Category Breakdown (`mirror-pa-core` vs `Pure-RAG`)

| Category | N | PA Any-Hit | RAG Any-Hit | PA Full-Recall | RAG Full-Recall | PA MRR | RAG MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop` | 841 | 87.0% | 83.5% | 86.1% | 82.3% | 0.556 | 0.554 |
| `temporal` | 321 | 85.0% | 88.2% | 81.6% | 84.8% | 0.626 | 0.640 |
| `multi_hop` | 282 | 74.5% | 78.7% | 47.6% | 50.5% | 0.398 | 0.405 |
| `open_domain` | 96 | 50.0% | 58.3% | 39.0% | 46.2% | 0.284 | 0.290 |
| `adversarial` | 446 | 88.3% | 75.8% | 87.8% | 74.4% | 0.497 | 0.470 |

## 3. Funnel Failure Attribution (`mirror-pa-core`)

- `missed_all_evidence`: **277**
- `partial_evidence_only`: **196**

## 4. Storage & Ingest Telemetry

- Ingest wall time (`mirror-pa-core`): **2.94s**
- Consolidation wall time: **0.0s**
- Total SQLite DB size across evaluated spaces: **27.337 MB**
- Embedding API batches / cache hits: **791 / 17722**
