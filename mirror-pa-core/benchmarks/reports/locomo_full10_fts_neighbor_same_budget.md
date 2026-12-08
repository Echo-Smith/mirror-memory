# LoCoMo Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-08T08:57:01.164067+00:00`
- **Mode**: `retrieval` | **PA Top-K**: `8` | **RAG Top-K**: `15` | **Consolidation**: `none`
- **Scope**: `10` conversations, `5882` turns, `1986` QAs
- **Embedding**: `offline-fts5-only` | **LLM**: `none`

## 1. Head-to-Head Summary (Non-Adversarial QAs: Cat 1–4)

| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Context Preserved | Avg Excerpts | Avg Context Chars | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | **75.5%** | **68.6%** | 0.443 | 68.6% | 14.16 | 2843.9 | 9.33 / 11.12 |
| **Pure-RAG baseline** | **70.1%** | **63.2%** | 0.438 | 63.2% | 14.96 | 2802.3 | 6.71 / 7.96 |

## 2. Per-Category Breakdown (`mirror-pa-core` vs `Pure-RAG`)

| Category | N | PA Any-Hit | RAG Any-Hit | PA Full-Recall | RAG Full-Recall | PA MRR | RAG MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop` | 841 | 82.2% | 72.8% | 81.0% | 71.4% | 0.486 | 0.476 |
| `temporal` | 321 | 76.3% | 77.3% | 73.4% | 74.2% | 0.525 | 0.527 |
| `multi_hop` | 282 | 66.0% | 63.5% | 38.3% | 37.2% | 0.291 | 0.289 |
| `open_domain` | 96 | 42.7% | 41.7% | 32.7% | 30.7% | 0.234 | 0.233 |
| `adversarial` | 446 | 83.2% | 70.9% | 82.8% | 70.2% | 0.461 | 0.448 |

## 3. Funnel Failure Attribution (`mirror-pa-core`)

- `missed_all_evidence`: **377**
- `partial_evidence_only`: **197**

## 4. Storage & Ingest Telemetry

- Ingest wall time (`mirror-pa-core`): **1.03s**
- Consolidation wall time: **0.0s**
- Total SQLite DB size across evaluated spaces: **4.426 MB**
- Embedding API batches / cache hits: **0 / 0**
