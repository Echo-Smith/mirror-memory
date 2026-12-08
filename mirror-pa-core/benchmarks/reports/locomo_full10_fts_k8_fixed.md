# LoCoMo Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-08T08:52:17.617767+00:00`
- **Mode**: `retrieval` | **Top-K**: `8` | **Consolidation**: `none`
- **Scope**: `10` conversations, `5882` turns, `1986` QAs
- **Embedding**: `offline-fts5-only` | **LLM**: `none`

## 1. Head-to-Head Summary (Non-Adversarial QAs: Cat 1–4)

| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Context Preserved | Gate Drops | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | **63.2%** | **56.7%** | 0.431 | 56.7% | 0 | 8.83 / 10.72 |
| **Pure-RAG baseline** | **63.2%** | **56.7%** | 0.431 | 56.7% | 0 | 6.4 / 7.89 |

## 2. Per-Category Breakdown (`mirror-pa-core` vs `Pure-RAG`)

| Category | N | PA Any-Hit | RAG Any-Hit | PA Full-Recall | RAG Full-Recall | PA MRR | RAG MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop` | 841 | 65.5% | 65.6% | 64.2% | 64.4% | 0.470 | 0.470 |
| `temporal` | 321 | 71.7% | 71.3% | 68.6% | 68.4% | 0.520 | 0.521 |
| `multi_hop` | 282 | 54.6% | 54.6% | 29.5% | 29.5% | 0.280 | 0.281 |
| `open_domain` | 96 | 40.6% | 40.6% | 30.0% | 30.0% | 0.232 | 0.232 |
| `adversarial` | 446 | 64.3% | 64.3% | 63.8% | 63.8% | 0.442 | 0.442 |

## 3. Funnel Failure Attribution (`mirror-pa-core`)

- `missed_all_evidence`: **566**
- `partial_evidence_only`: **181**

## 4. Storage & Ingest Telemetry

- Ingest wall time (`mirror-pa-core`): **0.96s**
- Consolidation wall time: **0.0s**
- Total SQLite DB size across evaluated spaces: **4.126 MB**
- Embedding API batches / cache hits: **0 / 0**
