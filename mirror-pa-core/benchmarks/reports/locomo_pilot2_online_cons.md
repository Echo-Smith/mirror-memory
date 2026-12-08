# LoCoMo Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-08T14:56:46.723769+00:00`
- **Mode**: `full` | **PA Top-K**: `8` | **RAG Top-K**: `15` | **Consolidation**: `online`
- **Scope**: `2` conversations, `788` turns, `304` QAs
- **Embedding**: `text-embedding-v4:1024` | **LLM**: `deepseek-flash@https://api.deepseek.com`

## 1. Head-to-Head Summary (Non-Adversarial QAs: Cat 1–4)

| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Gate Preserved | Token F1 | Judge Acc | Adv Abstention | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | 86.3% | 80.8% | 0.526 | 80.8% | 0.339 | **79.4%** | 81.7% | 20.28 / 22.1 |
| **Pure-RAG baseline** | 83.7% | 78.1% | 0.524 | 78.1% | 0.386 | **72.5%** | 80.3% | 11.86 / 12.43 |

## 2. Per-Category Breakdown (`mirror-pa-core` vs `Pure-RAG`)

| Category | N | PA Any-Hit | RAG Any-Hit | PA Full-Recall | RAG Full-Recall | PA MRR | RAG MRR | PA Judge | RAG Judge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop` | 114 | 89.5% | 79.8% | 88.6% | 79.0% | 0.488 | 0.474 | 86.8% | 78.1% |
| `temporal` | 63 | 98.4% | 100.0% | 98.4% | 100.0% | 0.787 | 0.795 | 90.5% | 92.1% |
| `multi_hop` | 43 | 69.8% | 74.4% | 44.5% | 50.2% | 0.323 | 0.319 | 53.5% | 41.9% |
| `open_domain` | 13 | 53.8% | 69.2% | 46.2% | 57.7% | 0.274 | 0.323 | 46.2% | 30.8% |
| `adversarial` | 71 | 93.0% | 77.5% | 93.0% | 76.8% | 0.512 | 0.471 | 81.7% | 80.3% |

## 3. Funnel Failure Attribution (`mirror-pa-core`)

- `llm_reasoning_error`: **23**
- `partial_evidence_only`: **14**
- `adversarial_hallucination`: **13**
- `missed_all_evidence`: **11**

## 4. Storage & Ingest Telemetry

- Ingest wall time (`mirror-pa-core`): **0.34s**
- Consolidation wall time: **1957.13s** | Active structured items: **199**
- Total SQLite DB size across evaluated spaces: **5.34 MB**
- Embedding API batches / cache hits: **311 / 3580**
