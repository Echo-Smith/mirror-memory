# LoCoMo Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-08T12:36:55.826633+00:00`
- **Mode**: `full` | **PA Top-K**: `8` | **RAG Top-K**: `15` | **Consolidation**: `none`
- **Scope**: `2` conversations, `788` turns, `304` QAs
- **Embedding**: `text-embedding-v4:1024` | **LLM**: `deepseek-flash@https://api.deepseek.com`

## 1. Head-to-Head Summary (Non-Adversarial QAs: Cat 1–4)

| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Gate Preserved | Token F1 | Judge Acc | Adv Abstention | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | 86.3% | 80.8% | 0.526 | 80.8% | 0.355 | **73.0%** | 83.1% | 7.91 / 8.3 |
| **Pure-RAG baseline** | 83.7% | 78.1% | 0.524 | 78.1% | 0.371 | **72.5%** | 81.7% | 11.48 / 11.97 |

## 2. Per-Category Breakdown (`mirror-pa-core` vs `Pure-RAG`)

| Category | N | PA Any-Hit | RAG Any-Hit | PA Full-Recall | RAG Full-Recall | PA MRR | RAG MRR | PA Judge | RAG Judge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop` | 114 | 89.5% | 79.8% | 88.6% | 79.0% | 0.488 | 0.474 | 82.5% | 78.1% |
| `temporal` | 63 | 98.4% | 100.0% | 98.4% | 100.0% | 0.787 | 0.795 | 92.1% | 95.2% |
| `multi_hop` | 43 | 69.8% | 74.4% | 44.5% | 50.2% | 0.323 | 0.319 | 32.6% | 37.2% |
| `open_domain` | 13 | 53.8% | 69.2% | 46.2% | 57.7% | 0.274 | 0.323 | 30.8% | 30.8% |
| `adversarial` | 71 | 93.0% | 77.5% | 93.0% | 76.8% | 0.512 | 0.471 | 83.1% | 81.7% |

## 3. Funnel Failure Attribution (`mirror-pa-core`)

- `missed_all_evidence`: **23**
- `llm_reasoning_error`: **22**
- `partial_evidence_only`: **18**
- `adversarial_hallucination`: **12**

## 4. Storage & Ingest Telemetry

- Ingest wall time (`mirror-pa-core`): **0.34s**
- Consolidation wall time: **0.0s**
- Total SQLite DB size across evaluated spaces: **3.683 MB**
- Embedding API batches / cache hits: **0 / 3580**
