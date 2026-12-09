# LoCoMo Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-09T06:48:04.424721+00:00`
- **Mode**: `full` | **PA Top-K**: `8` | **RAG Top-K**: `15` | **Consolidation**: `none`
- **Scope**: `10` conversations, `5882` turns, `1986` QAs
- **Embedding**: `text-embedding-v4:1024` | **LLM**: `deepseek-v4.1-flash-1017-direct`

## 1. Head-to-Head Summary (Non-Adversarial QAs: Cat 1–4)

| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Gate Preserved | Token F1 | Judge Acc | Adv Abstention | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | 82.0% | 75.2% | 0.525 | 75.2% | 0.404 | **66.8%** | 88.1% | 12.26 / 13.99 |
| **Pure-RAG baseline** | 82.0% | 74.8% | 0.528 | 74.8% | 0.407 | **65.9%** | 87.4% | 17.6 / 19.83 |

## 2. Per-Category Breakdown (`mirror-pa-core` vs `Pure-RAG`)

| Category | N | PA Any-Hit | RAG Any-Hit | PA Full-Recall | RAG Full-Recall | PA MRR | RAG MRR | PA Judge | RAG Judge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop` | 841 | 87.0% | 83.5% | 86.1% | 82.3% | 0.556 | 0.554 | 80.1% | 76.0% |
| `temporal` | 321 | 85.0% | 88.2% | 81.6% | 84.8% | 0.626 | 0.640 | 71.0% | 74.5% |
| `multi_hop` | 282 | 74.5% | 78.7% | 47.6% | 50.5% | 0.398 | 0.405 | 33.7% | 37.2% |
| `open_domain` | 96 | 50.0% | 58.3% | 39.0% | 46.2% | 0.284 | 0.290 | 32.3% | 33.3% |
| `adversarial` | 446 | 88.3% | 75.8% | 87.8% | 74.4% | 0.497 | 0.470 | 88.1% | 87.4% |

## 3. Paired Significance (Exact Two-Sided McNemar Test)

| Slice | N | Both OK | PA Only | RAG Only | Both Wrong | Delta | Exact p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overall_all` | 1986 | 1297 | 124 | 108 | 457 | +0.8% | 0.3247 |
| `overall_non_adv` | 1540 | 921 | 107 | 94 | 418 | +0.8% | 0.3974 |
| `single_hop` | 841 | 600 | 74 | 39 | 128 | +4.2% | 0.0013 |
| `temporal` | 321 | 217 | 11 | 22 | 71 | -3.4% | 0.0801 |
| `multi_hop` | 282 | 78 | 17 | 27 | 160 | -3.5% | 0.1742 |
| `open_domain` | 96 | 26 | 5 | 6 | 59 | -1.0% | 1.0000 |
| `adversarial` | 446 | 376 | 17 | 14 | 39 | +0.7% | 0.7201 |

## 4. Funnel Failure Attribution (`mirror-pa-core`)

- `missed_all_evidence`: **232**
- `partial_evidence_only`: **149**
- `llm_reasoning_error`: **131**
- `adversarial_hallucination`: **53**

## 5. Storage & Ingest Telemetry

- Ingest wall time (`mirror-pa-core`): **2.6s**
- Consolidation wall time: **0.0s** | Active structured items: **0**
- Total SQLite DB size across evaluated spaces: **27.337 MB**
- Embedding API batches / cache hits: **0 / 25590**
