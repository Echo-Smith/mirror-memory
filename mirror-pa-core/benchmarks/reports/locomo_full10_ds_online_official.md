# LoCoMo Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-09T03:25:30.423237+00:00`
- **Mode**: `full` | **PA Top-K**: `8` | **RAG Top-K**: `15` | **Consolidation**: `online`
- **Scope**: `10` conversations, `5882` turns, `1986` QAs
- **Embedding**: `text-embedding-v4:1024` | **LLM**: `deepseek-v4.1-flash-1017-direct`

## 1. Head-to-Head Summary (Non-Adversarial QAs: Cat 1–4)

| System | Any-Ev Hit@K | Full-Ev Recall@K | MRR | Gate Preserved | Token F1 | Judge Acc | Adv Abstention | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | 82.0% | 75.2% | 0.525 | 73.9% | 0.386 | **76.4%** | 85.7% | 38.92 / 69.16 |
| **Pure-RAG baseline** | 82.0% | 74.8% | 0.528 | 74.8% | 0.407 | **65.9%** | 87.4% | 17.69 / 20.87 |

## 2. Per-Category Breakdown (`mirror-pa-core` vs `Pure-RAG`)

| Category | N | PA Any-Hit | RAG Any-Hit | PA Full-Recall | RAG Full-Recall | PA MRR | RAG MRR | PA Judge | RAG Judge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop` | 841 | 87.0% | 83.5% | 86.1% | 82.3% | 0.556 | 0.554 | 87.4% | 76.0% |
| `temporal` | 321 | 85.0% | 88.2% | 81.6% | 84.8% | 0.626 | 0.640 | 77.3% | 74.5% |
| `multi_hop` | 282 | 74.5% | 78.7% | 47.6% | 50.5% | 0.398 | 0.405 | 54.6% | 37.2% |
| `open_domain` | 96 | 50.0% | 58.3% | 39.0% | 46.2% | 0.284 | 0.290 | 40.6% | 33.3% |
| `adversarial` | 446 | 88.3% | 75.8% | 87.8% | 74.4% | 0.497 | 0.470 | 85.7% | 87.4% |

## 3. Paired Significance (Exact Two-Sided McNemar Test)

| Slice | N | Both OK | PA Only | RAG Only | Both Wrong | Delta | Exact p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overall_all` | 1986 | 1320 | 238 | 85 | 343 | +7.7% | 0.0000 |
| `overall_non_adv` | 1540 | 956 | 220 | 59 | 305 | +10.4% | 0.0000 |
| `single_hop` | 841 | 617 | 118 | 22 | 84 | +11.4% | 0.0000 |
| `temporal` | 321 | 223 | 25 | 16 | 57 | +2.8% | 0.2110 |
| `multi_hop` | 282 | 87 | 67 | 18 | 110 | +17.4% | 0.0000 |
| `open_domain` | 96 | 29 | 10 | 3 | 54 | +7.3% | 0.0923 |
| `adversarial` | 446 | 364 | 18 | 26 | 38 | -1.8% | 0.2912 |

## 4. Funnel Failure Attribution (`mirror-pa-core`)

- `missed_all_evidence`: **126**
- `llm_reasoning_error`: **123**
- `partial_evidence_only`: **106**
- `adversarial_hallucination`: **64**
- `gate_dropped_evidence`: **8**
- `api_error`: **1**

## 5. Storage & Ingest Telemetry

- Ingest wall time (`mirror-pa-core`): **4.95s**
- Consolidation wall time: **3239.38s** | Active structured items: **1828**
- Total SQLite DB size across evaluated spaces: **37.355 MB**
- Embedding API batches / cache hits: **2519 / 39878**
