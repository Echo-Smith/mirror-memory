# LongMemEval-S Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-09T08:45:42.618319+00:00` | **Git**: `c998274`
- **Mode**: `full` | **PA Top-K**: `8` | **RAG Top-K**: `15` | **Consolidation**: `online`
- **Scope**: `101` QAs (non-abs=95, abs=6), `49792` turns
- **Embedding**: `text-embedding-v4:1024` | **LLM**: `deepseek-v4.1-flash-1017-direct`

## 1. Head-to-Head Summary

| System | Sess Any-Hit (Non-Abs) | Sess Full-Recall | Turn Any-Hit | Sess MRR | **Overall Judge Acc** | Non-Abs Judge | Abs Acc | Avg Chunks | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | 99.0% | 92.5% | 95.8% | 0.939 | **83.2%** | 82.1% | 100.0% | 11.15 | 26.79 / 56.18 |
| **Pure-RAG baseline** | 99.0% | 97.2% | 97.9% | 0.958 | **82.2%** | 81.0% | 100.0% | 14.93 | 38.41 / 43.49 |

## 2. Per-Question-Type Breakdown

| Question Type | N | PA Sess-Hit | RAG Sess-Hit | PA Full-Sess | RAG Full-Sess | PA Turn-Hit | RAG Turn-Hit | PA Judge | RAG Judge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-session-user` | 14 | 100.0% | 100.0% | 100.0% | 100.0% | 78.6% | 78.6% | 100.0% | 100.0% |
| `single-session-assistant` | 11 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `single-session-preference` | 6 | 100.0% | 100.0% | 100.0% | 100.0% | 83.3% | 83.3% | 66.7% | 50.0% |
| `knowledge-update` | 16 | 100.0% | 100.0% | 96.9% | 100.0% | 93.8% | 93.8% | 100.0% | 93.8% |
| `temporal-reasoning` | 27 | 96.3% | 96.3% | 87.5% | 93.1% | 96.3% | 96.3% | 88.9% | 85.2% |
| `multi-session` | 27 | 100.0% | 100.0% | 83.2% | 97.2% | 88.9% | 96.3% | 55.6% | 63.0% |

## 3. Paired Significance (Exact Two-Sided McNemar Test)

| Slice | N | Both OK | PA Only | RAG Only | Both Wrong | Delta | Exact p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overall_all` | 101 | 80 | 4 | 3 | 14 | +1.0% | 1.0000 |
| `overall_non_abs` | 95 | 74 | 4 | 3 | 14 | +1.1% | 1.0000 |
| `abstention` | 6 | 6 | 0 | 0 | 0 | +0.0% | 1.0000 |
| `single-session-user` | 14 | 14 | 0 | 0 | 0 | +0.0% | 1.0000 |
| `single-session-assistant` | 11 | 11 | 0 | 0 | 0 | +0.0% | 1.0000 |
| `single-session-preference` | 6 | 3 | 1 | 0 | 2 | +16.7% | 1.0000 |
| `knowledge-update` | 16 | 15 | 1 | 0 | 0 | +6.2% | 1.0000 |
| `temporal-reasoning` | 27 | 23 | 1 | 0 | 3 | +3.7% | 1.0000 |
| `multi-session` | 27 | 14 | 1 | 3 | 9 | -7.4% | 0.6250 |

## 4. Funnel Failure Attribution (`mirror-pa-core`)

- `llm_reasoning_error`: **8**
- `partial_sessions_only`: **7**
- `api_error`: **1**
- `missed_all_sessions`: **1**

## 5. Telemetry

- Ingest wall time: **51.91s** | Consolidation wall time: **0.0s** | Active structured items: **7626**
- Embedding API batches / cache hits: **0 / 154532** | QA cache hits: **0** | QA errors: **2**
