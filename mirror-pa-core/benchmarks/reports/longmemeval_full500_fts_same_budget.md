# LongMemEval-S Benchmark Report — `mirror-pa-core` vs `Pure-RAG`

- **Date**: `2026-12-09T07:15:33.102740+00:00` | **Git**: `98244c9`
- **Mode**: `retrieval` | **PA Top-K**: `8` | **RAG Top-K**: `15` | **Consolidation**: `none`
- **Scope**: `500` QAs (non-abs=470, abs=30), `246738` turns
- **Embedding**: `offline-fts5-only` | **LLM**: `none`

## 1. Head-to-Head Summary

| System | Sess Any-Hit (Non-Abs) | Sess Full-Recall | Turn Any-Hit | Sess MRR | Avg Excerpts | Avg Context Chars | p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mirror-pa-core** | **96.6%** | **90.6%** | **90.0%** | 0.905 | 11.73 | 14177.5 | 32.16 / 41.11 |
| **Pure-RAG baseline** | **97.5%** | **94.2%** | **91.1%** | 0.907 | 14.89 | 14748.1 | 29.74 / 37.15 |

## 2. Per-Question-Type Breakdown

| Question Type | N | PA Sess-Hit | RAG Sess-Hit | PA Full-Sess | RAG Full-Sess | PA Turn-Hit | RAG Turn-Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `single-session-user` | 70 | 100.0% | 100.0% | 100.0% | 100.0% | 87.1% | 88.6% |
| `single-session-assistant` | 56 | 100.0% | 100.0% | 100.0% | 100.0% | 98.2% | 92.9% |
| `single-session-preference` | 30 | 76.7% | 86.7% | 76.7% | 86.7% | 63.3% | 60.0% |
| `knowledge-update` | 78 | 100.0% | 100.0% | 98.7% | 99.4% | 89.7% | 91.0% |
| `temporal-reasoning` | 133 | 94.7% | 94.7% | 86.0% | 89.5% | 86.5% | 88.7% |
| `multi-session` | 133 | 97.7% | 99.2% | 83.5% | 91.4% | 83.5% | 86.5% |

## 3. Paired Significance (Exact Two-Sided McNemar Test)

| Slice | N | Both OK | PA Only | RAG Only | Both Wrong | Delta | Exact p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `overall_all` | 500 | 483 | 0 | 5 | 12 | -1.0% | 0.0625 |
| `overall_non_abs` | 470 | 454 | 0 | 4 | 12 | -0.9% | 0.1250 |
| `abstention` | 30 | 29 | 0 | 1 | 0 | -3.3% | 1.0000 |
| `single-session-user` | 70 | 70 | 0 | 0 | 0 | +0.0% | 1.0000 |
| `single-session-assistant` | 56 | 56 | 0 | 0 | 0 | +0.0% | 1.0000 |
| `single-session-preference` | 30 | 23 | 0 | 3 | 4 | -10.0% | 0.2500 |
| `knowledge-update` | 78 | 78 | 0 | 0 | 0 | +0.0% | 1.0000 |
| `temporal-reasoning` | 133 | 126 | 0 | 0 | 7 | +0.0% | 1.0000 |
| `multi-session` | 133 | 130 | 0 | 2 | 1 | -1.5% | 0.5000 |

## 4. Funnel Failure Attribution (`mirror-pa-core`)

- `partial_sessions_only`: **62**
- `missed_all_sessions`: **16**

## 5. Telemetry

- Ingest wall time: **74.04s** | Consolidation wall time: **0.0s** | Active structured items: **0**
- Embedding API batches / cache hits: **0 / 0** | QA cache hits: **0** | QA errors: **0**
