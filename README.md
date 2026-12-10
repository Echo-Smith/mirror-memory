# mirror-memory

[English](./README.md) | [中文](./README.zh.md)

A unified AI Agent memory repository containing two independent projects: a production-oriented universal PA memory component and the earlier research prototype.

## Repository Structure

| Directory | Role | Summary |
| :--- | :--- | :--- |
| **[`mirror-pa-core/`](./mirror-pa-core/)** | **Universal PA Memory Component** | Zero-dependency (Python 3.10+ stdlib) universal memory engine for personal assistants and general AI agents. Supports isolated multi-namespace vaults, pluggable `MemoryProfile` presets (`general` / `companion` / `coding` / custom), temporal-first modeling, 3-way factual conflict vs. affect-shift separation, Five-Check Gate, compact `float32 BLOB` hybrid retrieval (FTS5 + dense vectors), SHA-256 forget tombstones, and portable JSONL export/import. Delivered via **Python SDK**, **Headless HTTP `/v1` API**, **Multi-Namespace MCP Server (`stdio`)**, and an **optional Studio UI**. |
| **[`mirror-prototype/`](./mirror-prototype/)** | **Research Prototype** | Earlier structured-Belief memory prototype featuring 7-factor confidence scoring, K1/K2/K3 three-tier extraction, dual-database support (SQLite / PostgreSQL), tenancy isolation, deletion-log replay, and M0–M4 performance benchmarks. |

---

## Quickstart: `mirror-pa-core`

Full documentation: [`mirror-pa-core/README.md`](./mirror-pa-core/README.md)

### 1. Python SDK

```python
from agent_memory import MemoryHub

hub = MemoryHub("./memory_data")
mem = hub.space("project_alpha", profile="coding")
mem.observe("Use pytest for tests; never modify migrations/ directly.", metadata={"env": "prod"})
mem.consolidate()

packet = mem.recall("Any rules before touching migrations?", metadata_filter={"env": "prod"})
print(packet.rendered_context)
```

### 2. Headless HTTP `/v1` API & Optional Visual Studio

```bash
cd mirror-pa-core

# Headless REST API (add --api-key for Bearer auth)
PYTHONPATH=src python3 -m agent_memory.cli serve-api --data-dir ./memory_data --port 8790

# Optional visual debugger UI at http://127.0.0.1:8790/
PYTHONPATH=src python3 -m agent_memory.cli studio --data-dir ./memory_data --port 8790
```

### 3. Standard MCP Server (`stdio`)

```bash
cd mirror-pa-core
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client standard   # Antigravity / Claude / Cursor
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client opencode   # OpenCode
```

### 4. Run Tests

```bash
cd mirror-pa-core
PYTHONPATH=src:. python3 -W error -m unittest discover -s tests -v
```

---

## Benchmark Results (`mirror-pa-core` v2.1 — Character-Budget-Matched & 2×2 Factorial)

> **Methodology Note (v2.1 Update):** Earlier archived v1 reports (`locomo_full10_ds_*` / `longmemeval_strat100_emb_*`) rendered all Layer 2 cards uncapped (up to ~35.8k chars vs. ~3.0k chars for `Pure-RAG@15`), confounding consolidation gains with prompt length. The v2.1 evaluations below introduce **Query-Scoped Top-K Layer 2 Budgeting**, **5-turn high-recall consolidation**, **singleton `topic_key` overwrite guards**, and **chronological L1+L2 rendering**, evaluated against `Pure-RAG@k` at approximately matched average rendered-context character budgets using identical `qwen3.8-flash` (DashScope API; `enable_thinking=False` only for offline consolidation) and `text-embedding-v4:1024` embeddings.

### 1. LoCoMo (301 Stratified Non-Adversarial QAs across all 10 Dialogues, `errors=0`)

Report: [`token_matched_locomo_qwen3.8_v2_1_factorial_strat300.md`](./mirror-pa-core/benchmarks/reports/token_matched_locomo_qwen3.8_v2_1_factorial_strat300.md) (commit `9d86e0a`)

| Configuration | Avg Chars | Pred Ch. | **Judge Acc** | Token F1 | Single | Multi | Temp | Open |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pure-RAG@15` | 2,981 | 33.1 | 65.1% | 0.563 | 76.4% | 27.8% | 74.2% | 45.0% |
| `PA-L1` (12/14+nb2, chrono) | 2,937 | 34.0 | **67.1%** | 0.548 | 78.8% | 31.5% | 71.0% | **55.0%** |
| `L2-Only@15` (user-only L2) | 2,164 | 34.2 | 62.1% | 0.459 | 72.7% | 38.9% | 61.3% | 40.0% |
| `Pure-RAG@30` | 5,728 | 37.6 | 67.8% | 0.572 | 80.6% | 33.3% | 69.3% | 50.0% |
| `RAG@15 + L2@15` (2×2 hybrid) | 5,148 | 36.9 | 71.4% | 0.545 | 83.6% | 38.9% | 74.2% | 50.0% |
| **`PA-L2@15`** (v2.1 bounded) | **5,054** | 38.7 | **72.1%** | 0.526 | **84.2%** | **40.7%** | **74.2%** | 50.0% |
| `Pure-RAG@45` | 8,375 | 38.1 | 70.1% | 0.576 | 83.6% | 33.3% | 75.8% | 40.0% |
| `RAG@15 + L2@40` (2×2 hybrid) | 8,601 | 39.3 | 72.8% | 0.531 | **86.1%** | 42.6% | 72.6% | 45.0% |
| **`PA-L2@40`** (v2.1 bounded) | 8,507 | 37.4 | **73.4%** | 0.535 | 83.6% | **44.4%** | **79.0%** | **50.0%** |
| `Pure-RAG@75` | 13,570 | 39.2 | 72.8% | **0.598** | 84.2% | 44.4% | 75.8% | 45.0% |
| `Pure-RAG@125` | 22,246 | 40.2 | 75.1% | 0.594 | 86.1% | 44.4% | 82.3% | 45.0% |
| **`PA-L2-Uncapped`** | 38,752 | 41.6 | **76.7%** | 0.564 | **86.7%** | **50.0%** | **83.9%** | 45.0% |

- `PA-L2@40` vs `Pure-RAG@45` (8.5k vs 8.4k chars): **+3.3 pp** Judge Acc (`7W / 1L / 2T` across 10 dialogues; dialogue-level cluster bootstrap 95% CI **`[+1.0, +5.9] pp`**), and edges out `Pure-RAG@75` (13.6k chars, 72.8%) with **37% fewer rendered context characters**.
- **Metric Divergence Caveat**: Surface **Token F1** trends in the opposite direction on LoCoMo (`0.535` vs `0.576` for `RAG@45` and `0.598` for `RAG@75`); both metrics are reported transparently.

### 2. LongMemEval-S (101 Stratified QAs, 49,792 turns)

Report: [`token_matched_lme_qwen3.8_v2_1_lme100.md`](./mirror-pa-core/benchmarks/reports/token_matched_lme_qwen3.8_v2_1_lme100.md) (commit `61a0cd0`)

- **`PA-L2@40`** (15.1k chars, `0 errors`): **94.1%** Judge Acc (`Token F1 = 0.314`, `100%` on `S-User`, `S-Asst`, `S-Pref`, `K-Upd`, `Temp`, and `Abs`; `77.8%` on `Multi-Session`).
- **vs `Pure-RAG@25`** (22.6k chars, 86.1%, 2 API errors): **+7.9 pp** (`9:1`, raw `p=0.0215`, error-excluded `N=99` `8:1 p=0.0391`, worst-case error ceiling `88.1%` / `8:2 p=0.1094`) using **33% fewer context characters**.
- **vs `Pure-RAG@45`** (41.8k chars, 91.1%, 1 API error): **+3.0 pp** (worst-case ceiling `92.1%`) using **64% fewer context characters**.
- **4-Cell Factorial Contrast**: `PA-L2@40` (94.1%) vs `RAG@15+L2@40` (87.1%, both `0 errors`) = **+6.9 pp** (`7:0`, `p=0.0156`; 4-cell DiD interaction **+9.9 pp**, 95% CI `[+4.0, +17.8] pp`). Stripping L1 (`L2-Only@15`) drops `single-session-assistant` to **9.1%**, demonstrating the limitation of user-only L2 when assistant turns must be recalled.
- **Deterministic Guardrail Unit Suite**: **60/60 (100.0%)** on zero-API retrieval-packet and storage invariants ([report](./mirror-pa-core/benchmarks/reports/safety_affect_stress_60.md)).

---

## Research Prototype: `mirror-prototype`

All original commit history is preserved under [`mirror-prototype/`](./mirror-prototype/). See [`mirror-prototype/README.md`](./mirror-prototype/README.md) ([中文](./mirror-prototype/README.zh.md)) for architecture details, benchmarks, and database setup.

## License

Apache-2.0 — see [`LICENSE`](./LICENSE).
