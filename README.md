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

## Benchmark Highlights (`mirror-pa-core` on Official LoCoMo)

Full 3-tier ablation on all **10 official LoCoMo conversations** (5,882 turns, 1,986 QAs; zero benchmark hyperparameter tuning) against a same-budget `Pure-RAG@15` baseline using identical inputs, `text-embedding-v4:1024`, and `deepseek-v4.1-flash-1017-direct` ([L1+L2 report](./mirror-pa-core/benchmarks/reports/locomo_full10_ds_online_official.md) · [L1-only ablation](./mirror-pa-core/benchmarks/reports/locomo_full10_ds_none_ablation.md)):

| Metric | `Pure-RAG@15` | `PA-L1 Only` (`k=8 + ±1`) | **`PA Full (L1+L2)`** | L2 Ablation (`L2 vs L1`) | Full vs RAG (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Non-Adversarial (Cat 1–4, N=1,540)** | 65.9% | 66.8% | **76.4%** | **+9.6 pp** (`p=3.3×10⁻²²`) | **+10.5 pp** (`5.3×10⁻²³`) |
| **Overall All (Cat 1–5, N=1,986)** | 70.7% | 71.6% | **78.4%** | **+6.9 pp** (`p=2.0×10⁻¹⁶`) | **+7.7 pp** (`6.4×10⁻¹⁸`) |
| `single_hop` (N=841) | 76.0% | 80.1% (`p=0.0013`) | **87.4%** | **+7.3 pp** (`p=1.6×10⁻⁹`) | **+11.4 pp** (`4.5×10⁻¹⁷`) |
| `multi_hop` (N=282) | 37.2% | 33.7% | **54.6%** | **+20.9 pp** (`p=4.6×10⁻¹¹`) | **+17.4 pp** (`8.4×10⁻⁸`) |
| `temporal` (N=321) | 74.5% | 71.0% | **77.3%** | **+6.2 pp** (`p=0.0017`) | +2.8 pp (`0.211`) |
| `open_domain` (N=96) | 33.3% | 32.3% | **40.6%** | +8.3 pp (`p=0.096`) | +7.3 pp (`0.092`) |
| `adversarial` abstention (N=446) | 87.4% | **88.1%** | 85.7% | -2.5 pp (`p=0.108`, n.s.) | -1.8 pp (`0.291`, n.s.) |

- Wins on **9 / 10** conversations; total SQLite footprint **37.4 MB** (`27.3 MB` L1-only); online recall latency **p95 69.2 ms** (`14.0 ms` L1-only).

### Second Public Benchmark: LongMemEval-S (Stratified 101 QAs, 49,792 turns)

Reproducible 3-tier ablation on deterministic 20% stratified LongMemEval-S (`seed=42`, same model & embeddings, zero tuning; [L1+L2 report](./mirror-pa-core/benchmarks/reports/longmemeval_strat100_emb_online.md) · [L1-only report](./mirror-pa-core/benchmarks/reports/longmemeval_strat100_emb_none.md)):
- **Layer 2 Sleep Consolidation Gain (`L2 vs L1`)**: **+9.5 pp** on non-abstention (**72.6% → 82.1%**, McNemar `p = 0.012`) and **+8.9 pp** overall (**74.3% → 83.2%**, `p = 0.012`) — replicating the exact **+9.6 pp** Layer 2 gain observed on LoCoMo!
- **Overall vs `Pure-RAG@15`**: **83.2%** vs 82.2% (**+1.0 pp**) while using **25% fewer chunks** (`11.15` vs `14.93`), achieving **100.0%** on `knowledge-update` (16/16), **100.0%** on `single-session-user` (14/14), **100.0%** on `single-session-assistant` (11/11), **100.0%** on `abstention` (6/6), **88.9%** on `temporal-reasoning` (+3.7 pp vs RAG), and **66.7%** on `single-session-preference` (+16.7 pp vs RAG).

---

## Research Prototype: `mirror-prototype`

All original commit history is preserved under [`mirror-prototype/`](./mirror-prototype/). See [`mirror-prototype/README.md`](./mirror-prototype/README.md) ([中文](./mirror-prototype/README.zh.md)) for architecture details, benchmarks, and database setup.

## License

Apache-2.0 — see [`LICENSE`](./LICENSE).
