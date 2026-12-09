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

Evaluated on all **10 official LoCoMo conversations** (5,882 turns, 1,986 QAs; zero benchmark hyperparameter tuning) against a same-budget `Pure-RAG@15` baseline using identical inputs, `text-embedding-v4:1024`, and `deepseek-v4.1-flash-1017-direct` ([full report](./mirror-pa-core/benchmarks/reports/locomo_full10_ds_online_official.md)):

| Metric | `mirror-pa-core` (`k=8 + ±1 + L2`) | `Pure-RAG@15` | Delta | Exact McNemar `p` |
| :--- | :---: | :---: | :---: | :---: |
| **Non-Adversarial (Cat 1–4, N=1,540)** | **76.4%** | 65.9% | **+10.5 pp** | `5.30 × 10⁻²³` |
| **Overall All (Cat 1–5, N=1,986)** | **78.4%** | 70.7% | **+7.7 pp** | `6.39 × 10⁻¹⁸` |
| `single_hop` (N=841) | **87.4%** | 76.0% | **+11.4 pp** | `4.49 × 10⁻¹⁷` |
| `multi_hop` (N=282) | **54.6%** | 37.2% | **+17.4 pp** | `8.41 × 10⁻⁸` |
| `temporal` (N=321) | **77.3%** | 74.5% | +2.8 pp | `0.2110` |
| `open_domain` (N=96) | **40.6%** | 33.3% | +7.3 pp | `0.0923` |
| `adversarial` abstention (N=446) | 85.7% | **87.4%** | -1.8 pp | `0.2912` (n.s.) |

- Wins on **9 / 10** conversations; total SQLite footprint **37.4 MB**; online recall latency **p50 38.9 ms / p95 69.2 ms**.

---

## Research Prototype: `mirror-prototype`

All original commit history is preserved under [`mirror-prototype/`](./mirror-prototype/). See [`mirror-prototype/README.md`](./mirror-prototype/README.md) ([中文](./mirror-prototype/README.zh.md)) for architecture details, benchmarks, and database setup.

## License

Apache-2.0 — see [`LICENSE`](./LICENSE).
