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
PYTHONPATH=src python3 -W error -m unittest discover -s tests -v
```

---

## Research Prototype: `mirror-prototype`

All original commit history is preserved under [`mirror-prototype/`](./mirror-prototype/). See [`mirror-prototype/README.md`](./mirror-prototype/README.md) ([中文](./mirror-prototype/README.zh.md)) for architecture details, benchmarks, and database setup.

## License

Apache-2.0 — see [`LICENSE`](./LICENSE).
