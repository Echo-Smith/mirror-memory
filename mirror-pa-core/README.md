# `mirror-pa-core` (`agent-memory-core`)

[English](./README.md) | [中文](./README.zh.md)

Zero-dependency, local-first, provider-agnostic **universal AI memory component** delivered across four surfaces sharing one core engine: **Python SDK**, **Headless HTTP `/v1` API**, **Multi-Namespace MCP Server (`stdio`)**, and an **optional Studio debugger UI**.

---

## Key Capabilities

1. **Strict Multi-Namespace Isolation (`MemoryHub`)**: Isolates SQLite WAL databases and human-readable Markdown vaults per `namespace` (user / project / agent), with zero cross-tenant leakage.
2. **Pluggable Domain Presets (`MemoryProfile`)**:
   - `general` (default): Universal AI assistant (`facts.md`, `people.md`, `timeline.md`, `constraints.md`, `notes.md`)
   - `companion`: Personal companion AI (emotional arc `affect_shift` tracking, multi-day stress promotion, distressed anti-interruption gate)
   - `coding`: Software engineering & workspace assistant (`architecture.md`, `team.md`, `roadmap.md`, `constraints.md`, `debug_lessons.md`)
   - Custom: Instantiate `MemoryProfile(...)` directly with custom tracks, half-lives, and gate policies.
3. **Provider-Agnostic**: Works with any OpenAI-compatible LLM (OpenAI / OpenCode Zen / DeepSeek / Ollama / vLLM / custom callable) and DashScope native `text-embedding-v4` or OpenAI-compatible embeddings; automatically degrades to a deterministic offline rule engine when no API key is set.
4. **Compact Local Storage & Portability**: SQLite `WAL` + FTS5 + unit-normalized binary `float32 BLOB` vectors (~5 MB for 1,000 × 1024d vectors, ~16 ms local search), arbitrary `metadata` filtering, and lock-in-free **JSONL export/import**.
5. **Temporal-First + Five-Check Gate + Atomic Forget**: Fuzzy time preservation, prospective auto-sunset, 3-way factual conflict resolution (`evolution` / `correction` / `disputed`) separated from emotional shifts (`affect_shift`), cached dense-vector hard-boundary checks, and irreversible SHA-256 tombstones.

---

## 1. Python SDK

```python
from agent_memory import MemoryHub, LLMConfig, EmbeddingConfig

hub = MemoryHub(
    "./memory_data",
    default_profile="general",
    # Optional: plug in any OpenAI-compatible LLM and DashScope/OpenAI Embedding; works offline by default
    # llm_config=LLMConfig(base_url="...", api_key="...", model="..."),
    # embedding_config=EmbeddingConfig(base_url="https://dashscope.aliyuncs.com/api/v1", api_key="...", model="text-embedding-v4"),
)

# 1) Engineering workspace (coding profile)
code_mem = hub.space("project_backend", profile="coding")
code_mem.observe("Use pytest for unit tests; never modify migrations/ directly.", metadata={"repo": "api"})
code_mem.consolidate()
pkt = code_mem.recall("How should I run tests and handle migrations?")
print(pkt.rendered_context)

# 2) Personal companion space (completely isolated from project_backend)
life_mem = hub.space("user_alice", profile="companion")
life_mem.observe("Work has been overwhelming lately and I feel burned out.")
life_mem.consolidate()

# 3) Portable JSONL export / import (zero SQLite lock-in)
dump = code_mem.export_jsonl()
hub.space("project_backup", profile="coding").import_jsonl(dump)
```

---

## 2. Headless HTTP `/v1` API

```bash
# Headless API sidecar (recommended for backend/cross-language use)
PYTHONPATH=src python3 -m agent_memory.cli serve-api --data-dir ./memory_data --port 8790 --api-key my-secret

# Or mount the optional visual debugger UI at http://127.0.0.1:8790/
PYTHONPATH=src python3 -m agent_memory.cli studio --data-dir ./memory_data --port 8790
```

Endpoints:
- `GET  /v1/health` · `GET/POST /v1/namespaces` · `DELETE /v1/namespaces/<ns>`
- `POST /v1/memory/observe` · `/recall` · `/consolidate` · `/forget` · `/items` · `/notes` · `/export` · `/import` · `/reindex` · `/status`
- `GET/POST /v1/providers` · `POST /v1/providers/test`

---

## 3. Standard MCP Server (`stdio`)

```bash
# Generate standard mcpServers JSON (Antigravity / Claude Code / Cursor)
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client standard

# Generate OpenCode config
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client opencode

# Generate macOS launchd nightly sleep-worker plist
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client launchd
```

All 8 MCP tools (`memory_recall`, `memory_observe`, `memory_consolidate`, `memory_forget`, `memory_list`, `memory_note`, `memory_namespaces`, `memory_status`) natively accept `namespace` and `profile`, with dynamic resources exposed at `memory://<namespace>/<filename>`.

---

## 4. Run Tests & v2.1 Character-Budget-Matched Benchmarks

```bash
PYTHONPATH=src:. python3 -W error -m unittest discover -s tests -v
```

> **Note:** Earlier archived v1 reports (`locomo_full10_ds_*` / `longmemeval_strat100_emb_*`) rendered uncapped Layer 2 profiles (~35.8k vs ~3.0k chars). Use the v2.1 character-budget-matched reports below (`qwen3.8-flash` + `text-embedding-v4:1024`):

- **LoCoMo (301 stratified non-adv QAs across all 10 dialogues, `errors=0`, [report](./benchmarks/reports/token_matched_locomo_qwen3.8_v2_1_factorial_strat300.md))**:
  - `PA-L2@15` (5.1k chars): **72.1%** Judge Acc (`Token F1 = 0.526`) vs `Pure-RAG@30` (5.7k, 67.8%, `F1 = 0.572`) and `Pure-RAG@45` (8.4k, 70.1%, `F1 = 0.576`).
  - `PA-L2@40` (8.5k chars): **73.4%** Judge Acc (`Token F1 = 0.535`) vs `Pure-RAG@45` (8.4k, 70.1%, **+3.3 pp**, `7W/1L/2T`, dialogue cluster 95% CI `[+1.0, +5.9] pp`) and `Pure-RAG@75` (13.6k, 72.8%, `F1 = 0.598`). Note that surface Token F1 diverges in the opposite direction on LoCoMo.
- **LongMemEval-S (101 stratified QAs / 49,792 turns, [report](./benchmarks/reports/token_matched_lme_qwen3.8_v2_1_lme100.md))**:
  - `PA-L2@40` (15.1k chars, `0 errors`): **94.1%** Judge Acc (`Token F1 = 0.314`) vs `Pure-RAG@25` (22.6k, 86.1%, 2 API errors; raw `p=0.0215`, error-excluded `p=0.0391`, worst-case ceiling `88.1%` / `p=0.1094`) and `Pure-RAG@45` (41.8k, 91.1%, 1 error, ceiling `92.1%`).
  - 4-cell contrast: `PA-L2@40` (94.1%) vs `RAG@15+L2@40` (87.1%, both `0 errors`) = **+6.9 pp** (`7:0`, `p=0.0156`; DiD **+9.9 pp**, 95% CI `[+4.0, +17.8] pp`).
- **Deterministic Zero-API Guardrail Stress Suite**: **60/60 (100.0%)** ([report](./benchmarks/reports/safety_affect_stress_60.md)).
