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

## 4. Run Tests & LoCoMo Benchmark

```bash
PYTHONPATH=src:. python3 -W error -m unittest discover -s tests -v
```

Full 3-tier official LoCoMo ablation (**10 conversations / 5,882 turns / 1,986 QAs**, zero tuning, same-budget vs `Pure-RAG@15`, `text-embedding-v4:1024` + `deepseek-v4.1-flash-1017-direct` — [L1+L2 report](./benchmarks/reports/locomo_full10_ds_online_official.md) · [L1-only report](./benchmarks/reports/locomo_full10_ds_none_ablation.md)):
- **Non-Adversarial (N=1,540)**: `Pure-RAG@15` 65.9% → `PA-L1 Only` 66.8% → **`PA Full (L1+L2)` 76.4%** (**+9.6 pp** from L2, `p = 3.26 × 10⁻²²`; **+10.5 pp** total, `p = 5.30 × 10⁻²³`)
- **Overall All (N=1,986)**: `Pure-RAG@15` 70.7% → `PA-L1 Only` 71.6% → **`PA Full (L1+L2)` 78.4%** (**+7.7 pp**, `p = 6.39 × 10⁻¹⁸`)
- **`single_hop`**: 76.0% → 80.1% (`p = 0.0013`) → **87.4%** (**+11.4 pp**) · **`multi_hop`**: 37.2% → 33.7% → **54.6%** (**+20.9 pp** from L2, `p = 4.63 × 10⁻¹¹`) · **`adversarial`**: 87.4% / **88.1%** / 85.7% (n.s.)
- **9/10** conversations won · **37.4 MB** total SQLite · **p95 69.2 ms** online recall.

Stratified **LongMemEval-S** 3-tier ablation (**101 QAs / 49,792 turns**, `seed=42`, zero tuning — [L1+L2](./benchmarks/reports/longmemeval_strat100_emb_online.md) · [L1-only](./benchmarks/reports/longmemeval_strat100_emb_none.md)):
- **Layer 2 Consolidation Gain (`L2 vs L1`)**: **+9.5 pp** non-abs (`72.6% → 82.1%`, `p = 0.012`), **+8.9 pp** overall (`74.3% → 83.2%`, `p = 0.012`)
- **Overall vs `Pure-RAG@15`**: **83.2%** vs 82.2% using **25% fewer chunks** (`11.15` vs `14.93`); **100.0%** on `knowledge-update`, `single-session-user`, `single-session-assistant`, and `abstention`; **88.9%** on `temporal-reasoning`.
