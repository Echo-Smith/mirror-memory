# `mirror-pa-core` (`agent-memory-core`)

[English](./README.md) | [中文](./README.zh.md)

零第三方依赖、本地优先、提供方无关的**通用 AI 记忆组件**（Python SDK · 无头 HTTP `/v1` API · 标准 MCP Server · 可选可视化调试台）。

---

## 核心特性

1. **多命名空间严格隔离（`MemoryHub`）**：按 `namespace`（用户 / 项目 / Agent）彻底隔离 SQLite WAL 数据库与 Markdown 档案，零跨租户串台风险。
2. **可插拔场景预设（`MemoryProfile`）**：
   - `general`（默认）：通用助手（`facts.md / people.md / timeline.md / constraints.md / notes.md`）
   - `companion`：个人陪伴（强化情绪变化弧线 `affect_shift`、跨天压力轨迹升格与低落防打岔门控）
   - `coding`：工程代码协作（`architecture.md / team.md / roadmap.md / constraints.md / debug_lessons.md`）
   - 自定义：直接构造 `MemoryProfile(...)` 传入任意轨道、半衰期与门控阈值。
3. **提供方无关**：支持任意 OpenAI 兼容 LLM（OpenAI / OpenCode Zen / DeepSeek / Ollama / vLLM / 自定义函数）与 DashScope 原生 `text-embedding-v4` / OpenAI 兼容向量模型，零 Key 时自动降级离线规则引擎。
4. **高性能本地存储 + 零锁定**：SQLite WAL + FTS5 + 紧凑二进制 `float32 BLOB` 向量（1,000 条 1024 维约 ~5 MB，本地检索 ~16 ms），支持任意 `metadata` 过滤与 **JSONL 便携导入/导出**。
5. **时间优先 + 五重非补偿门控 + 原子遗忘**：模糊时间保真、前瞻自动日落、三分类事实冲突（`evolution / correction / disputed`）、情绪弧线隔离、硬约束内存向量复核与 SHA-256 不可逆墓碑。

---

## 1. Python SDK 快速上手

```python
from agent_memory import MemoryHub, LLMConfig, EmbeddingConfig

hub = MemoryHub(
    "./memory_data",
    default_profile="general",
    # 可选：接入任意 OpenAI 兼容 LLM 与 DashScope/OpenAI Embedding；不填则纯离线运行
    # llm_config=LLMConfig(base_url="...", api_key="...", model="..."),
    # embedding_config=EmbeddingConfig(base_url="https://dashscope.aliyuncs.com/api/v1", api_key="...", model="text-embedding-v4"),
)

# 1. 工程项目空间（coding 预设）
code_mem = hub.space("project_backend", profile="coding")
code_mem.observe("本项目统一使用 pytest，严禁直接修改 migrations/ 目录。", metadata={"repo": "api"})
code_mem.consolidate()
pkt = code_mem.recall("怎么跑测试？我可以改 migrations 吗？")
print(pkt.rendered_context)

# 2. 个人陪伴空间（companion 预设，完全与 project_backend 隔离）
life_mem = hub.space("user_alice", profile="companion")
life_mem.observe("这份工作真让我透不过气，好想离职。")
life_mem.consolidate()

# 3. 便携 JSONL 导出 / 导入（零 SQLite 锁定）
dump = code_mem.export_jsonl()
hub.space("project_backup", profile="coding").import_jsonl(dump)
```

---

## 2. 无头 HTTP `/v1` API（任意语言 / 框架直接接入）

```bash
# 纯无头模式（推荐用于服务端 / Sidecar）
PYTHONPATH=src python3 -m agent_memory.cli serve-api --data-dir ./memory_data --port 8790 --api-key my-secret

# 或带可选可视化调试面板（浏览器访问 http://127.0.0.1:8790/）
PYTHONPATH=src python3 -m agent_memory.cli studio --data-dir ./memory_data --port 8790
```

核心接口：
- `GET  /v1/health` · `GET/POST /v1/namespaces` · `DELETE /v1/namespaces/<ns>`
- `POST /v1/memory/observe` · `/recall` · `/consolidate` · `/forget` · `/items` · `/notes` · `/export` · `/import` · `/reindex` · `/status`
- `GET/POST /v1/providers` · `POST /v1/providers/test`

---

## 3. 标准 MCP Server（Antigravity / OpenCode / Claude Code / Cursor）

```bash
# 生成通用 mcpServers JSON
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client standard

# 生成 OpenCode opencode.json 配置
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client opencode

# 生成 macOS launchd 每日 03:15 静默巩固配置
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client launchd
```

所有 8 个 MCP 工具（`memory_recall / observe / consolidate / forget / list / note / namespaces / status`）均原生支持 `namespace` 与 `profile` 参数，资源 URI 为 `memory://<namespace>/<filename>`。

---

## 4. 运行测试与公开集基准

```bash
PYTHONPATH=src:. python3 -W error -m unittest discover -s tests -v
```

官方全量 **LoCoMo（10 段对话 / 5,882 轮 / 1,986 题）** 零调参同预算三档消融（`text-embedding-v4:1024` + `deepseek-v4.1-flash-1017-direct`；报告：[完整双层 L1+L2](./benchmarks/reports/locomo_full10_ds_online_official.md) · [纯 L1 消融](./benchmarks/reports/locomo_full10_ds_none_ablation.md)）：
- **非对抗总分（N=1,540）**：`Pure-RAG@15` 65.9% → `PA-L1 Only` 66.8% → **`PA Full (L1+L2)` 76.4%**（L2 净增 **+9.6 pp**, `p = 3.26 × 10⁻²²`；总计 **+10.5 pp**, `p = 5.30 × 10⁻²³`）
- **全量总分（N=1,986）**：`Pure-RAG@15` 70.7% → `PA-L1 Only` 71.6% → **`PA Full (L1+L2)` 78.4%**（**+7.7 pp**, `p = 6.39 × 10⁻¹⁸`）
- **`single_hop`**：76.0% → 80.1%（`p = 0.0013`）→ **87.4%**（**+11.4 pp**） · **`multi_hop`**：37.2% → 33.7% → **54.6%**（L2 净增 **+20.9 pp**, `p = 4.63 × 10⁻¹¹`） · **`adversarial`**：87.4% / **88.1%** / 85.7%（无显著差异）
- **9/10** 对话胜出 · 全库 **37.4 MB** · 在线召回 **p95 69.2 ms**。

**LongMemEval-S** 分层三档消融（**101 题 / 49,792 轮**，`seed=42`，零调参；报告：[L1+L2](./benchmarks/reports/longmemeval_strat100_emb_online.md) · [纯 L1](./benchmarks/reports/longmemeval_strat100_emb_none.md)）：
- **Layer 2 睡眠巩固净增益（`L2 vs L1`）**：非拒答 **+9.5 pp**（`72.6% → 82.1%`, `p = 0.012`）、总体 **+8.9 pp**（`74.3% → 83.2%`, `p = 0.012`）
- **总体对比 `Pure-RAG@15`**：**83.2%** vs 82.2%（少用 **25%** 片段：`11.15` vs `14.93`）；`knowledge-update`、`single-session-user`、`single-session-assistant`、`abstention` 均达 **100.0%**，`temporal-reasoning` 达 **88.9%**。
