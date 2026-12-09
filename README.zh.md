# mirror-memory

[English](./README.md) | [中文](./README.zh.md)

AI Agent 记忆系统仓库，包含两个独立子项目：面向实际接入的通用 PA 记忆组件，以及早期探索用的研究原型项目。

## 仓库结构

| 目录 | 定位 | 简介 |
| :--- | :--- | :--- |
| **[`mirror-pa-core/`](./mirror-pa-core/)** | **通用 PA 记忆组件** | 零第三方依赖（纯 Python 3.10+ 标准库）的通用记忆引擎，面向个人助理与各类 AI Agent。支持多命名空间隔离、可插拔 `MemoryProfile` 预设（`general` / `companion` / `coding` / 自定义）、时间优先与前瞻日落、事实三路冲突与情绪变化弧线分流、五重门控、`float32 BLOB` 混合检索（FTS5 + 稠密向量）、SHA-256 不可逆遗忘墓碑及 JSONL 无锁迁移；提供 **Python SDK**、**无头 HTTP `/v1` API**、**多命名空间 MCP Server（`stdio`）** 与**可选 Studio 调试台**。 |
| **[`mirror-prototype/`](./mirror-prototype/)** | **研究原型项目** | 早期基于结构化 Belief（信念）与 7 因子置信度的研究原型，涵盖 K1/K2/K3 三层提取、SQLite / PostgreSQL 双库支持、多租户隔离、删除日志回放及 M0–M4 性能基准实验。 |

---

## 快速开始：`mirror-pa-core`

详细文档见 [`mirror-pa-core/README.zh.md`](./mirror-pa-core/README.zh.md)。

### 1. Python SDK

```python
from agent_memory import MemoryHub

hub = MemoryHub("./memory_data")
mem = hub.space("project_alpha", profile="coding")
mem.observe("仓库使用 pytest 跑单测，禁止直接修改 migrations/ 目录。", metadata={"env": "prod"})
mem.consolidate()

packet = mem.recall("修改 migrations 要注意什么？", metadata_filter={"env": "prod"})
print(packet.rendered_context)
```

### 2. 无头 HTTP `/v1` API 与可选可视化调试台

```bash
cd mirror-pa-core

# 启动纯无头 REST API（可加 --api-key 开启 Bearer 鉴权）
PYTHONPATH=src python3 -m agent_memory.cli serve-api --data-dir ./memory_data --port 8790

# 需要可视化调试时挂载 Studio 界面（http://127.0.0.1:8790/）
PYTHONPATH=src python3 -m agent_memory.cli studio --data-dir ./memory_data --port 8790
```

### 3. 标准 MCP Server（`stdio`）

```bash
cd mirror-pa-core
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client standard   # Antigravity / Claude / Cursor
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client opencode   # OpenCode
```

### 4. 运行测试

```bash
cd mirror-pa-core
PYTHONPATH=src:. python3 -W error -m unittest discover -s tests -v
```

---

## 公开集实测结果（`mirror-pa-core` · 官方全量 LoCoMo）

在官方全量 **10 段对话 / 5,882 轮 / 1,986 题 LoCoMo** 上，零测试集调参、同预算对照 `Pure-RAG@15`（完全一致的输入、`text-embedding-v4:1024` 与 `deepseek-v4.1-flash-1017-direct`，完整报告见 [`locomo_full10_ds_online_official.md`](./mirror-pa-core/benchmarks/reports/locomo_full10_ds_online_official.md)）：

| 指标 | `mirror-pa-core` (`k=8 + ±1 + L2`) | `Pure-RAG@15` | 净增益 | 精确 McNemar `p` |
| :--- | :---: | :---: | :---: | :---: |
| **非对抗总分（Cat 1–4，N=1,540）** | **76.4%** | 65.9% | **+10.5 pp** | `5.30 × 10⁻²³` |
| **全量总分（Cat 1–5，N=1,986）** | **78.4%** | 70.7% | **+7.7 pp** | `6.39 × 10⁻¹⁸` |
| `single_hop`（N=841） | **87.4%** | 76.0% | **+11.4 pp** | `4.49 × 10⁻¹⁷` |
| `multi_hop`（N=282） | **54.6%** | 37.2% | **+17.4 pp** | `8.41 × 10⁻⁸` |
| `temporal`（N=321） | **77.3%** | 74.5% | +2.8 pp | `0.2110` |
| `open_domain`（N=96） | **40.6%** | 33.3% | +7.3 pp | `0.0923` |
| `adversarial` 拒答率（N=446） | 85.7% | **87.4%** | -1.8 pp | `0.2912` (不显著) |

- **10 段独立对话中赢下 9 段**；全量 SQLite 体积仅 **37.4 MB**，在线检索延迟 **p50 38.9 ms / p95 69.2 ms**。

---

## 研究原型：`mirror-prototype`

原有研究原型的完整提交历史已完整保留在 [`mirror-prototype/`](./mirror-prototype/) 下，详见 [`mirror-prototype/README.zh.md`](./mirror-prototype/README.zh.md) 与 [`mirror-prototype/README.md`](./mirror-prototype/README.md)。

## 许可证

Apache-2.0 — 见根目录 [`LICENSE`](./LICENSE)。
