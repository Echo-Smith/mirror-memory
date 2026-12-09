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

## 公开集实测结果（`mirror-pa-core` · 官方全量 LoCoMo 三档消融）

在官方全量 **10 段对话 / 5,882 轮 / 1,986 题 LoCoMo** 上，零测试集调参、同预算对照 `Pure-RAG@15`（完全一致的输入、`text-embedding-v4:1024` 与 `deepseek-v4.1-flash-1017-direct`；完整报告：[完整双层 L1+L2](./mirror-pa-core/benchmarks/reports/locomo_full10_ds_online_official.md) · [纯 L1 消融](./mirror-pa-core/benchmarks/reports/locomo_full10_ds_none_ablation.md)）：

| 指标 | `Pure-RAG@15` | `PA-L1 Only` (`k=8 + ±1`) | **`PA Full (L1+L2)`** | L2 独立增益 (`L2 vs L1`) | 总净增益 (`Full vs RAG`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **非对抗总分（Cat 1–4，N=1,540）** | 65.9% | 66.8% | **76.4%** | **+9.6 pp** (`p=3.3×10⁻²²`) | **+10.5 pp** (`5.3×10⁻²³`) |
| **全量总分（Cat 1–5，N=1,986）** | 70.7% | 71.6% | **78.4%** | **+6.9 pp** (`p=2.0×10⁻¹⁶`) | **+7.7 pp** (`6.4×10⁻¹⁸`) |
| `single_hop`（N=841） | 76.0% | 80.1% (`p=0.0013`) | **87.4%** | **+7.3 pp** (`p=1.6×10⁻⁹`) | **+11.4 pp** (`4.5×10⁻¹⁷`) |
| `multi_hop`（N=282） | 37.2% | 33.7% | **54.6%** | **+20.9 pp** (`p=4.6×10⁻¹¹`) | **+17.4 pp** (`8.4×10⁻⁸`) |
| `temporal`（N=321） | 74.5% | 71.0% | **77.3%** | **+6.2 pp** (`p=0.0017`) | +2.8 pp (`0.211`) |
| `open_domain`（N=96） | 33.3% | 32.3% | **40.6%** | +8.3 pp (`p=0.096`) | +7.3 pp (`0.092`) |
| `adversarial` 拒答率（N=446） | 87.4% | **88.1%** | 85.7% | -2.5 pp (`p=0.108`, 不显著) | -1.8 pp (`0.291`, 不显著) |

- **10 段独立对话中赢下 9 段**；全量 SQLite 体积仅 **37.4 MB**（纯 L1 为 `27.3 MB`），在线检索延迟 **p95 69.2 ms**（纯 L1 为 `14.0 ms`）。

### 第二权威公开集：LongMemEval-S（分层 101 题 / 49,792 轮三档消融）

在官方 LongMemEval-S 确定性 20% 分层抽样（`seed=42`，同模型同向量、零调参；报告：[完整双层 L1+L2](./mirror-pa-core/benchmarks/reports/longmemeval_strat100_emb_online.md) · [纯 L1 消融](./mirror-pa-core/benchmarks/reports/longmemeval_strat100_emb_none.md)）上：
- **Layer 2 睡眠巩固净增益（`L2 vs L1`）**：非拒答 **`72.6% → 82.1%`（+9.5 pp，McNemar `p = 0.012`）**、总体 **`74.3% → 83.2%`（+8.9 pp，`p = 0.012`）**，跨数据集高度一致地复现了 LoCoMo 的 `+9.6 pp` 巩固增益；
- **总体对比 `Pure-RAG@15`**：在**片段数少 25%（`11.15` vs `14.93`）**的前提下以 **`83.2%`** 反超 `82.2%`，其中 `knowledge-update`（16/16）、`single-session-user`（14/14）、`single-session-assistant`（11/11）、`abstention`（6/6）均达 **`100.0%`**，`temporal-reasoning` 达 **`88.9%`**（+3.7 pp vs RAG），`single-session-preference` 达 **`66.7%`**（+16.7 pp vs RAG）。

---

## 研究原型：`mirror-prototype`

原有研究原型的完整提交历史已完整保留在 [`mirror-prototype/`](./mirror-prototype/) 下，详见 [`mirror-prototype/README.zh.md`](./mirror-prototype/README.zh.md) 与 [`mirror-prototype/README.md`](./mirror-prototype/README.md)。

## 许可证

Apache-2.0 — 见根目录 [`LICENSE`](./LICENSE)。
