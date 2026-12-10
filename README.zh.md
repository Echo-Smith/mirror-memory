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

## 公开集实测结果（`mirror-pa-core` v2.1 · 字符预算对齐与 2×2 因子消融）

> **版本与口径说明（v2.1 更新）**：早期归档的 v1 报告（`locomo_full10_ds_*` / `longmemeval_strat100_emb_*`）未对 Layer 2 渲染条数设上限（平均约 `35.8k` 字符 vs `Pure-RAG@15` 约 `3.0k` 字符），存在上下文预算混杂。以下 v2.1 评测引入了 **Query-Scoped Top-K L2 预算控制**、**5 轮高召回原子巩固**、**单例 `topic_key` 防误覆盖护栏**与**统一时序渲染**，在相同 `qwen3.8-flash`（DashScope API；仅离线巩固关闭思考模式）与 `text-embedding-v4:1024` 向量下，与近似匹配平均渲染字符预算的 `Pure-RAG@k` 对照评测。

### 1. LoCoMo（10 段对话分层 301 非对抗题，`errors=0`）

完整报告：[`token_matched_locomo_qwen3.8_v2_1_factorial_strat300.md`](./mirror-pa-core/benchmarks/reports/token_matched_locomo_qwen3.8_v2_1_factorial_strat300.md)（commit `9d86e0a`）

| 配置 | 平均字符 | 平均答复 | **Judge 准确率** | Token F1 | Single | Multi | Temp | Open |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pure-RAG@15` | 2,981 | 33.1 | 65.1% | 0.563 | 76.4% | 27.8% | 74.2% | 45.0% |
| `PA-L1`（12/14+nb2 时序） | 2,937 | 34.0 | **67.1%** | 0.548 | 78.8% | 31.5% | 71.0% | **55.0%** |
| `L2-Only@15`（纯用户 L2） | 2,164 | 34.2 | 62.1% | 0.459 | 72.7% | 38.9% | 61.3% | 40.0% |
| `Pure-RAG@30` | 5,728 | 37.6 | 67.8% | 0.572 | 80.6% | 33.3% | 69.3% | 50.0% |
| `RAG@15 + L2@15`（2×2 混合） | 5,148 | 36.9 | 71.4% | 0.545 | 83.6% | 38.9% | 74.2% | 50.0% |
| **`PA-L2@15`**（v2.1 受控） | **5,054** | 38.7 | **72.1%** | 0.526 | **84.2%** | **40.7%** | **74.2%** | 50.0% |
| `Pure-RAG@45` | 8,375 | 38.1 | 70.1% | 0.576 | 83.6% | 33.3% | 75.8% | 40.0% |
| `RAG@15 + L2@40`（2×2 混合） | 8,601 | 39.3 | 72.8% | 0.531 | **86.1%** | 42.6% | 72.6% | 45.0% |
| **`PA-L2@40`**（v2.1 受控） | 8,507 | 37.4 | **73.4%** | 0.535 | 83.6% | **44.4%** | **79.0%** | **50.0%** |
| `Pure-RAG@75` | 13,570 | 39.2 | 72.8% | **0.598** | 84.2% | 44.4% | 75.8% | 45.0% |
| `Pure-RAG@125` | 22,246 | 40.2 | 75.1% | 0.594 | 86.1% | 44.4% | 82.3% | 45.0% |
| **`PA-L2-Uncapped`** | 38,752 | 41.6 | **76.7%** | 0.564 | **86.7%** | **50.0%** | **83.9%** | 45.0% |

- `PA-L2@40` vs `Pure-RAG@45`（`8.5k` vs `8.4k` 字符）：Judge 准确率 **+3.3 pp**（10 段对话 **7 胜 1 负 2 平**；对话级 Cluster Bootstrap 95% CI **`[+1.0, +5.9] pp`**），并以 **少 37% 渲染字符**略超 `Pure-RAG@75`（`13.6k`, `72.8%`）。
- **指标分歧提示**：LoCoMo 上表层 **Token F1** 呈相反趋势（`PA-L2@40` `0.535` vs `RAG@45` `0.576` / `RAG@75` `0.598`），两项指标均透明并列报告。

### 2. LongMemEval-S（分层 101 题 / 49,792 轮）

完整报告：[`token_matched_lme_qwen3.8_v2_1_lme100.md`](./mirror-pa-core/benchmarks/reports/token_matched_lme_qwen3.8_v2_1_lme100.md)（commit `61a0cd0`）

- **`PA-L2@40`**（`15.1k` 字符，`0` 报错）：Judge 准确率 **`94.1%`**（`Token F1 = 0.314`，`S-User / S-Asst / S-Pref / K-Upd / Temp / Abs` 均 100%，`Multi-Session` `77.8%`）。
- **对比 `Pure-RAG@25`**（`22.6k` 字符，`86.1%`，2 次 API 报错）：少用 **33% 渲染字符**领先 **+7.9 pp**（`9:1`, 原始 `p=0.0215`, 剔除报错 `N=99` 为 `8:1 p=0.0391`, 最严假设两题全对上限 `88.1%` / `8:2 p=0.1094`）。
- **对比 `Pure-RAG@45`**（`41.8k` 字符，`91.1%`，1 次 API 报错）：少用 **64% 渲染字符**领先 **+3.0 pp**（最严上限 `92.1%`）。
- **四格因子对照**：`PA-L2@40`（`94.1%`）vs `RAG@15+L2@40`（`87.1%`，均 0 报错）= **+6.9 pp**（`7:0`, `p=0.0156`；四格 DiD 交互项 **+9.9 pp**, 95% CI `[+4.0, +17.8] pp`）。去掉 L1 的 `L2-Only@15` 在助手回复题跌至 **9.1%**，反映纯用户 L2 在需回溯助手回复场景的局限。
- **确定性零 API 护栏单元测试套件**：**60/60（100.0%）**（[报告](./mirror-pa-core/benchmarks/reports/safety_affect_stress_60.md)）。

---

## 研究原型：`mirror-prototype`

原有研究原型的完整提交历史已完整保留在 [`mirror-prototype/`](./mirror-prototype/) 下，详见 [`mirror-prototype/README.zh.md`](./mirror-prototype/README.zh.md) 与 [`mirror-prototype/README.md`](./mirror-prototype/README.md)。

## 许可证

Apache-2.0 — 见根目录 [`LICENSE`](./LICENSE)。
