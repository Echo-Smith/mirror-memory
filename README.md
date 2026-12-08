# mirror-memory

AI Agent 记忆系统仓库，按项目演进与定位拆分为两个独立子项目：

| 目录 | 定位 | 核心特点 |
| :--- | :--- | :--- |
| **[`mirror-pa-core/`](./mirror-pa-core/)** | **通用 PA 记忆组件（主力使用）** | 零第三方依赖（Python 3.10+ 标准库）、多命名空间隔离、可插拔 `MemoryProfile`（`general` / `companion` / `coding` / 自定义）、时间优先与五重门控、事实矛盾与情绪变化弧线分流、`float32 BLOB` 向量混合检索、JSONL 无锁迁移；同时提供 **Python SDK / 无头 HTTP `/v1` API / 多命名空间 MCP stdio / 可选 Studio 调试台** |
| **[`mirror-原型/`](./mirror-原型/)** | **研究原型项目** | 基于结构化 Belief（信念）与 7 因子置信度的早期研究原型，包含 K1/K2/K3 三层提取、SQLite/PostgreSQL 双库支持及 M0–M4 租户隔离、删除日志回放与性能基准实验 |

---

## 快速上手 `mirror-pa-core`（通用 PA 记忆组件）

详见 [`mirror-pa-core/README.md`](./mirror-pa-core/README.md)。

### 1. Python SDK

```python
from agent_memory import MemoryHub

hub = MemoryHub("./memory_data")
mem = hub.space("project_alpha", profile="coding")
mem.observe("仓库使用 pytest 跑单测，禁止修改 migrations/ 目录。", metadata={"env": "prod"})
mem.consolidate()
packet = mem.recall("修改 migrations 要注意什么？", metadata_filter={"env": "prod"})
print(packet.rendered_context)
```

### 2. 无头 HTTP `/v1` API / 可选可视化调试台

```bash
cd mirror-pa-core
# 纯无头 REST API（支持 --api-key 开启 Bearer 鉴权）
PYTHONPATH=src python3 -m agent_memory.cli serve-api --data-dir ./memory_data --port 8790

# 挂载可选 Studio 调试台
PYTHONPATH=src python3 -m agent_memory.cli studio --data-dir ./memory_data --port 8790
```

### 3. 标准 MCP Server（stdio）

```bash
cd mirror-pa-core
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client standard   # Antigravity / Claude / Cursor
PYTHONPATH=src python3 -m agent_memory.cli mcp-config --client opencode   # OpenCode
```

### 4. 运行测试

```bash
cd mirror-pa-core
PYTHONPATH=src python3 -W error -m unittest discover -s tests -v
```

---

## 查看研究原型 `mirror-原型`

原项目的完整提交历史均已通过 `git mv` 保留在 [`mirror-原型/`](./mirror-原型/) 下，详见 [`mirror-原型/README.zh.md`](./mirror-原型/README.zh.md) 与 [`mirror-原型/README.md`](./mirror-原型/README.md)。

## 许可证

Apache-2.0（见根目录 [`LICENSE`](./LICENSE)）。
