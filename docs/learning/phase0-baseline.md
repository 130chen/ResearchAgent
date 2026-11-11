# Phase 0 基线（2026-11-03）

> **历史快照。** 本文记录 2026-11-03 当天的离线基线状态，其中「stub 向量库 / stub
> embedding / stub LLM」的说法已经不适用于当前代码：`StubVectorStore`、
> `StubSemanticMemoryStore`、`VECTOR_STORE_PROVIDER` 与 `scripts/smoke_stub.py` 都已移除，
> 检索链路固定为 BGE-M3 + Qdrant + RRF + BGE reranker。下文保留原样，仅作历史对照；
> 当前评测方式见 `experiments/rag_retrieval/README.md`。

本次目标：在完全离线（SQLite + stub 向量库 + stub embedding + stub LLM）的条件下，
把后端、Agent 循环和 RAG 评测跑起来，并记录一份可复现的基线。

结论：**可以离线跑通。** Agent loop、分层记忆、RAG 评测都可用，不需要 MySQL / Qdrant / BGE 模型。
同时发现两个必须先处理的问题：**测试套件失效**，以及 **RAG 指标依赖可选依赖，历史报告不可复现**。

---

## 1. 环境

| 项 | 值 |
|---|---|
| Python | 3.11.9 |
| 虚拟环境 | `.venv/`（`py -3.11 -m venv .venv`） |
| fastapi | 0.162.0 |
| pydantic | 2.14.2 |
| sqlalchemy | 2.1.6 |
| httpx | 0.28.1 |
| pytest | 9.2.0 |
| jieba | 0.42.1 |
| rank-bm25 | 0.2.2 |
| 数据库 | `experiments/phase0/smoke.db`（SQLite，每次运行删除重建） |
| 向量库 | `stub` |
| LLM | `stub`（不发起网络请求） |

安装（最小依赖，不含 torch / qdrant / redis / minio）：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install fastapi uvicorn pydantic sqlalchemy httpx python-multipart pypdf `
            jieba rank-bm25 pytest pytest-asyncio
```

> 说明：`backend/pyproject.toml` 和根 `pyproject.toml` 都带了很多本阶段不需要的重依赖
> （torch、qdrant-client、transformers、nanobot 遗留依赖）。Phase 0 不要按它们整包安装。

---

## 2. 可执行命令

```powershell
# 1) 离线冒烟：启动 app（TestClient + lifespan），走 plan-and-solve 与 agent loop 两条路径
python scripts\smoke_stub.py

# 2) RAG 检索评测（stub 向量库，不需要 Qdrant）
python experiments\rag_retrieval\evaluate.py

# 3) 测试现状
python -m pytest backend\tests -q
```

产出：

```text
experiments/phase0/smoke.log        # 冒烟完整输出
experiments/rag_retrieval/reports/  # 评测报告（会被重跑覆盖）
```

---

## 3. 基线数据

### 3.1 冒烟结果

```text
healthz: ok db=sqlite
skills=7 tools=9
tools=asset_list, weather_lookup, local_rag_search, public_web_search,
      calculator, memory_read, memory_write, todo_create, todo_list
```

| 路径 | 请求 | 结果 | 耗时 | trace 步数 |
|---|---|---|---|---|
| `/run`（plan-and-solve） | “帮我梳理一下这个项目的检索流程。” | 200 / completed | 0.401s | 6 |
| `/agent/run`（agent loop） | “请记住：我偏好简洁的中文回答。” | 200 / completed | 0.017s | 4 |
| `/agent/run` | “我刚才说了什么偏好？” | 200 / completed | 0.015s | 4 |
| `/agent/run` | “1 + 2 * 3 等于多少？” | 200 / completed | 0.016s | 4 |

Agent loop 的典型 trace（每轮 2 个 action + 2 个 observation，`AGENT_MAX_STEPS=5`）：

```text
agent_action: thought=用户需要算术计算。; action=calculator; args={"expression": "1 + 2 * 3"}
agent_observation: 计算表达式：1 + 2 * 3 -> 1 + 2 * 3 = 7.0
agent_action: thought=已有 observation，生成最终回答。; action=final_answer
agent_final: 1 + 2 * 3 = 7.0
```

记忆链路可用：第 1 轮 `memory_write` 写入 `user_note`，第 2 轮 `memory_read`
读回 3 条 working memory；第 3 轮结束后项目记忆中共有 6 条 working 记录。

### 3.2 测试现状

8 个测试文件、共 50 个测试函数：

| 文件 | 测试数 | 状态 |
|---|---:|---|
| `test_query_rewrite.py` | 4 | ✅ 通过 |
| `test_tool_use_alignment.py` | 5 | ✅ 通过 |
| `test_static_frontend.py` | 1 | ✅ 通过（依赖 node） |
| `test_mcp_client.py` | 2 | ❌ collection error：`No module named 'app'` |
| `test_memory_manager.py` | 3 | ❌ collection error |
| `test_plan_react_mcp.py` | 4 | ❌ collection error |
| `test_vector_store.py` | 2 | ❌ collection error |
| `test_workspace_api.py` | 29 | ❌ collection error |

**当前结果：10 passed，40 个测试因 import 失效无法收集，`pytest backend/tests` 退出码 2。**

原因：这 5 个文件仍在 `from app.xxx import ...`，但重构后模块已迁到 `research_agent.xxx`，
`backend/app/` 下只剩 `main.py` / `_bootstrap.py`。仓库根目录也没有 `conftest.py`。

### 3.3 RAG 检索基线

同一份数据和代码，在两种依赖环境下跑出的结果不同：

| 环境 | baseline Hit@1 | baseline Hit@5 | baseline MRR@5 | paraphrase Hit@1 | drift rate |
|---|---:|---:|---:|---:|---:|
| 无 `jieba`、无 `rank_bm25`（仓库里已提交的报告） | 73.3% | 80.0% | 0.767 | 33.3% | 6.7% |
| 有 `jieba`、有 `rank_bm25`（本次环境） | 80.0% | 100.0% | 0.869 | 83.3% | 13.3% |
| 只有 `rank_bm25`、无 `jieba` | 66.7% | 80.0% | 0.733 | 33.3% | 13.3% |

本次环境的完整结果（`experiments/rag_retrieval/reports/`）：

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Coverage@5 | Drift |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 80.0% | 93.3% | 100.0% | 0.869 | 96.7% | 13.3% |
| step_back | 86.7% | 100.0% | 100.0% | 0.922 | 100.0% | 6.7% |
| hyde | 93.3% | 100.0% | 100.0% | 0.967 | 100.0% | 6.7% |
| hybrid_3 | 93.3% | 100.0% | 100.0% | 0.967 | 100.0% | 6.7% |
| hybrid_full | 93.3% | 100.0% | 100.0% | 0.967 | 100.0% | 6.7% |

复现实验：`py -3.11 experiments/phase0/optional_deps_eval.py`
（该脚本屏蔽 `jieba` 和 `rank_bm25`，输出到 `experiments/phase0/no_jieba/`）。

**结论：仓库里那份 73.3% / 33.3% 的历史报告，是在“没有 jieba、没有 rank_bm25”的机器上生成的。**
仓库没有记录环境，README 也没说这两个是可选依赖。这不是“发现了一个 bug”，而是
一个实验卫生问题：**指标必须连同环境一起记录，否则优化前后的对比没有意义。**

---

## 4. 本阶段发现的问题

| # | 问题 | 位置 | 处理 |
|---|---|---|---|
| 1 | `main.py` 导入 `stream_agent_events`，但 `actions/research.py` 没导出，后端无法启动 | `research_agent/actions/research.py` | ✅ 已补一行导出 |
| 2 | 5 个测试文件仍 import 旧的 `app.*`，40 个测试无法收集 | `backend/tests/` | ⏭ Phase 1 |
| 3 | 根目录缺少 `conftest.py`，`research_agent` 不在 `sys.path` | 仓库根 | ⏭ Phase 1 |
| 4 | RAG 指标依赖可选依赖，历史报告不可复现 | `vector_store/store.py` | ⏭ Phase 3（报告记录环境 + 固定依赖） |
| 5 | `backend/app/_bootstrap.py` 默认 `EXECUTION_MODE=plan_react_mcp`，该模式要求 DeepSeek key，导致离线 `/run` 直接 400 | `backend/app/_bootstrap.py` | 记录；Phase 2 处理配置耦合 |
| 6 | 会话 `sequence_id` 必须严格从 1 开始且连续，一次失败会让后续请求全部 400 | `services.ensure_next_sequence` | 记录；Phase 2 的“可恢复性”素材 |
| 7 | plan-and-solve 在 0 条证据时仍返回 `completed`，靠兜底文本填充 | `services.execute_plan` | 记录；Phase 2/3 的“静默失败”素材 |
| 8 | stub 模式下 agent loop 用关键词 if-else 选工具，而不是模型决策 | `agent/planner.py:177` | Phase 2 正式处理 |
| 9 | 工作区里 `AGENTS.md`、`webui/` 已被删除并暂存（不是本次改动造成） | git index | 待用户确认是否提交该删除 |
| 10 | `backend/app/static/app.js` 有一个未提交的注释改动（不是本次改动造成） | `backend/app/static/app.js` | 待用户确认 |

> 注：本次实际写入了三个文件：`research_agent/actions/research.py`（1 行修复）、
> `scripts/smoke_stub.py`、`experiments/phase0/`（基线产物）。未做 git commit。

---

## 5. Phase 1 待办

1. 根目录新增 `conftest.py`：把仓库根加入 `sys.path`，并设置统一的 stub 环境变量。
2. 迁移 5 个测试文件：`app.config` → `research_agent.config`，`app.db` → `research_agent.context.db`，
   `app.db_models` → `research_agent.context.db_models`，`app.memory_manager` → `research_agent.memory.manager`，
   `app.semantic_store` → `research_agent.memory.semantic_store`，`app.vector_store` → `research_agent.vector_store`，
   `app.services` → `research_agent.actions.services`，`app.models` → `research_agent.context.models`。
3. `app.main` 的 29 个 API 测试：改成 `from backend.app.main import app`。
4. 对已经没有对应实现的测试（如 `app.mcp_client`、`app.execution_mode` 相关）判断：删除还是重写。
5. 验收：`pytest backend/tests -q` 全绿；至少保留 query_rewrite / memory / vector_store / API 四类覆盖。
