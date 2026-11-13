# 短期记忆压缩（Short-Term Memory Compaction）

本文件记录短期记忆压缩重构的问题、边界、数据结构与调用链。范围严格限定为
**短期上下文压缩**；长期记忆（episodic / semantic / 向量库）完全未改动。

---

## 1. 重构前存在的问题

| 问题 | 重构前 |
| --- | --- |
| 上下文只按**固定工作记忆令牌阈值**（`WORKING_MEMORY_TOKEN_THRESHOLD=1200`）裁剪 | 与模型真实上下文容量无关；换模型后触发点不变 |
| 会话原始消息**根本不落库** | `ContextBuilder` 只拼 `SYSTEM_PROMPT + 当前 user_query`；多轮对话没有短期历史 |
| 早期信息只有两种去向：被 `select_working_for_context` **静默丢弃**，或进入长期记忆 | 没有“滚动摘要”层，删掉即永久丢失 |
| `WorkingMemoryItem` 只有 `query/answer` 摘要（240 字符） | 工具调用、工具结果、错误详情全部不保存 |
| `MemoryConsolidator` 一次调用同时承担“压 short-term”和“抽取 long-term” | 压缩与长期记忆形成强耦合，语义被拆分不清 |
| 压缩结果是自然语言 `summary` 字符串 | 没有固定保留状态，任务目标/约束/未完成事项无法保证存活 |
| 工具输出（4000 字符/次）直接进 messages | 大日志、文件原文、搜索结果持续挤占上下文，进入摘要后也无法回收 |
| 压缩失败没有回退语义（也未定义删除顺序） | 无法保证“先保存后删除” |

---

## 2. 需要修改的现有文件

| 文件 | 改动 |
| --- | --- |
| `backend/research_agent/context/db_models.py` | 新增 `SessionShortTermState`、`ShortTermMessage` 两张表 |
| `backend/research_agent/config/settings.py` | 新增 `SHORT_TERM_*` 配置（缓冲、上下文上限覆盖、摘要/固定状态预算、最近消息预算与开关） |
| `backend/research_agent/agent/context.py` | `ContextBuilder` 接受 `history`，输出 `system -> history -> current user`；保存 `_st_seq` 供压缩游标映射 |
| `backend/research_agent/agent/loop.py` | `_prepare_turn` 载入/写入会话转录；模型调用前与每次工具结果之后都做容量检查与重组；最终答案写入转录 |
| `backend/research_agent/sessions/operations.py` | 删除会话时一并清理短期状态 |

**未修改**：`memory/consolidator.py`、`memory/retriever.py`、`memory/store.py`、`memory/semantic_store.py`、
`runtime/memory_tasks.py`。长期记忆链路保持原样。

## 3. 需要新增的文件

| 文件 | 职责 |
| --- | --- |
| `backend/research_agent/memory/short_term.py` | 数据结构（`PinnedState` / `RollingSummary`）、合并与完整性校验、工具感知轻量化、消息组装（纯函数，不碰 DB、不调 LLM） |
| `backend/research_agent/memory/compactor.py` | 触发线计算、内容选择、LLM 压缩调用、摘要再压缩、固定状态预算、`ShortTermCompactor` 与 `ShortTermRuntime` 调用的编排 |
| `backend/research_agent/memory/short_term_store.py` | `ShortTermStore`（转录与状态的 SQL）与 `ShortTermRuntime`（`agent/loop` 使用的门面，失败即降级） |
| `tests/research_agent/memory/test_short_term_compactor.py` | 单元测试（触发线、选择、固定状态、工具轻量化、摘要再压缩、组装顺序） |
| `tests/research_agent/memory/test_short_term_loop_integration.py` | `run_agent` 端到端：转录持久化、调用模型前压缩、模型可见内容 |

## 4. 重构后的模块职责

- `short_term.py`：结构 + 纯变换。**不**读写数据库、**不**调模型。
- `compactor.py`：策略与 LLM。`ShortTermCompactor` 读取/合并/校验/写回，禁用一切长期记忆 API。
- `short_term_store.py`：SQL 与门面。`ShortTermRuntime` 每个操作都包在 try/except 里，失败即
  `enabled=False`，智能体继续用内存中的消息运行。
- `agent/loop.py`：只做调用点（调用前检查、工具结果后检查），不持有压缩逻辑。
- `agent/context.py`：只做提示词与历史装配。
- `memory/manager.py` / `consolidator.py`：长期记忆，语义不变。

## 5. 完整压缩调用链

```
run_agent
  └─ _prepare_turn
       ├─ ShortTermRuntime.load_history()            # short_term_messages（seq 顺序）
       ├─ ShortTermRuntime.append("user", query)     # 本轮用户消息进入转录
       ├─ ContextBuilder(history=...).build_messages()   # system + history + user
       ├─ ShortTermRuntime.compact(messages)
       │    └─ ShortTermCompactor.compact_if_needed
       │         ├─ needs_compaction(tokens >= model_limit - 13000)
       │         ├─ seed_pinned_from_query(user_query)      # 无 LLM 兜底
       │         ├─ select_recent_start(...)                # 保留最近原文
       │         ├─ llm_compact_short_term(old_pinned + old_summary + expired)
       │         ├─ merge_rolling_summary / merge_pinned_state
       │         ├─ missing_pinned_entries -> _restore_missing  # 完整性校验
       │         ├─ _resummarize  (摘要超 1200 tokens 时)
       │         └─ ShortTermStore.persist_compaction        # 先写状态，再删消息
       └─ ShortTermRuntime.compose(messages)          # system -> 固定状态 -> 摘要 -> 最近原文
  └─ _execute_tool_loop
       ├─ 每次 LLM 调用前：_compact_before_model_call()      # 检查点 1
       └─ 每个工具结果写入 messages 后：下一轮循环再检查     # 检查点 2
  └─ 最终答案 -> _persist_message("assistant", answer)
```

## 6. 固定保留状态数据结构

```json
{
  "当前任务目标": "重构短期记忆压缩",
  "用户明确要求": ["本次只修改短期记忆压缩，不修改长期记忆"],
  "关键决策": ["短期压缩与长期记忆抽取完全解耦"],
  "关键约束": ["不能修改长期记忆逻辑"],
  "未完成事项": ["补齐压缩失败回退测试"],
  "关键错误状态": ["读取配置文件时报 FileNotFoundError"],
  "当前执行阶段": "实现 compactor"
}
```

- **新增**：模型提出新条目；
- **合并**：与旧条目语义重复则只保留一条（`entry_key` 归一化后包含匹配）；
- **明确覆盖**：旧条目出现在 `失效条目` 时删除，新条目写入；
- **删除**：出现在 `未完成事项` 且被 `已完成事项` 匹配时移除；`关键错误状态` 同理。

## 7. 结构化滚动摘要数据结构

```json
{
  "重要事实": ["项目使用 SQLite 本地库"],
  "已完成事项": ["读取配置体系"],
  "重要资源": ["backend/research_agent/config/settings.py"],
  "历史结论": ["混合检索用 dense + BM25 + rerank"]
}
```

超预算（`SHORT_TERM_SUMMARY_MAX_TOKENS=1200`）时先调用 `llm_resummarize_rolling_summary`；
模型不可用或返回非法结构时退化为 `trim_summary`（按 事实/已完成/资源/结论 优先级从低价值字段丢弃最旧条目）。

## 8. 压缩触发计算

```
MODEL_CONTEXT_LIMIT = resolve_model_context_limit(settings.llm_model)
COMPACTION_BUFFER   = settings.short_term_compaction_buffer   # 默认 13000
COMPACTION_TRIGGER  = MODEL_CONTEXT_LIMIT - COMPACTION_BUFFER
```

- 容量来自内置表（`deepseek*` 128k、`gpt-4.1` 1,047,576、`claude*` 200k …），可用
  `SHORT_TERM_MODEL_CONTEXT_LIMIT` 直接指定，或用 `SHORT_TERM_MODEL_LIMITS`（JSON）扩展；
- 匹配方式是“模型名包含 key，取最长 key”，不同模型得到不同触发线；
- `current_context_tokens >= trigger` 触发。

## 9. 压缩内容选择策略

1. **最近原文**：从尾部向前累计令牌（`SHORT_TERM_RECENT_TOKEN_BUDGET`，默认 16000），
   但至少保留 `SHORT_TERM_RECENT_MIN_MESSAGES`（默认 6）条；再向前扩到本轮 user 消息，
   保证当前轮完整；`align_cut` 保证不把 tool result 与其 tool call 拆开；开头 system
   前缀永不进入待压缩区。
2. **可压缩内容**：`[0, cut)` 的旧消息。
3. **临时内容**：在待压缩消息里对 tool 输出与 tool_call 参数做确定性轻量化后再交给模型，
   摘要里只留结论/引用。

## 10. 工具感知压缩

| 类型 | 保留 | 丢弃 / 处理 |
| --- | --- | --- |
| 文件读取 | 路径、首尾行、`class/def/import`、配置键 | 大段正文（`[read_file N 行已轻量化，省略约 M 行]`） |
| 日志 | 含 `error/exception/failed/错误/异常/失败` 的行 | 重复正常行；全为正常输出时只留行数与摘要长度 |
| 搜索结果 | `ok`/`summary`/证据结论 | 未采用的重复结果（`output` 截断并轻量化） |
| 命令执行 | 目的、`ok`、`summary`、错误原因 | 大段 stdout |

`lighten_tool_content` 对 `{"ok":..., "output": ...}` 结构按字段拆分处理，非 JSON 直接走文本规则。

## 11. 固定状态更新与完整性校验

```
new_pinned = merge_pinned_state(old, model_proposed, invalidated, completed)
missing    = missing_pinned_entries(old, new_pinned, invalidated, completed)
if missing: new_pinned = restore_missing(new_pinned, missing)
new_pinned = enforce_pinned_budget(new_pinned, SHORT_TERM_PINNED_MAX_TOKENS)
```

- 校验项：目标、用户要求、未被推翻的决策、约束、未完成事项、关键错误、阶段；
- 缺失且无“失效/完成”证据 → 从压缩前状态补回；
- 预算裁剪按 错误 → 未完成 → 约束 → 决策 → 要求 的顺序从最旧条目开始，**不做摘要式改写**；
- 用户 query 里的硬性措辞（“必须/不要/只改/禁止…”）在**不调用 LLM** 的情况下先写入
  `用户明确要求`，即使所有摘要调用失败该约束仍存活。

## 12. 安全与一致性

- 先成功写 `SessionShortTermState`（含摘要与固定状态）并 `flush`，同一次 SAVEPOINT 内再删除
  转录行；DB 异常时回滚并保留原消息；
- LLM 异常 / 非法结构 → 不删除消息；仅在确实能缩小上下文的场合退化为“工具结果轻量化”；
- 游标 `compacted_through_seq` 单调递增，`next_seq` 以游标为下界 → 同一批不会重复压缩，
  seq 不会复用；
- 压缩后立即重算令牌并最多重试 3 轮（仍超线则继续压缩更早内容）。

## 13. 测试覆盖（`tests/research_agent/memory/`）

触发线（含 13000 缓冲、不同模型）、未触发不调模型、最近原文不优先压缩、tool call/result 不拆、
system 前缀保护、压缩先写后删、失败/非法结构不删消息、固定状态多轮存活、完整性补回、
显式覆盖旧决策、已完成项移出未完成、工具输出/日志/文件轻量化、摘要再压缩、组装顺序与去重、
已压缩消息不重现、运行时转录持久化与重载、工具结果后的再次检查、长期记忆表未被触碰。

## 14. 行为对比

| 场景 | 重构前 | 重构后 |
| --- | --- | --- |
| 第 5 轮对话 | 模型只看到本轮问题 | 看到近 N 轮原文 + 结构化摘要 + 固定状态 |
| 上下文接近上限 | 无动作，直到请求失败 | 在 `model_limit - 13000` 处自动压缩 |
| 早期“不要动长期记忆” | 可能被丢弃 | 固定在“用户明确要求”中，多轮不变 |
| 100 行日志工具结果 | 4000 字符原样进上下文 | 只有错误行 + 行数摘要 |
| 滚动摘要膨胀 | 不存在 | 超 1200 tokens 自动再压缩 |
| 压缩失败 | 未定义 | 原消息保留、错误记录、会话继续 |
| 删除会话 | 会话行删除 | 转录与短期状态一并清理 |

## 15. 兼容性风险

1. **新增表**：`create_all` 会建表；已部署环境无需手写 migration，但 SQLite 之外的库需确认
   JSON 列类型（沿用现有 `JSON` 列写法）。
2. **模型名解析**：未知模型落到 128k 默认值；如实际上下文更小，需通过
   `SHORT_TERM_MODEL_CONTEXT_LIMIT` 指定，否则压缩触发过晚。
3. **令牌估算**：沿用 `rag.ingestion.processing.token_count`（BGE tokenizer 或粗暴切分），
   与真实模型 tokenizer 有偏差；缓冲 13000 已在设计上吸收该偏差。
4. **prompt 变化**：`ContextBuilder` 现在会带历史与记忆块，依赖“仅 system + user”的断言需要更新
   （仓库内旧的 `tests/backend/test_workspace_api.py`、`tests/research_agent/memory/test_memory_manager.py`
   引用的是已不存在的 `app.*` 模块，属于历史遗留，本次未改动）。
5. **fork/replay**：从 checkpoint 恢复的 messages 不经过 `_prepare_turn`，仍会经过
   `_compact_before_model_call`，因此超线时会压缩恢复出来的转录（这是期望行为）。
6. **删除语义**：压缩会真实删除 `short_term_messages` 行；`research_runs`、`agent_events`、
   checkpoint 不受影响，时间旅行/审计仍可回放。

## 16. 后续可优化方向

- 用目标模型的真实 tokenizer（或 API usage 回填）校准 `context_tokens`；
- 让压缩模型输出“条目→来源 message seq”映射，便于回溯证据；
- 固定状态按“轮次”打时间戳并支持 TTL（例如已解决错误 3 轮后自动降级到摘要）；
- 对超长单条工具结果做流式落盘 + 引用，而不是只做字符级轻量化；
- 把 `ShortTermRuntime` 的失败/降级指标暴露到 trace 事件，便于线上观察压缩频率与收益。
