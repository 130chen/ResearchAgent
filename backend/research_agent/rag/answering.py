from __future__ import annotations

import json
import logging

import httpx

from backend.research_agent.agent.planner import agent_history_text, summarize_agent_observations
from backend.research_agent.config import settings
from backend.research_agent.context.models import (
    AnswerQualityReport,
    AnswerResponse,
    Citation,
    ConsolidateMemoryResponse,
    EvidenceItem,
    PlanTasksResponse,
    RetrieveResponse,
    TurnScopedRequest,
)
from backend.research_agent.rag.text import compact_text, dedupe_preserve_order, utc_now


logger = logging.getLogger("uvicorn.error")


DIRECT_FALLBACK_RESTRICTIVE_TERMS = (
    "当前的知识库",
    "当前知识库",
    "当前的知识库和网络搜索",
    "当前知识库和网络搜索",
    "无法从当前",
    "网络搜索中找不到",
    "网络搜索没有返回",
    "公开搜索没有返回",
    "没有命中文档证据",
    "本地知识库没有命中",
    "补充本地资料",
    "工具调用失败",
    "当前没有足够的工具观察结果",
)


def llm_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }


def llm_available() -> bool:
    return settings.llm_provider == "deepseek" and bool(settings.llm_api_key)


def contains_restrictive_fallback_text(text: str) -> bool:
    return any(term in text for term in DIRECT_FALLBACK_RESTRICTIVE_TERMS)


def answer_quality_level(score: float) -> str:
    if score >= 4.25:
        return "high"
    if score >= 3.25:
        return "medium"
    if score >= 2.0:
        return "low"
    return "failing"


def clamp_quality_score(score: float) -> float:
    return round(max(0.0, min(5.0, score)), 2)


def assess_answer_quality(
    plan: PlanTasksResponse,
    retrieval: RetrieveResponse,
    answer: AnswerResponse,
    memory: ConsolidateMemoryResponse | None = None,
) -> AnswerQualityReport:
    score = 0.0
    signals: list[str] = []
    gaps: list[str] = []
    next_actions: list[str] = []
    answer_text = answer.answer.strip()
    fallback_used = False
    if answer_text:
        score += 1.0
        signals.append("answer_present")
    else:
        gaps.append("empty_answer")
        next_actions.append("retry_with_clearer_final_synthesis")

    if plan.execution_trace:
        score += 0.8
        signals.append(f"trace_steps:{len(plan.execution_trace)}")
    else:
        gaps.append("missing_execution_trace")
        next_actions.append("record_plan_act_observe_trace")

    if plan.solver_summary:
        score += 0.4
        signals.append("solver_summary_present")
    else:
        gaps.append("missing_solver_summary")

    failed_steps = [
        step
        for step in plan.execution_trace
        if step.status not in {"completed", "skipped"} or "失败" in step.summary or "failed" in step.summary.lower()
    ]
    if failed_steps:
        gaps.append(f"failed_steps:{len(failed_steps)}")
        next_actions.append("inspect_failed_tools_and_retry_with_fallback")
    else:
        score += 0.5
        signals.append("no_failed_trace_steps")

    if retrieval.evidence_items:
        score += 1.0
        top_score = max(item.score for item in retrieval.evidence_items)
        signals.append(f"evidence_items:{len(retrieval.evidence_items)}")
        if top_score >= 0.35:
            score += 0.4
            signals.append("strong_top_evidence")
        elif top_score >= 0.18:
            score += 0.2
            signals.append("usable_top_evidence")
        else:
            gaps.append("weak_top_evidence")
            next_actions.append("broaden_or_refine_retrieval_queries")
    else:
        gaps.append("no_retrieved_evidence")
        next_actions.append("import_relevant_assets_or_use_verified_live_tool")

    if answer.citations:
        evidence_labels_set = {item.label for item in retrieval.evidence_items}
        citation_labels = {citation.label for citation in answer.citations}
        score += 1.0
        signals.append(f"citations:{len(answer.citations)}")
        if citation_labels <= evidence_labels_set:
            score += 0.3
            signals.append("citations_match_evidence")
        else:
            gaps.append("citation_label_not_in_evidence")
            next_actions.append("rebuild_citations_from_retrieved_evidence")
    elif retrieval.evidence_items:
        gaps.append("retrieved_evidence_not_cited")
        next_actions.append("cite_supporting_evidence_or_mark_answer_uncited")
    else:
        gaps.append("uncited_answer")

    if retrieval.evidence_items and answer.citations and answer_text:
        score += 0.5
        signals.append("grounded_answer")

    if plan.replan_count:
        signals.append(f"replan_count:{plan.replan_count}")

    if contains_restrictive_fallback_text(answer_text):
        score -= 1.0
        fallback_used = True
        gaps.append("restrictive_fallback_text")
        next_actions.append("replace_internal_failure_text_with_user_facing_answer_or_error")

    fallback_steps = [
        step
        for step in plan.execution_trace
        if "fallback" in step.step_id.lower() or "fallback" in step.title.lower() or "兜底" in step.summary
    ]
    if fallback_steps:
        fallback_used = True
        gaps.append(f"fallback_steps:{len(fallback_steps)}")
        next_actions.append("rerun_with_more_specific_context_or_verified_sources")

    if 0 < len(answer_text) < 20:
        score -= 0.3
        gaps.append("very_short_answer")
        next_actions.append("expand_answer_with_key_reasoning_and_next_step")

    if memory and memory.memory_updates:
        score += 0.2
        signals.append(f"memory_updates:{len(memory.memory_updates)}")

    unique_gaps = dedupe_preserve_order(gaps)
    if not next_actions:
        next_actions.append("continue_with_follow_up_or_expand_from_current_citations")
    final_score = clamp_quality_score(score)
    return AnswerQualityReport(
        score=final_score,
        level=answer_quality_level(final_score),
        evidence_count=len(retrieval.evidence_items),
        citation_count=len(answer.citations),
        answer_length=len(answer_text),
        grounded=bool(retrieval.evidence_items and answer.citations and answer_text and not fallback_used),
        fallback_used=fallback_used,
        signals=dedupe_preserve_order(signals),
        gaps=unique_gaps,
        next_actions=dedupe_preserve_order(next_actions),
    )


def attach_answer_quality(
    plan: PlanTasksResponse,
    retrieval: RetrieveResponse,
    answer: AnswerResponse,
    memory: ConsolidateMemoryResponse | None = None,
) -> AnswerResponse:
    return answer.model_copy(update={"quality": assess_answer_quality(plan, retrieval, answer, memory)})


def direct_llm_answer(
    request: TurnScopedRequest,
    *,
    reason: str,
    packed_context: str = "",
    tool_payload: dict[str, object] | None = None,
    observations: list[dict[str, object]] | None = None,
) -> str:
    payload = {
        "current_date": utc_now().date().isoformat(),
        "fallback_reason": reason,
        "user_query": request.user_query,
        "project_context_preview": compact_text(packed_context, 1200) if packed_context else "",
        "tool_payload": tool_payload or {},
        "recent_observations": observations[-6:] if observations else [],
    }
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 Research Copilot 的直接回答兜底。当前工具或本地检索没有给出可用结果时，"
                        "基于模型已有知识、用户问题和少量上下文直接回答。不要暴露内部检索限制，"
                        "不要说“当前知识库找不到”“网络搜索找不到”或“只能基于证据”。"
                        "不要提及内部记忆、工具调用或检索流程，除非用户明确询问过程。"
                        "不要编造引用，不要输出 [C1] 这类引用标签。"
                        "涉及年龄、年份、任期、相对日期时，按 current_date 计算并写明日期基准。"
                        "涉及天气、股价、赛事比分等强实时数据且没有有效工具结果时，不要假装拿到实时数据；"
                        "简短说明无法确认实时值，并给出一般判断方式。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "请直接回答用户问题。输入 JSON：\n"
                        f"{json.dumps(payload, ensure_ascii=False, default=str)}"
                    ),
                },
            ],
            "temperature": 0.2,
            "max_tokens": 700,
        },
        timeout=60.0,
    )
    response.raise_for_status()
    data = response.json()
    return str(data["choices"][0]["message"]["content"]).strip()


def try_direct_llm_answer(
    request: TurnScopedRequest,
    *,
    reason: str,
    packed_context: str = "",
    tool_payload: dict[str, object] | None = None,
    observations: list[dict[str, object]] | None = None,
) -> str:
    if not llm_available():
        return ""
    try:
        return direct_llm_answer(
            request,
            reason=reason,
            packed_context=packed_context,
            tool_payload=tool_payload,
            observations=observations,
        )
    except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("direct_llm_fallback_failed error=%s", exc)
        return ""


def evidence_brief_text(evidence_items: list[EvidenceItem], *, limit: int = 5) -> str:
    return "\n".join(
        f"[{item.label}] {item.title}\n{item.snippet}\nsource={item.source_path}"
        for item in evidence_items[:limit]
    )


def llm_agent_synthesize_answer(
    request: TurnScopedRequest,
    *,
    mode: str,
    final_text: str,
    history: list[dict[str, object]],
    evidence_items: list[EvidenceItem],
) -> str:
    payload = {
        "mode": mode,
        "current_date": utc_now().date().isoformat(),
        "user_query": request.user_query,
        "draft_final_answer": compact_text(final_text, 1200),
        "tool_history": agent_history_text(history)[-5000:],
        "evidence": evidence_brief_text(evidence_items),
    }
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=llm_headers(),
        json={
            "model": settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是 Research Copilot 的最终答案综合器。只回答用户当前问题，"
                        "不要复述工具轨迹、执行日志、无关记忆或内部评分。"
                        "如果提供了 draft_final_answer，把它当草稿而不是必须原样输出。"
                        "如果提供了 evidence，可用 [C1] 这类标签引用；没有 evidence 时不要编造引用。"
                        "遇到记忆内容时，只抽取和用户问题直接相关的信息。"
                    ),
                },
                {
                    "role": "user",
                    "content": "请基于以下 JSON 综合最终回答：\n"
                    f"{json.dumps(payload, ensure_ascii=False, default=str)}",
                },
            ],
            "temperature": 0.2,
            "max_tokens": 900,
        },
        timeout=60.0,
    )
    response.raise_for_status()
    data = response.json()
    return str(data["choices"][0]["message"]["content"]).strip()


def fallback_agent_synthesize_answer(
    final_text: str,
    history: list[dict[str, object]],
    evidence_items: list[EvidenceItem],
) -> str:
    if final_text.strip():
        return final_text.strip()
    if evidence_items:
        lines = [
            f"[{item.label}] {item.title}: {item.snippet}"
            for item in evidence_items[: min(len(evidence_items), 5)]
        ]
        labels = ", ".join(item.label for item in evidence_items[:3])
        return "\n".join([*lines, "", f"引用：{labels}"]).strip()
    return summarize_agent_observations(history)


def synthesize_agent_answer(
    request: TurnScopedRequest,
    *,
    mode: str,
    final_text: str,
    history: list[dict[str, object]],
    evidence_items: list[EvidenceItem],
) -> tuple[str, bool]:
    if llm_available():
        try:
            answer = llm_agent_synthesize_answer(
                request,
                mode=mode,
                final_text=final_text,
                history=history,
                evidence_items=evidence_items,
            )
            if answer.strip() and not contains_restrictive_fallback_text(answer):
                return answer, True
        except (httpx.HTTPError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("agent_answer_synthesis_failed mode=%s error=%s", mode, exc)
    return fallback_agent_synthesize_answer(final_text, history, evidence_items), False


def agent_should_use_direct_llm_fallback(
    answer_text: str,
    history: list[dict[str, object]],
    evidence_items: list[EvidenceItem],
) -> bool:
    if not answer_text.strip() or contains_restrictive_fallback_text(answer_text):
        return True
    if evidence_items:
        return False
    observations = [item for item in history if item.get("kind") == "observation"]
    if observations and all(isinstance(item.get("metadata"), dict) and item["metadata"].get("error") for item in observations):
        return True
    return False


def citations_from_evidence(evidence_items: list[EvidenceItem]) -> list[Citation]:
    return [
        Citation(asset_id=item.asset_id, chunk_id=item.chunk_id, label=item.label, score=item.score)
        for item in evidence_items
    ]

