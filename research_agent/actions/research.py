"""Research run actions: run and streaming entry points."""

from __future__ import annotations

import queue
import threading
import uuid
from typing import Iterator

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from research_agent.actions.services import (
    ToolPlannerDecision,
    answer_with_citations,
    attach_answer_quality,
    build_context,
    choose_live_tool,
    citations_from_evidence,
    consolidate_memory,
    ensure_next_sequence,
    execute_live_tool_plan,
    execute_plan,
    execute_plan_react_mcp,
    get_chat_session,
    get_project,
    get_project_todo,
    get_run,
    llm_answer_stream_chunks,
    persist_research_run,
    plan_live_tool_route,
    plan_tasks,
    resolve_assets,
    run_to_detail,
    start_long_term_memory_maintenance,
)
from research_agent.agent.loop import execute_agent_plan
from research_agent.agent.planner import agent_plan
from research_agent.config import settings
from research_agent.context.db_models import ResearchRun
from research_agent.context.models import (
    AnswerResponse,
    AnswerWithCitationsRequest,
    ConsolidateMemoryRequest,
    PlanExecutionStep,
    PlanTasksResponse,
    ResearchRunDetailResponse,
    ResearchTurnRequest,
    RetrieveResponse,
    RunResearchResponse,
    TurnScopedRequest,
)
from research_agent.retrievers.live_tools import LiveToolRoute


def run_research(db: Session, request: TurnScopedRequest) -> RunResearchResponse:
    project = get_project(db, request.project_id)
    session = get_chat_session(db, request.project_id, request.session_id)
    todo = get_project_todo(db, project.id, request.todo_id) if request.todo_id else None
    ensure_next_sequence(session, request.sequence_id)
    assets = resolve_assets(db)
    context = build_context(db, request, project=project, session=session, assets=assets, todo=todo)
    tool_decision = ToolPlannerDecision(None, "plan_react_mcp", "default Plan-ReAct-MCP execution")
    live_route: LiveToolRoute | None = None
    if settings.execution_mode == "plan_react_mcp":
        plan, retrieval, answer = execute_plan_react_mcp(db, request, context)
    else:
        tool_decision = choose_live_tool(request, context)
        live_route = tool_decision.route
        if live_route is not None:
            plan, retrieval, answer = execute_live_tool_plan(request, live_route)
        else:
            plan = plan_tasks(request, todo=todo)
            plan, retrieval = execute_plan(request, todo=todo, plan=plan, assets=assets)
            answer = answer_with_citations(
                AnswerWithCitationsRequest(
                    project_id=request.project_id,
                    session_id=request.session_id,
                    sequence_id=request.sequence_id,
                    user_query=request.user_query,
                    asset_ids=request.asset_ids,
                    todo_id=request.todo_id,
                    evidence_items=retrieval.evidence_items,
                    plan_summary=plan.plan_summary,
                    plan_tasks=plan.tasks,
                    execution_trace=plan.execution_trace,
                    packed_context=context.packed_context,
                )
            )
    memory = consolidate_memory(
        db,
        ConsolidateMemoryRequest(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            user_query=request.user_query,
            asset_ids=request.asset_ids,
            todo_id=request.todo_id,
            answer=answer.answer,
            citations=answer.citations,
        ),
        todo=todo,
    )
    answer = attach_answer_quality(plan, retrieval, answer, memory)
    trace_id = f"trace-{uuid.uuid4().hex[:12]}"
    persist_research_run(
        db,
        project=project,
        session=session,
        request=request,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        todo=todo,
        trace_id=trace_id,
    )
    return RunResearchResponse(
        project_id=project.id,
        session_id=session.id,
        sequence_id=request.sequence_id,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        trace_id=trace_id,
        meta={
            "mode": settings.execution_mode,
            "planner_mode": plan.planner_mode,
            "replan_count": plan.replan_count,
            "tool_planner_mode": tool_decision.planner_mode,
            "tool_planner_reason": tool_decision.reason,
            "tool_planner_fallback_reason": tool_decision.fallback_reason,
            "selected_skill": live_route.skill if live_route else "",
            "selected_tool": live_route.tool_name if live_route else "",
        },
    )


def run_agent_research(db: Session, request: TurnScopedRequest) -> RunResearchResponse:
    project = get_project(db, request.project_id)
    session = get_chat_session(db, request.project_id, request.session_id)
    todo = get_project_todo(db, project.id, request.todo_id) if request.todo_id else None
    ensure_next_sequence(session, request.sequence_id)
    assets = resolve_assets(db)
    context = build_context(db, request, project=project, session=session, assets=assets, todo=todo)
    plan, retrieval, answer = execute_agent_plan(db, request, context)
    memory = consolidate_memory(
        db,
        ConsolidateMemoryRequest(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            user_query=request.user_query,
            asset_ids=request.asset_ids,
            todo_id=request.todo_id,
            answer=answer.answer,
            citations=answer.citations,
        ),
        todo=todo,
    )
    answer = attach_answer_quality(plan, retrieval, answer, memory)
    trace_id = f"trace-{uuid.uuid4().hex[:12]}"
    persist_research_run(
        db,
        project=project,
        session=session,
        request=request,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        todo=todo,
        trace_id=trace_id,
    )
    return RunResearchResponse(
        project_id=project.id,
        session_id=session.id,
        sequence_id=request.sequence_id,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        trace_id=trace_id,
        meta={
            "mode": "agent_loop",
            "planner_mode": plan.planner_mode,
            "agent_max_steps": settings.agent_max_steps,
            "selected_tools": [
                step.title.replace("Observation: ", "")
                for step in plan.execution_trace
                if step.action == "agent_observation"
            ],
        },
    )


def stream_research_events(db: Session, request: TurnScopedRequest) -> Iterator[dict[str, object]]:
    project = get_project(db, request.project_id)
    session = get_chat_session(db, request.project_id, request.session_id)
    todo = get_project_todo(db, project.id, request.todo_id) if request.todo_id else None
    ensure_next_sequence(session, request.sequence_id)
    assets = resolve_assets(db)
    context = build_context(db, request, project=project, session=session, assets=assets, todo=todo)
    if settings.execution_mode == "plan_react_mcp":
        stream_queue: queue.Queue[dict[str, object] | BaseException] = queue.Queue()
        result: dict[str, tuple[PlanTasksResponse, RetrieveResponse, AnswerResponse]] = {}

        def enqueue_plan(plan_event: PlanTasksResponse) -> None:
            stream_queue.put({"type": "plan", "plan": plan_event.model_dump(mode="json")})

        def enqueue_step(step_event: PlanExecutionStep) -> None:
            stream_queue.put({"type": "trace", "step": step_event.model_dump(mode="json")})

        def run_plan_react_worker() -> None:
            try:
                result["payload"] = execute_plan_react_mcp(
                    db,
                    request,
                    context,
                    on_plan=enqueue_plan,
                    on_step=enqueue_step,
                )
            except BaseException as exc:  # noqa: BLE001 - propagate worker errors through the stream iterator.
                stream_queue.put(exc)
            finally:
                stream_queue.put({"type": "_plan_react_done"})

        worker = threading.Thread(target=run_plan_react_worker, daemon=True)
        worker.start()
        while True:
            stream_item = stream_queue.get()
            if isinstance(stream_item, BaseException):
                worker.join(timeout=1.0)
                raise stream_item
            if stream_item.get("type") == "_plan_react_done":
                break
            yield stream_item
        worker.join(timeout=1.0)
        plan, retrieval, answer = result["payload"]
        yield {
            "type": "solver_summary",
            "solver_summary": plan.solver_summary,
            "replan_count": plan.replan_count,
            "replan_reason": plan.replan_reason,
        }
        yield {"type": "answer_delta", "delta": answer.answer, "answer": answer.answer}
        memory = consolidate_memory(
            db,
            ConsolidateMemoryRequest(
                project_id=request.project_id,
                session_id=request.session_id,
                sequence_id=request.sequence_id,
                user_query=request.user_query,
                asset_ids=request.asset_ids,
                todo_id=request.todo_id,
                answer=answer.answer,
                citations=answer.citations,
            ),
            todo=todo,
        )
        answer = attach_answer_quality(plan, retrieval, answer, memory)
        yield {"type": "answer_quality", "quality": answer.quality.model_dump(mode="json")}
        trace_id = f"trace-{uuid.uuid4().hex[:12]}"
        run = persist_research_run(
            db,
            project=project,
            session=session,
            request=request,
            context=context,
            plan=plan,
            retrieval=retrieval,
            answer=answer,
            memory=memory,
            todo=todo,
            trace_id=trace_id,
        )
        yield {"type": "complete", "run": run_to_detail(run).model_dump(mode="json")}
        start_long_term_memory_maintenance(project.id, session.id, request.sequence_id)
        return
    tool_decision = choose_live_tool(request, context)
    live_route = tool_decision.route
    if live_route is not None:
        initial_plan = plan_live_tool_route(request, live_route)
        yield {"type": "plan", "plan": initial_plan.model_dump(mode="json")}
        trace_events: list[PlanExecutionStep] = []
        plan, retrieval, answer = execute_live_tool_plan(
            request,
            live_route,
            on_step=trace_events.append,
        )
        for step in trace_events:
            yield {"type": "trace", "step": step.model_dump(mode="json")}
        yield {
            "type": "solver_summary",
            "solver_summary": plan.solver_summary,
            "replan_count": plan.replan_count,
            "replan_reason": plan.replan_reason,
        }
        yield {"type": "answer_delta", "delta": answer.answer, "answer": answer.answer}
        memory = consolidate_memory(
            db,
            ConsolidateMemoryRequest(
                project_id=request.project_id,
                session_id=request.session_id,
                sequence_id=request.sequence_id,
                user_query=request.user_query,
                asset_ids=request.asset_ids,
                todo_id=request.todo_id,
                answer=answer.answer,
                citations=answer.citations,
            ),
            todo=todo,
        )
        answer = attach_answer_quality(plan, retrieval, answer, memory)
        yield {"type": "answer_quality", "quality": answer.quality.model_dump(mode="json")}
        trace_id = f"trace-{uuid.uuid4().hex[:12]}"
        run = persist_research_run(
            db,
            project=project,
            session=session,
            request=request,
            context=context,
            plan=plan,
            retrieval=retrieval,
            answer=answer,
            memory=memory,
            todo=todo,
            trace_id=trace_id,
        )
        yield {
            "type": "complete",
            "run": run_to_detail(run).model_dump(mode="json"),
        }
        start_long_term_memory_maintenance(project.id, session.id, request.sequence_id)
        return
    plan = plan_tasks(request, todo=todo)
    yield {"type": "plan", "plan": plan.model_dump(mode="json")}
    plan, retrieval = execute_plan(request, todo=todo, plan=plan, assets=assets)
    for step in plan.execution_trace:
        yield {"type": "trace", "step": step.model_dump(mode="json")}
    yield {
        "type": "solver_summary",
        "solver_summary": plan.solver_summary,
        "replan_count": plan.replan_count,
        "replan_reason": plan.replan_reason,
    }
    answer_request = AnswerWithCitationsRequest(
        project_id=request.project_id,
        session_id=request.session_id,
        sequence_id=request.sequence_id,
        user_query=request.user_query,
        asset_ids=request.asset_ids,
        todo_id=request.todo_id,
        evidence_items=retrieval.evidence_items,
        plan_summary=plan.plan_summary,
        plan_tasks=plan.tasks,
        execution_trace=plan.execution_trace,
        packed_context=context.packed_context,
    )
    answer_text = ""
    if answer_request.evidence_items and settings.llm_provider == "deepseek" and settings.llm_api_key:
        try:
            chunks = []
            for delta in llm_answer_stream_chunks(answer_request):
                chunks.append(delta)
                answer_text = "".join(chunks)
                yield {"type": "answer_delta", "delta": delta, "answer": answer_text}
        except httpx.HTTPError:
            answer_text = ""
    if not answer_text.strip():
        answer = answer_with_citations(answer_request)
        answer_text = answer.answer
        yield {"type": "answer_delta", "delta": answer_text, "answer": answer_text}
    else:
        answer = AnswerResponse(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            answer=answer_text,
            citations=citations_from_evidence(retrieval.evidence_items),
        )
    memory = consolidate_memory(
        db,
        ConsolidateMemoryRequest(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            user_query=request.user_query,
            asset_ids=request.asset_ids,
            todo_id=request.todo_id,
            answer=answer.answer,
            citations=answer.citations,
        ),
        todo=todo,
    )
    answer = attach_answer_quality(plan, retrieval, answer, memory)
    yield {"type": "answer_quality", "quality": answer.quality.model_dump(mode="json")}
    trace_id = f"trace-{uuid.uuid4().hex[:12]}"
    run = persist_research_run(
        db,
        project=project,
        session=session,
        request=request,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        todo=todo,
        trace_id=trace_id,
    )
    yield {
        "type": "complete",
        "run": run_to_detail(run).model_dump(mode="json"),
    }
    start_long_term_memory_maintenance(project.id, session.id, request.sequence_id)


def stream_agent_events(db: Session, request: TurnScopedRequest) -> Iterator[dict[str, object]]:
    project = get_project(db, request.project_id)
    session = get_chat_session(db, request.project_id, request.session_id)
    todo = get_project_todo(db, project.id, request.todo_id) if request.todo_id else None
    ensure_next_sequence(session, request.sequence_id)
    assets = resolve_assets(db)
    context = build_context(db, request, project=project, session=session, assets=assets, todo=todo)
    initial_plan = agent_plan(request)
    yield {"type": "plan", "plan": initial_plan.model_dump(mode="json")}
    trace_events: list[PlanExecutionStep] = []
    plan, retrieval, answer = execute_agent_plan(db, request, context, on_step=trace_events.append)
    for step in trace_events:
        yield {"type": "trace", "step": step.model_dump(mode="json")}
    yield {
        "type": "solver_summary",
        "solver_summary": plan.solver_summary,
        "replan_count": plan.replan_count,
        "replan_reason": plan.replan_reason,
    }
    yield {"type": "answer_delta", "delta": answer.answer, "answer": answer.answer}
    memory = consolidate_memory(
        db,
        ConsolidateMemoryRequest(
            project_id=request.project_id,
            session_id=request.session_id,
            sequence_id=request.sequence_id,
            user_query=request.user_query,
            asset_ids=request.asset_ids,
            todo_id=request.todo_id,
            answer=answer.answer,
            citations=answer.citations,
        ),
        todo=todo,
    )
    answer = attach_answer_quality(plan, retrieval, answer, memory)
    yield {"type": "answer_quality", "quality": answer.quality.model_dump(mode="json")}
    trace_id = f"trace-{uuid.uuid4().hex[:12]}"
    run = persist_research_run(
        db,
        project=project,
        session=session,
        request=request,
        context=context,
        plan=plan,
        retrieval=retrieval,
        answer=answer,
        memory=memory,
        todo=todo,
        trace_id=trace_id,
    )
    yield {"type": "complete", "run": run_to_detail(run).model_dump(mode="json")}
    start_long_term_memory_maintenance(project.id, session.id, request.sequence_id)


def create_and_run(
    db: Session,
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
) -> ResearchRunDetailResponse:
    result = run_research(
        db,
        TurnScopedRequest(
            project_id=project_id,
            session_id=session_id,
            sequence_id=payload.sequence_id,
            user_query=payload.user_query,
            asset_ids=payload.asset_ids,
            todo_id=payload.todo_id,
        ),
    )
    run = db.scalar(select(ResearchRun).where(ResearchRun.trace_id == result.trace_id))
    return get_run(db, run.id)


def create_agent_and_run(
    db: Session,
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
) -> ResearchRunDetailResponse:
    result = run_agent_research(
        db,
        TurnScopedRequest(
            project_id=project_id,
            session_id=session_id,
            sequence_id=payload.sequence_id,
            user_query=payload.user_query,
            asset_ids=payload.asset_ids,
            todo_id=payload.todo_id,
        ),
    )
    run = db.scalar(select(ResearchRun).where(ResearchRun.trace_id == result.trace_id))
    return get_run(db, run.id)
