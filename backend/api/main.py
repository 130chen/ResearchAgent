from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from time import perf_counter

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

try:
    from api import bootstrap as _bootstrap
except ModuleNotFoundError:
    from backend.api import bootstrap as _bootstrap
from backend.research_agent.rag.ingestion.asset_ingest import parse_uploaded_asset
from backend.research_agent.config import settings
from backend.research_agent.context.db import get_db, init_db
from backend.research_agent.context.models import (
    AgentEventResponse,
    AgentTraceResponse,
    AssetCreate,
    AssetResponse,
    AssetUpdate,
    ChatSessionCreate,
    ChatSessionResponse,
    ChatSessionUpdate,
    ForkRunRequest,
    MemoryRecordResponse,
    ProjectCreate,
    ProjectResponse,
    ProjectUpdate,
    ReplayRunRequest,
    ResumableUploadCompleteRequest,
    ResumableUploadInitRequest,
    ResumableUploadStatusResponse,
    ResearchRunDetailResponse,
    ResearchTurnRequest,
    TurnScopedRequest,
    TodoCreate,
    TodoResponse,
    TodoUpdate,
)
from backend.research_agent.memory.semantic_store import ensure_semantic_memory_store
from backend.research_agent.runtime.bootstrap import get_tool_registry
from backend.research_agent.actions.assets import (
    create_asset,
    delete_asset,
    list_assets,
    update_asset,
)
from backend.research_agent.actions.projects import (
    create_project,
    create_session,
    delete_project,
    delete_session,
    get_project,
    list_projects,
    list_sessions,
    project_to_response,
    update_project,
    update_session,
)
from backend.research_agent.agent.loop import run_agent
from backend.research_agent.actions.todos import (
    create_todo,
    delete_todo,
    list_todos,
    update_todo,
)
from backend.research_agent.assets.upload.operations import (
    complete_resumable_asset_upload,
    init_resumable_asset_upload,
    resumable_upload_status,
    upload_resumable_asset_chunk,
)
from backend.research_agent.actions.services import (
    get_run,
    get_run_record,
    list_child_runs,
    list_memory,
    list_session_runs,
    parent_run_summary,
    run_to_detail,
)
from backend.research_agent.runs.operations import (
    build_agent_trace,
    get_run_event,
    list_run_events,
)
from backend.research_agent.runs.time_travel import (
    collect_time_travel,
    fork_run,
    replay_run,
)
from backend.research_agent.rag.vector_store import ensure_vector_store
from backend.research_agent.mcp.manager import MCPManager

static_dir = Path(__file__).resolve().parents[2] / "frontend"
logger = logging.getLogger("uvicorn.error")


def format_file_size(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.0f}MB"
    if size >= 1024:
        return f"{size / 1024:.0f}KB"
    return f"{size}B"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    ensure_vector_store()
    ensure_semantic_memory_store()

    mcp_manager = MCPManager(get_tool_registry())
    await mcp_manager.start()
    app.state.mcp_manager = mcp_manager

    try:
        yield
    finally:
        await mcp_manager.close()



#意思是将一个上下文管理器定义为fastapi的lifespan，启动时执行yield之前的代码，应用关闭时执行yield之后的代码
app = FastAPI(
    title="researchAgent2 Backend API",
    version=settings.app_version,
    description="Project-scoped chat workspace with layered memory and a global knowledge base.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def workspace() -> HTMLResponse:
    return HTMLResponse(
        (static_dir / "index.html").read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/static/{filename}", include_in_schema=False)
async def static_asset(filename: str) -> Response:
    path = static_dir / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Static file not found")
    media_type = {
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
    }.get(path.suffix, "text/plain; charset=utf-8")
    return Response(
        path.read_text(encoding="utf-8"),
        media_type=media_type,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/healthz")
async def healthz() -> dict[str, object]:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "dependencies": {
            "database": {
                "driver": "mysql+asyncmy" if settings.resolved_database_url.startswith("mysql") else "sqlite+aiosqlite",
                "host": settings.mysql_host,
                "port": settings.mysql_port,
                "name": settings.mysql_database,
            },
            "redis": f"{settings.redis_host}:{settings.redis_port}",
            "minio": f"{settings.minio_host}:{settings.minio_port}",
            "qdrant": f"{settings.qdrant_host}:{settings.qdrant_port}",
        },
    }


@app.get("/api/v1/projects", response_model=list[ProjectResponse])
async def list_projects_endpoint(db: AsyncSession = Depends(get_db)) -> list[ProjectResponse]:
    return await list_projects(db)


@app.post("/api/v1/projects", response_model=ProjectResponse)
async def create_project_endpoint(payload: ProjectCreate, db: AsyncSession = Depends(get_db)) -> ProjectResponse:
    return await create_project(db, payload)


@app.get("/api/v1/projects/{project_id}", response_model=ProjectResponse)
async def get_project_endpoint(project_id: str, db: AsyncSession = Depends(get_db)) -> ProjectResponse:
    try:
        return await project_to_response(db, await get_project(db, project_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/api/v1/projects/{project_id}", response_model=ProjectResponse)
async def update_project_endpoint(project_id: str, payload: ProjectUpdate, db: AsyncSession = Depends(get_db)) -> ProjectResponse:
    try:
        return await update_project(db, project_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/v1/projects/{project_id}")
async def delete_project_endpoint(project_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, str]:
    try:
        await delete_project(db, project_id)
        return {"status": "deleted"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/projects/{project_id}/sessions", response_model=list[ChatSessionResponse])
async def list_sessions_endpoint(project_id: str, db: AsyncSession = Depends(get_db)) -> list[ChatSessionResponse]:
    try:
        return await list_sessions(db, project_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/projects/{project_id}/sessions", response_model=ChatSessionResponse)
async def create_session_endpoint(
    project_id: str,
    payload: ChatSessionCreate,
    db: AsyncSession = Depends(get_db),
) -> ChatSessionResponse:
    try:
        return await create_session(db, project_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/api/v1/sessions/{session_id}", response_model=ChatSessionResponse)
async def update_session_endpoint(
    session_id: str,
    payload: ChatSessionUpdate,
    db: AsyncSession = Depends(get_db),
) -> ChatSessionResponse:
    try:
        return await update_session(db, session_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/v1/projects/{project_id}/sessions/{session_id}")
async def delete_session_endpoint(project_id: str, session_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, str]:
    try:
        await delete_session(db, project_id, session_id)
        return {"status": "deleted"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get(
    "/api/v1/projects/{project_id}/sessions/{session_id}/runs",
    response_model=list[ResearchRunDetailResponse],
)
async def list_session_runs_endpoint(
    project_id: str,
    session_id: str,
    db: AsyncSession = Depends(get_db),
) -> list[ResearchRunDetailResponse]:
    try:
        return await list_session_runs(db, project_id, session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


async def _complete_run(
    db: AsyncSession,
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
) -> ResearchRunDetailResponse:
    """Collect the final run from the single agent entry.

    No second lifecycle here: this only consumes ``run_agent`` events until the
    terminal ``complete`` event, which the agent emits after it has written
    memory, persisted the run and started long-term maintenance.
    """

    request = TurnScopedRequest(
        project_id=project_id,
        session_id=session_id,
        sequence_id=payload.sequence_id,
        user_query=payload.user_query,
        asset_ids=payload.asset_ids,
        todo_id=payload.todo_id,
    )
    run_payload: dict[str, object] | None = None
    async for event in run_agent(db, request):
        if event.get("type") == "complete":
            run_payload = event.get("run")
    if run_payload is None:
        raise RuntimeError("Agent turn finished without a complete event")
    return ResearchRunDetailResponse.model_validate(run_payload)


@app.post(
    "/api/v1/projects/{project_id}/sessions/{session_id}/run",
    response_model=ResearchRunDetailResponse,
)
async def create_and_run_endpoint(
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
    db: AsyncSession = Depends(get_db),
) -> ResearchRunDetailResponse:
    try:
        return await _complete_run(db, project_id, session_id, payload)
    except ValueError as exc:
        detail = str(exc)
        status_code = 404 if "not found" in detail.lower() else 400
        raise HTTPException(status_code=status_code, detail=detail) from exc

#用户问答入口
@app.post("/api/v1/projects/{project_id}/sessions/{session_id}/run/stream")
async def create_and_run_stream_endpoint(
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    request_payload = {
        "project_id": project_id,
        "session_id": session_id,
        "sequence_id": payload.sequence_id,
        "user_query": payload.user_query,
        "asset_ids": payload.asset_ids,
        "todo_id": payload.todo_id,
    }

    async def event_stream():
        try:
            async for event in run_agent(
                db,
                TurnScopedRequest.model_validate(request_payload),
            ):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except ValueError as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False) + "\n"
        except Exception as exc:  # pragma: no cover - runtime safeguard
            yield json.dumps({"type": "error", "detail": f"Streaming run failed: {exc}"}, ensure_ascii=False) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


@app.post(
    "/api/v1/projects/{project_id}/sessions/{session_id}/agent/run",
    response_model=ResearchRunDetailResponse,
)
async def create_agent_and_run_endpoint(
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
    db: AsyncSession = Depends(get_db),
) -> ResearchRunDetailResponse:
    try:
        return await _complete_run(db, project_id, session_id, payload)
    except ValueError as exc:
        detail = str(exc)
        status_code = 404 if "not found" in detail.lower() else 400
        raise HTTPException(status_code=status_code, detail=detail) from exc

#流式入口
@app.post("/api/v1/projects/{project_id}/sessions/{session_id}/agent/run/stream")
async def create_agent_and_run_stream_endpoint(
    project_id: str,
    session_id: str,
    payload: ResearchTurnRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    request_payload = {
        "project_id": project_id,
        "session_id": session_id,
        "sequence_id": payload.sequence_id,
        "user_query": payload.user_query,
        "asset_ids": payload.asset_ids,
        "todo_id": payload.todo_id,
    }

    async def event_stream():
        try:
            async for event in run_agent(
                db,
                TurnScopedRequest.model_validate(request_payload),
            ):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except ValueError as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False) + "\n"
        except Exception as exc:  # pragma: no cover - runtime safeguard
            yield json.dumps({"type": "error", "detail": f"Agent streaming run failed: {exc}"}, ensure_ascii=False) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/v1/runs/{run_id}", response_model=ResearchRunDetailResponse)
async def get_run_endpoint(run_id: str, db: AsyncSession = Depends(get_db)) -> ResearchRunDetailResponse:
    try:
        return await get_run(db, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Agent execution trace / time travel
# ---------------------------------------------------------------------------


def _time_travel_status_code(detail: str) -> int:
    lowered = detail.lower()
    if "not found" in lowered:
        return 404
    return 400


@app.get("/api/v1/runs/{run_id}/events", response_model=list[AgentEventResponse])
async def list_run_events_endpoint(
    run_id: str,
    db: AsyncSession = Depends(get_db),
) -> list[AgentEventResponse]:
    try:
        await get_run_record(db, run_id)
        return await list_run_events(db, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/runs/{run_id}/events/{event_id}", response_model=AgentEventResponse)
async def get_run_event_endpoint(
    run_id: str,
    event_id: str,
    db: AsyncSession = Depends(get_db),
) -> AgentEventResponse:
    try:
        await get_run_record(db, run_id)
        return await get_run_event(db, run_id, event_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/runs/{run_id}/trace", response_model=AgentTraceResponse)
async def get_run_trace_endpoint(
    run_id: str,
    db: AsyncSession = Depends(get_db),
) -> AgentTraceResponse:
    try:
        run = await get_run_record(db, run_id)
        return await build_agent_trace(
            db,
            run,
            run_detail=run_to_detail(run),
            parent_run=await parent_run_summary(db, run),
            child_runs=await list_child_runs(db, run.id),
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _time_travel_stream(stream_factory) -> StreamingResponse:
    """NDJSON wrapper shared by the replay/fork streaming endpoints."""

    async def event_stream():
        try:
            async for event in stream_factory():
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except ValueError as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False) + "\n"
        except Exception as exc:  # pragma: no cover - runtime safeguard
            yield json.dumps(
                {"type": "error", "detail": f"Time travel failed: {exc}"},
                ensure_ascii=False,
            ) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/v1/runs/{run_id}/replay", response_model=ResearchRunDetailResponse)
async def replay_run_endpoint(
    run_id: str,
    payload: ReplayRunRequest,
    db: AsyncSession = Depends(get_db),
) -> ResearchRunDetailResponse:
    try:
        return await collect_time_travel(replay_run(db, run_id, payload.event_id))
    except ValueError as exc:
        raise HTTPException(status_code=_time_travel_status_code(str(exc)), detail=str(exc)) from exc


@app.post("/api/v1/runs/{run_id}/replay/stream")
async def replay_run_stream_endpoint(
    run_id: str,
    payload: ReplayRunRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    return _time_travel_stream(lambda: replay_run(db, run_id, payload.event_id))


@app.post("/api/v1/runs/{run_id}/fork", response_model=ResearchRunDetailResponse)
async def fork_run_endpoint(
    run_id: str,
    payload: ForkRunRequest,
    db: AsyncSession = Depends(get_db),
) -> ResearchRunDetailResponse:
    try:
        return await collect_time_travel(fork_run(db, run_id, payload.event_id, payload.instruction))
    except ValueError as exc:
        raise HTTPException(status_code=_time_travel_status_code(str(exc)), detail=str(exc)) from exc


@app.post("/api/v1/runs/{run_id}/fork/stream")
async def fork_run_stream_endpoint(
    run_id: str,
    payload: ForkRunRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    return _time_travel_stream(
        lambda: fork_run(db, run_id, payload.event_id, payload.instruction)
    )


@app.get("/api/v1/assets", response_model=list[AssetResponse])
async def list_assets_endpoint(db: AsyncSession = Depends(get_db)) -> list[AssetResponse]:
    return await list_assets(db)


@app.post("/api/v1/assets", response_model=AssetResponse)
async def create_asset_endpoint(payload: AssetCreate, db: AsyncSession = Depends(get_db)) -> AssetResponse:
    return await create_asset(db, payload)


@app.post("/api/v1/assets/uploads/init", response_model=ResumableUploadStatusResponse)
async def init_resumable_asset_upload_endpoint(
    payload: ResumableUploadInitRequest,
    db: AsyncSession = Depends(get_db),
) -> ResumableUploadStatusResponse:
    try:
        return await init_resumable_asset_upload(db, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/assets/uploads/{upload_id}/status", response_model=ResumableUploadStatusResponse)
async def resumable_asset_upload_status_endpoint(
    upload_id: str,
    db: AsyncSession = Depends(get_db),
) -> ResumableUploadStatusResponse:
    try:
        return await resumable_upload_status(db, upload_id)
    except ValueError as exc:
        detail = str(exc)
        status_code = 404 if "not found" in detail.lower() else 400
        raise HTTPException(status_code=status_code, detail=detail) from exc


@app.post("/api/v1/assets/uploads/{upload_id}/chunks", response_model=ResumableUploadStatusResponse)
async def upload_resumable_asset_chunk_endpoint(
    upload_id: str,
    chunk_index: int = Form(...),
    chunk: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> ResumableUploadStatusResponse:
    try:
        data = await chunk.read()
        if not data:
            raise ValueError("Chunk is empty")
        return await upload_resumable_asset_chunk(
            db,
            upload_id,
            chunk_index=chunk_index,
            data=data,
            content_type=chunk.content_type or "application/octet-stream",
        )
    except ValueError as exc:
        detail = str(exc)
        status_code = 404 if "not found" in detail.lower() else 400
        raise HTTPException(status_code=status_code, detail=detail) from exc


@app.post("/api/v1/assets/uploads/{upload_id}/complete", response_model=ResumableUploadStatusResponse)
async def complete_resumable_asset_upload_endpoint(
    upload_id: str,
    payload: ResumableUploadCompleteRequest,
    db: AsyncSession = Depends(get_db),
) -> ResumableUploadStatusResponse:
    try:
        return await complete_resumable_asset_upload(db, upload_id, payload)
    except ValueError as exc:
        detail = str(exc)
        status_code = 404 if "not found" in detail.lower() else 400
        raise HTTPException(status_code=status_code, detail=detail) from exc


@app.post("/api/v1/assets/upload-file", response_model=AssetResponse)
async def upload_asset_file_endpoint(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    asset_type: str | None = Form(default=None),
    db: AsyncSession = Depends(get_db),
) -> AssetResponse:
    filename = file.filename or "upload"
    started_at = perf_counter()
    logger.info(
        "asset_upload_started filename=%s size_hint=%s declared_type=%s title=%s",
        filename,
        getattr(file, "size", "unknown"),
        asset_type or "",
        title or "",
    )
    raw = await file.read()
    read_elapsed_ms = (perf_counter() - started_at) * 1000
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(raw) > settings.upload_max_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file exceeds {format_file_size(settings.upload_max_bytes)}",
        )
    parse_started_at = perf_counter()
    try:
        parsed = parse_uploaded_asset(filename=filename, raw=raw, title=title, asset_type=asset_type)
    except ValueError as exc:
        logger.warning(
            "asset_upload_parse_failed filename=%s size_bytes=%s read_ms=%.1f parse_ms=%.1f detail=%s",
            filename,
            len(raw),
            read_elapsed_ms,
            (perf_counter() - parse_started_at) * 1000,
            str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    parse_elapsed_ms = (perf_counter() - parse_started_at) * 1000
    save_started_at = perf_counter()
    asset = await create_asset(
        db,
        AssetCreate(
            title=parsed.title,
            asset_type=parsed.asset_type,
            content=parsed.content,
        ),
    )
    save_elapsed_ms = (perf_counter() - save_started_at) * 1000
    total_elapsed_ms = (perf_counter() - started_at) * 1000
    logger.info(
        "asset_upload_completed filename=%s asset_id=%s asset_type=%s size_bytes=%s content_chars=%s read_ms=%.1f parse_ms=%.1f save_ms=%.1f total_ms=%.1f",
        filename,
        asset.id,
        asset.asset_type,
        len(raw),
        len(parsed.content),
        read_elapsed_ms,
        parse_elapsed_ms,
        save_elapsed_ms,
        total_elapsed_ms,
    )
    return asset


@app.patch("/api/v1/assets/{asset_id}", response_model=AssetResponse)
async def update_asset_endpoint(asset_id: str, payload: AssetUpdate, db: AsyncSession = Depends(get_db)) -> AssetResponse:
    try:
        return await update_asset(db, asset_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/v1/assets/{asset_id}")
async def delete_asset_endpoint(asset_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, str]:
    try:
        await delete_asset(db, asset_id)
        return {"status": "deleted"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/projects/{project_id}/todos", response_model=list[TodoResponse])
async def list_todos_endpoint(project_id: str, db: AsyncSession = Depends(get_db)) -> list[TodoResponse]:
    try:
        return await list_todos(db, project_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/projects/{project_id}/todos", response_model=TodoResponse)
async def create_todo_endpoint(project_id: str, payload: TodoCreate, db: AsyncSession = Depends(get_db)) -> TodoResponse:
    try:
        return await create_todo(db, project_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.patch("/api/v1/todos/{todo_id}", response_model=TodoResponse)
async def update_todo_endpoint(todo_id: str, payload: TodoUpdate, db: AsyncSession = Depends(get_db)) -> TodoResponse:
    try:
        return await update_todo(db, todo_id, payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/v1/todos/{todo_id}")
async def delete_todo_endpoint(todo_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, str]:
    try:
        await delete_todo(db, todo_id)
        return {"status": "deleted"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/projects/{project_id}/memory", response_model=list[MemoryRecordResponse])
async def list_memory_endpoint(project_id: str, db: AsyncSession = Depends(get_db)) -> list[MemoryRecordResponse]:
    try:
        return await list_memory(db, project_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

