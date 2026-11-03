"""Phase 0 smoke test: boot the backend in fully offline stub mode and run a few turns.

Run from the repository root:

    py -3.11 scripts/smoke_stub.py

It uses SQLite + the stub vector store + the stub embedding provider + the stub LLM,
so it needs no MySQL, Qdrant, or model downloads.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "experiments" / "phase0" / "smoke.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
DB_PATH.unlink(missing_ok=True)

os.environ["DATABASE_URL"] = f"sqlite:///{DB_PATH.as_posix()}"
os.environ["VECTOR_STORE_PROVIDER"] = "stub"
os.environ["EMBEDDING_PROVIDER"] = "stub"
os.environ["LLM_PROVIDER"] = "stub"
os.environ["LLM_API_KEY"] = ""
os.environ["EXECUTION_MODE"] = "local_rag"
os.environ["LIVE_TOOLS_ENABLED"] = "false"
os.environ["MCP_ENABLED"] = "false"

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.main import app  # noqa: E402


def request(client: TestClient, label: str, method: str, url: str, **kwargs):
    started = time.perf_counter()
    response = client.request(method, url, **kwargs)
    elapsed = time.perf_counter() - started
    print(f"[{label}] HTTP {response.status_code} in {elapsed:.3f}s")
    if response.status_code >= 400:
        print(f"  body={response.text[:500]}")
    return response, elapsed


def run_turn(client: TestClient, project_id: str, session_id: str, sequence_id: int, query: str, *, agent: bool) -> dict:
    path = "/agent/run" if agent else "/run"
    response, elapsed = request(
        client,
        f"{'agent' if agent else 'plan'} run #{sequence_id}",
        "POST",
        f"/api/v1/projects/{project_id}/sessions/{session_id}{path}",
        json={"user_query": query, "sequence_id": sequence_id},
    )
    run = response.json()
    trace = (run.get("plan") or {}).get("execution_trace") or []
    print(f"  query={query!r}")
    print(f"  status={run.get('status')} wall={elapsed:.3f}s steps={len(trace)}")
    print(f"  answer={run.get('answer_text', '')[:160]!r}")
    for step in trace:
        print(f"    - {step.get('action')}: {str(step.get('summary', ''))[:110]}")
    return run


def main() -> None:
    with TestClient(app) as client:
        health = client.get("/healthz").json()
        print(f"healthz: {health['status']} db={health['dependencies']['database']['driver']}")

        project = client.post("/api/v1/projects", json={"title": "Phase0"}).json()
        project_id = project["id"]
        plan_session = client.post(f"/api/v1/projects/{project_id}/sessions", json={"title": "plan"}).json()
        agent_session = client.post(f"/api/v1/projects/{project_id}/sessions", json={"title": "agent"}).json()
        print(f"project={project_id} plan_session={plan_session['id']} agent_session={agent_session['id']}")

        skills = client.get("/api/v1/skills").json()
        print(f"skills={len(skills.get('skills', []))} tools={len(skills.get('tools', []))}")
        print("tools=" + ", ".join(tool["name"] for tool in skills.get("tools", [])))

        print("\n== plan-and-solve path (/run) ==")
        run_turn(client, project_id, plan_session["id"], 1, "帮我梳理一下这个项目的检索流程。", agent=False)

        print("\n== agent loop path (/agent/run) ==")
        agent_id = agent_session["id"]
        run_turn(client, project_id, agent_id, 1, "请记住：我偏好简洁的中文回答。", agent=True)
        run_turn(client, project_id, agent_id, 2, "我刚才说了什么偏好？", agent=True)
        run_turn(client, project_id, agent_id, 3, "1 + 2 * 3 等于多少？", agent=True)

        print("\n== final state ==")
        runs = client.get(f"/api/v1/projects/{project_id}/sessions/{agent_id}/runs").json()
        print(f"agent_runs={len(runs)} statuses={[run['status'] for run in runs]}")
        memories = client.get(f"/api/v1/projects/{project_id}/memory").json()
        print(json.dumps(memories, ensure_ascii=False, indent=2)[:1200])


if __name__ == "__main__":
    main()
