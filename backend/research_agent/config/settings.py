from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel

from backend.research_agent.config.env_loader import load_env_files


load_env_files()


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseModel):
    app_name: str = os.getenv("APP_NAME", "researchAgent2")
    app_version: str = os.getenv("APP_VERSION", "0.2.0")
    environment: str = os.getenv("ENVIRONMENT", "local")
    host: str = os.getenv("BACKEND_HOST", "0.0.0.0")
    port: int = int(os.getenv("BACKEND_PORT", "8001"))
    data_dir: Path = Path(os.getenv("DATA_DIR", "./data/researchAgent2"))
    # read_file 工具的工作区根；相对路径按进程工作目录解析。
    workspace_dir: Path = Path(
        os.getenv("WORKSPACE_DIR", os.getenv("DATA_DIR", "./data/researchAgent2"))
    )
    restrict_to_workspace: bool = os.getenv("RESTRICT_TO_WORKSPACE", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    read_file_extra_roots: list[str] = _split_csv(os.getenv("READ_FILE_EXTRA_ROOTS", ""))
    mysql_host: str = os.getenv("MYSQL_HOST", "127.0.0.1")
    mysql_port: int = int(os.getenv("MYSQL_PORT", "3306"))
    mysql_database: str = os.getenv("MYSQL_DATABASE", "agent_studio")
    mysql_user: str = os.getenv("MYSQL_USER", "agent")
    mysql_password: str = os.getenv("MYSQL_PASSWORD", "agent")
    redis_host: str = os.getenv("REDIS_HOST", "redis")
    redis_port: int = int(os.getenv("REDIS_PORT", "6379"))
    minio_host: str = os.getenv("MINIO_HOST", "minio")
    minio_port: int = int(os.getenv("MINIO_PORT", "9000"))
    minio_access_key: str = os.getenv("MINIO_ACCESS_KEY", os.getenv("MINIO_ROOT_USER", "minioadmin"))
    minio_secret_key: str = os.getenv("MINIO_SECRET_KEY", os.getenv("MINIO_ROOT_PASSWORD", "minioadmin"))
    minio_bucket_raw: str = os.getenv("MINIO_BUCKET_RAW", "agent-raw")
    minio_bucket_artifacts: str = os.getenv("MINIO_BUCKET_ARTIFACTS", "agent-artifacts")
    minio_secure: bool = os.getenv("MINIO_SECURE", "false").lower() in {"1", "true", "yes", "on"}
    qdrant_host: str = os.getenv("QDRANT_HOST", "qdrant")
    qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "knowledge_chunks")
    semantic_memory_collection: str = os.getenv("SEMANTIC_MEMORY_COLLECTION", "semantic_memory_facts")
    llm_provider: str = os.getenv("LLM_PROVIDER", "deepseek")
    llm_model: str = os.getenv("LLM_MODEL", "deepseek-chat")
    llm_api_base: str = os.getenv("LLM_API_BASE", "https://api.deepseek.com")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    embedding_model_dir: Path = Path(os.getenv("EMBEDDING_MODEL_DIR", "/models"))
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "1024"))
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "4"))
    embedding_max_length: int = int(os.getenv("EMBEDDING_MAX_LENGTH", "2048"))
    pdf_parser_provider: str = os.getenv("PDF_PARSER_PROVIDER", "auto")
    grobid_api_base: str = os.getenv("GROBID_API_BASE", "")
    grobid_timeout_seconds: float = float(os.getenv("GROBID_TIMEOUT_SECONDS", "20.0"))
    reranker_provider: str = os.getenv("RERANKER_PROVIDER", "local")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    reranker_model_dir: Path = Path(os.getenv("RERANKER_MODEL_DIR", "/models"))
    reranker_device: str = os.getenv("RERANKER_DEVICE", "cpu")
    reranker_batch_size: int = int(os.getenv("RERANKER_BATCH_SIZE", "2"))
    reranker_max_length: int = int(os.getenv("RERANKER_MAX_LENGTH", "1024"))
    query_rewrite_enabled: bool = os.getenv("QUERY_REWRITE_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
    query_rewrite_hyde_enabled: bool = os.getenv("QUERY_REWRITE_HYDE_ENABLED", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    query_rewrite_step_back_enabled: bool = os.getenv("QUERY_REWRITE_STEP_BACK_ENABLED", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    query_rewrite_max_queries: int = int(os.getenv("QUERY_REWRITE_MAX_QUERIES", "10"))
    retrieval_limit: int = int(os.getenv("RETRIEVAL_LIMIT", "5"))
    retrieval_candidate_limit: int = int(os.getenv("RETRIEVAL_CANDIDATE_LIMIT", "16"))
    asset_chunk_size: int = int(os.getenv("ASSET_CHUNK_SIZE", "500"))
    asset_parent_chunk_tokens: int = int(os.getenv("ASSET_PARENT_CHUNK_TOKENS", "1800"))
    asset_child_chunk_tokens: int = int(os.getenv("ASSET_CHILD_CHUNK_TOKENS", "480"))
    asset_child_chunk_overlap_tokens: int = int(os.getenv("ASSET_CHILD_CHUNK_OVERLAP_TOKENS", "80"))
    asset_context_snippet_chars: int = int(os.getenv("ASSET_CONTEXT_SNIPPET_CHARS", "1600"))
    working_memory_token_threshold: int = int(os.getenv("WORKING_MEMORY_TOKEN_THRESHOLD", "1200"))
    working_memory_compaction_ratio: float = float(os.getenv("WORKING_MEMORY_COMPACTION_RATIO", "0.75"))
    # --- 短期记忆压缩（与长期记忆 consolidation 无关）---------------------
    # 触发线 = 模型上下文容量 - 安全缓冲；缓冲留给输出、工具结果与压缩本身。
    short_term_model_context_limit: int = int(os.getenv("SHORT_TERM_MODEL_CONTEXT_LIMIT", "0"))
    short_term_compaction_buffer: int = int(os.getenv("SHORT_TERM_COMPACTION_BUFFER", "13000"))
    short_term_summary_max_tokens: int = int(os.getenv("SHORT_TERM_SUMMARY_MAX_TOKENS", "1200"))
    short_term_pinned_max_tokens: int = int(os.getenv("SHORT_TERM_PINNED_MAX_TOKENS", "1200"))
    # 最近若干条消息永远保留原文（令牌预算之外的最小完整性保障）。
    short_term_recent_min_messages: int = int(os.getenv("SHORT_TERM_RECENT_MIN_MESSAGES", "6"))
    # 最近消息块的目标令牌预算，超出后从最旧的可压缩消息开始压缩。
    short_term_recent_token_budget: int = int(os.getenv("SHORT_TERM_RECENT_TOKEN_BUDGET", "16000"))
    short_term_compaction_enabled: bool = os.getenv("SHORT_TERM_COMPACTION_ENABLED", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    # 模型名 -> 上下文容量（JSON），用于覆盖/扩展内置表，例如
    # SHORT_TERM_MODEL_LIMITS='{"my-model": 64000}'。
    short_term_model_limits: str = os.getenv("SHORT_TERM_MODEL_LIMITS", "")
    episodic_memory_limit: int = int(os.getenv("EPISODIC_MEMORY_LIMIT", "4"))
    semantic_memory_limit: int = int(os.getenv("SEMANTIC_MEMORY_LIMIT", "6"))
    upload_max_bytes: int = int(os.getenv("UPLOAD_MAX_BYTES", str(100 * 1024 * 1024)))
    resumable_upload_max_bytes: int = int(os.getenv("RESUMABLE_UPLOAD_MAX_BYTES", str(1024 * 1024 * 1024)))
    resumable_upload_chunk_size: int = int(os.getenv("RESUMABLE_UPLOAD_CHUNK_SIZE", str(8 * 1024 * 1024)))
    resumable_upload_backend: str = os.getenv("RESUMABLE_UPLOAD_BACKEND", "auto").strip().lower()
    resumable_upload_local_dir: Path = Path(
        os.getenv("RESUMABLE_UPLOAD_LOCAL_DIR", "./data/researchAgent2/uploads")
    )
    live_tools_enabled: bool = os.getenv("LIVE_TOOLS_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
    llm_tool_planner_enabled: bool = os.getenv("LLM_TOOL_PLANNER_ENABLED", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    llm_tool_planner_timeout_seconds: float = float(os.getenv("LLM_TOOL_PLANNER_TIMEOUT_SECONDS", "20.0"))
    agent_max_steps: int = int(os.getenv("AGENT_MAX_STEPS", "5"))

    public_web_search_enabled: bool = os.getenv("PUBLIC_WEB_SEARCH_ENABLED", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    live_tool_timeout_seconds: float = float(os.getenv("LIVE_TOOL_TIMEOUT_SECONDS", "8.0"))
    plan_react_max_tasks: int = int(os.getenv("PLAN_REACT_MAX_TASKS", "6"))
    plan_react_default_node_iterations: int = int(os.getenv("PLAN_REACT_DEFAULT_NODE_ITERATIONS", "4"))
    plan_react_llm_timeout_seconds: float = float(os.getenv("PLAN_REACT_LLM_TIMEOUT_SECONDS", "60.0"))
    mcp_enabled: bool = os.getenv("MCP_ENABLED", "true").lower() in {"1", "true", "yes", "on"}



    mcp_github_allowed_side_effect_tools: list[str] = _split_csv(
        os.getenv("MCP_GITHUB_ALLOWED_SIDE_EFFECT_TOOLS", "")
    )
    github_personal_access_token: str = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN", "")
    mcp_github_tool_allowlist: list[str] = _split_csv(
        os.getenv("MCP_GITHUB_TOOL_ALLOWLIST", "get_me,search_repositories,search_code")
    )
    mcp_servers_config_path: str = os.getenv("MCP_SERVERS_CONFIG_PATH", "mcp_servers.json")
    mcp_protocol_version: str = os.getenv("MCP_PROTOCOL_VERSION", "2025-06-18")
    mcp_request_timeout_seconds: float = float(os.getenv("MCP_REQUEST_TIMEOUT_SECONDS", "30.0"))
    mcp_initialize_timeout_seconds: float = float(os.getenv("MCP_INITIALIZE_TIMEOUT_SECONDS", "20.0"))
    cors_origins: list[str] = _split_csv(os.getenv("CORS_ORIGINS", "*"))
    database_url: str = os.getenv("DATABASE_URL", "")

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or (
            f"mysql+pymysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}"
        )


settings = Settings()


