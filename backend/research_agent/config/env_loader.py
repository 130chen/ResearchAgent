from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE_CANDIDATES = (Path.cwd() / ".env", PROJECT_ROOT / "backend" / ".env", PROJECT_ROOT / ".env")


def _load_env_file(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding real env vars.

    Supports blank lines, `#` comments, an optional `export ` prefix, and
    single/double quoted values. Values may contain `=`.
    """
    try:
        content = path.read_text(encoding="utf-8-sig")
    except (FileNotFoundError, OSError):
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        # Real environment variables always win over .env files.
        os.environ.setdefault(key, value)


def load_env_files() -> list[Path]:
    """Load the first existing .env files: cwd, backend/.env, then project root."""
    loaded: list[Path] = []
    seen: set[Path] = set()
    for candidate in ENV_FILE_CANDIDATES:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        _load_env_file(resolved)
        loaded.append(resolved)
    return loaded
