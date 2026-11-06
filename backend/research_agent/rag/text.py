from __future__ import annotations

from datetime import datetime, timezone


def compact_text(text: str, limit: int = 80) -> str:
    return " ".join(text.split())[:limit].strip() or "未命名"


def dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        normalized = " ".join(value.split()).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def utc_now() -> datetime:
    return datetime.now(timezone.utc)

