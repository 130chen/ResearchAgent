from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from backend.research_agent.rag.ingestion.processing import pdf_document


SUPPORTED_UPLOAD_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf"}
MARKDOWN_EXTENSIONS = {".md", ".markdown"}


@dataclass
class ParsedAssetFile:
    title: str
    asset_type: str
    content: str
    filename: str


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def collapse_blank_lines(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def decode_text_content(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Uploaded file must be UTF-8 or GB18030 encoded text")


def uploaded_asset_title(filename: str, title: str | None = None) -> str:
    fallback = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = Path(fallback).stem or fallback
    return (title or stem).strip()


def strip_front_matter(text: str) -> str:
    normalized = normalize_newlines(text)
    if not normalized.startswith("---\n"):
        return normalized
    closing = normalized.find("\n---\n", 4)
    if closing == -1:
        return normalized
    return normalized[closing + 5 :].lstrip()


def infer_asset_type(filename: str, provided: str | None = None) -> str:
    explicit = (provided or "").strip()
    if explicit:
        return explicit
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in MARKDOWN_EXTENSIONS:
        return "markdown"
    return "note"


def markdown_document(text: str, *, title: str, filename: str) -> str:
    body = collapse_blank_lines(strip_front_matter(text))
    if not body:
        raise ValueError("Markdown file is empty")
    lines = body.splitlines()
    first_non_empty = next((line for line in lines if line.strip()), "")
    if first_non_empty.startswith("#"):
        remainder = body[len(first_non_empty) :].lstrip()
        parts = [first_non_empty.strip(), f"来源文件：{filename}"]
        if remainder:
            parts.append(remainder)
        return collapse_blank_lines("\n\n".join(parts))
    return collapse_blank_lines(f"# {title}\n\n来源文件：{filename}\n\n{body}")


def text_document(text: str, *, title: str, filename: str) -> str:
    body = collapse_blank_lines(normalize_newlines(text))
    if not body:
        raise ValueError("Text file is empty")
    return collapse_blank_lines(f"# {title}\n\n来源文件：{filename}\n\n{body}")

#处理3种格式的文档

def parse_uploaded_asset(
    *,
    filename: str,
    raw: bytes,
    title: str | None = None,
    asset_type: str | None = None,
) -> ParsedAssetFile:
    """解析上传文件，将不同格式的文件统一转换为 Markdown 文本。"""

    # 获取文件后缀并校验是否为支持的格式
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise ValueError("Only .txt, .md, .markdown and .pdf files are supported")

    # 确定资产标题和类型（优先使用传入值，否则根据文件名推断）
    resolved_title = uploaded_asset_title(filename, title)
    resolved_type = infer_asset_type(filename, asset_type)

    if suffix == ".pdf":
        # PDF：提取文档内容并转换为 Markdown
        content = pdf_document(raw, title=resolved_title, filename=filename)
    else:
        # TXT / Markdown：先将文件字节解码为字符串
        decoded = decode_text_content(raw)

        # Markdown 保留原有结构，TXT 则包装为 Markdown 格式
        content = (
            markdown_document(decoded, title=resolved_title, filename=filename)
            if suffix in MARKDOWN_EXTENSIONS
            else text_document(decoded, title=resolved_title, filename=filename)
        )

    # 返回统一的资产数据结构，供后续存储与分块使用
    return ParsedAssetFile(
        title=resolved_title,
        asset_type=resolved_type,
        content=content,
        filename=filename,
    )



