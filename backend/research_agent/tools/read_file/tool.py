"""按路径读取文件内容。

仿照 nanobot 的 ``ReadFileTool``，适配本项目的同步 ``Tool`` 契约：

- 所有路径先经过 ``_resolve_read_path`` 的工作区包含性检查（见 .agent/security.md）；
- 文本按行编号返回，支持 ``offset`` / ``limit`` 分段读取；
- PDF 按页返回，复用 ``rag.ingestion.processing.normalize_pdf_text`` 的清洗规则；
- ``.docx`` / ``.xlsx`` / ``.pptx`` 的解析库按需惰性导入，未安装时给出明确提示；
- 当前运行时无法把图片作为内容块注入工具结果，图片只返回元信息。

刻意没有移植 nanobot 的「文件未变更」读回执：工具实例在进程内共享，
per-instance 状态会跨请求泄漏，本项目没有对应的 per-turn 存储。
"""

from __future__ import annotations

import codecs
import io
import os
import stat
from pathlib import Path
from typing import BinaryIO

from pydantic import Field

from backend.research_agent.config import settings
from backend.research_agent.runtime.contracts import Tool, ToolContext, ToolInput, ToolResult
from backend.research_agent.runtime.errors import ToolError


# agent/loop.py 会把工具输出截到 4000 字符（_TOOL_OUTPUT_LIMIT），
# 这里留出余量，保证分页提示不会被外层截断。
MAX_CHARS = 3_500
MAX_FILE_BYTES = 50 * 1024 * 1024
DEFAULT_LIMIT = 200
MAX_LIMIT = 2_000
MAX_LINE_CHARS = 2_000
MAX_PDF_PAGES = 20
MAX_OFFICE_LINES = 50_000
_HEAD_BYTES = 64 * 1024

OFFICE_SUFFIXES = {".docx", ".xlsx", ".pptx"}

_BOMS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

_WINDOWS_RESERVED_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
}

_POSIX_BLOCKED_PREFIXES = ("/dev", "/proc", "/sys")


class ReadFileError(ToolError):
    """可预期的读取失败；agent loop 会把 message 原样回给模型。"""

    code = "read_file_failed"


class ReadFileInput(ToolInput):
    path: str = Field(
        min_length=1,
        max_length=1000,
        description=(
            "要读取的文件路径。绝对路径，或相对于工作区根目录的路径；"
            "路径必须落在允许的工作区内。"
        ),
    )
    offset: int = Field(
        default=1,
        ge=1,
        description="从第几行开始读取，从 1 开始。",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=MAX_LIMIT,
        description=f"最多读取多少行，默认 {DEFAULT_LIMIT}。",
    )
    pages: str | None = Field(
        default=None,
        max_length=200,
        description=(
            'PDF 页码范围，例如 "1-5"、"3,7"、"10-"；不填则从第 1 页开始读取。'
            "只对 PDF 生效。"
        ),
    )


# --- 路径与安全检查 -----------------------------------------------------


def _normalized(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _within(root: Path, target: Path) -> bool:
    try:
        common = os.path.commonpath([_normalized(root), _normalized(target)])
    except ValueError:
        # Windows 上不同盘符会抛 ValueError。
        return False
    return common == _normalized(root)


def _allowed_roots() -> list[Path]:
    """工作区 + 上传目录（内部额外读根）+ 显式配置的额外读根。"""

    candidates = [
        settings.workspace_dir,
        settings.resumable_upload_local_dir,
        *settings.read_file_extra_roots,
    ]
    roots: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = Path(candidate).expanduser().resolve(strict=False)
        key = _normalized(resolved)
        if key in seen:
            continue
        seen.add(key)
        roots.append(resolved)
    return roots


def _resolve_read_path(raw: str) -> Path:
    """把用户给的路径解析成绝对路径，并做工作区包含性检查。"""

    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = Path(settings.workspace_dir).expanduser() / candidate
    try:
        resolved = candidate.resolve(strict=False)
    except OSError as exc:
        raise ReadFileError(f"无法解析路径 {raw}：{exc}") from exc

    if not settings.restrict_to_workspace:
        return resolved

    roots = _allowed_roots()
    if not any(_within(root, resolved) for root in roots):
        raise ReadFileError(
            f"拒绝读取 {raw}：路径不在允许的工作区内。",
            details={"path": raw, "allowed_roots": [str(root) for root in roots]},
        )
    return resolved


def _is_blocked_device(path: Path) -> bool:
    """拦截会挂起或产生无限输出的设备路径。"""

    text = str(path)
    if os.name == "nt":
        if text.startswith("\\\\?\\") or text.startswith("\\\\.\\"):
            return True
        return (
            path.name.lower() in _WINDOWS_RESERVED_NAMES
            or path.stem.lower() in _WINDOWS_RESERVED_NAMES
        )
    return any(text == prefix or text.startswith(prefix + os.sep) for prefix in _POSIX_BLOCKED_PREFIXES)


def _open_regular(path: Path) -> BinaryIO:
    """以只读方式打开，并确认拿到的是普通文件而不是管道/设备。"""

    flags = os.O_RDONLY
    flags |= getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        file_descriptor = os.open(path, flags)
    except PermissionError as exc:
        raise ReadFileError(f"没有权限读取文件：{path}") from exc
    except OSError as exc:
        raise ReadFileError(f"无法打开文件 {path}：{exc.strerror or exc}") from exc

    info = os.fstat(file_descriptor)
    if not stat.S_ISREG(info.st_mode):
        os.close(file_descriptor)
        raise ReadFileError(f"不是普通文件：{path}")
    return os.fdopen(file_descriptor, "rb")


# --- 内容解码 -----------------------------------------------------------


def _detect_encoding(head: bytes) -> str:
    """识别 BOM，否则在样本上依次尝试 UTF-8 / GB18030（与上传解析一致）。"""

    for bom, encoding in _BOMS:
        if head.startswith(bom):
            return encoding

    # 用样本探测：宁可放宽到能解码，真正的解码错误在逐行读取时再报。
    for encoding in ("utf-8", "gb18030"):
        try:
            head.decode(encoding)
            return encoding
        except UnicodeDecodeError as exc:
            # 样本被 _HEAD_BYTES 边界切断多字节字符时，末尾几个字节的失败不算编码不匹配。
            if len(head) >= _HEAD_BYTES and exc.start >= len(head) - 4:
                return encoding
            continue
    return "utf-8"


def _detect_image_mime(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    return None


# --- 渲染 ---------------------------------------------------------------


def _clip(content: str) -> str:
    """兜底截断；正常路径下分页预算已经保证不会走到这里。"""

    if len(content) <= MAX_CHARS:
        return content
    return content[:MAX_CHARS] + (
        f"\n\n…(内容超过 {MAX_CHARS} 字符已截断；请使用更小的 limit 或更大的 offset 继续读取)"
    )


def _render(
    selected: list[str],
    *,
    offset: int,
    total: int,
) -> tuple[str, dict[str, object]]:
    """渲染选中的行，并在字符预算内保留完整的续读提示。

    分页提示必须留在输出里，所以这里是按预算提前收口，而不是渲染完再整段截断。
    """

    rendered: list[str] = []
    truncated_lines = 0
    used = 0
    budget = MAX_CHARS - 160  # 留给 footer 的空间
    for number, line in enumerate(selected, start=offset):
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + " …"
            truncated_lines += 1
        entry = f"{number:>6}\t{line}"
        if rendered and used + len(entry) + 1 > budget:
            break
        rendered.append(entry)
        used += len(entry) + 1

    start = offset
    end = offset + len(rendered) - 1
    footer = (
        f"(Showing lines {start}-{end} of {total}. Use offset={end + 1} to continue.)"
        if end < total
        else f"(End of file — {total} lines total)"
    )
    if truncated_lines:
        footer += f"（{truncated_lines} 行超长已截断）"
    meta: dict[str, object] = {
        "start": start,
        "end": end,
        "total": total,
    }
    if truncated_lines:
        meta["truncated_lines"] = truncated_lines
    return "\n".join(rendered) + "\n\n" + footer, meta


def _format_lines(
    lines: list[str],
    *,
    offset: int,
    limit: int,
) -> tuple[str, dict[str, object]]:
    """把内存里的全文切成 ``offset`` / ``limit`` 窗口再来渲染。"""

    total = len(lines)
    if total == 0:
        return "(文件为空)", {"start": 0, "end": 0, "total": 0}
    if offset > total:
        return (
            f"(offset={offset} 超过文件总行数 {total})",
            {"start": 0, "end": 0, "total": total},
        )
    return _render(lines[offset - 1 : offset - 1 + limit], offset=offset, total=total)


def _read_plain(
    path: Path,
    *,
    offset: int,
    limit: int,
) -> tuple[str, str, dict[str, object]]:
    """流式读取文本：只保留目标窗口，但统计全文行数。"""

    with _open_regular(path) as handle:
        head = handle.read(_HEAD_BYTES)

        image_mime = _detect_image_mime(head[:16])
        if image_mime is not None:
            size = os.fstat(handle.fileno()).st_size
            return (
                "image",
                f"图片文件：{path.name}（{image_mime}，{size} 字节）。"
                "当前运行时不支持把图片内容注入工具结果；"
                "如需分析图片，请先上传为知识资产或改用 OCR。",
                {"mime": image_mime, "bytes": size},
            )

        if not head.startswith(tuple(bom for bom, _ in _BOMS)) and b"\x00" in head:
            raise ReadFileError("看起来是二进制文件，无法按文本读取。")

        encoding = _detect_encoding(head)
        handle.seek(0)

        window: list[str] = []
        total = 0
        end_line = offset - 1 + limit
        try:
            with io.TextIOWrapper(handle, encoding=encoding, newline="") as stream:
                for index, line in enumerate(stream, start=1):
                    total = index
                    if offset <= index <= end_line:
                        window.append(line.rstrip("\r\n"))
        except UnicodeDecodeError as exc:
            raise ReadFileError(
                f"无法按 {encoding} 解码文件内容：{exc.reason}（字节位置 {exc.start}）。",
                details={"encoding": encoding},
            ) from exc

    if total == 0:
        content, meta = "(文件为空)", {"start": 0, "end": 0, "total": 0}
    elif offset > total:
        content, meta = (
            f"(offset={offset} 超过文件总行数 {total})",
            {"start": 0, "end": 0, "total": total},
        )
    else:
        content, meta = _render(window, offset=offset, total=total)
    meta["encoding"] = encoding
    return "text", _clip(content), meta


# --- PDF ----------------------------------------------------------------


def _parse_page_spec(spec: str | None, total: int) -> list[int]:
    if not spec or not spec.strip():
        return list(range(1, min(total, MAX_PDF_PAGES) + 1))

    pages: list[int] = []
    for part in spec.replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                left, right = part.split("-", 1)
                start = int(left) if left.strip() else 1
                end = int(right) if right.strip() else total
            else:
                start = end = int(part)
        except ValueError as exc:
            raise ReadFileError(f"页码范围 {part!r} 无法解析。") from exc

        if start < 1 or end > total or start > end:
            raise ReadFileError(f"页码范围 {part!r} 无效（文件共 {total} 页）。")
        pages.extend(range(start, end + 1))

    unique: list[int] = []
    for page in pages:
        if page not in unique:
            unique.append(page)
    if not unique:
        raise ReadFileError(f"页码范围 {spec!r} 没有选中任何页面。")
    if len(unique) > MAX_PDF_PAGES:
        raise ReadFileError(
            f"一次最多读取 {MAX_PDF_PAGES} 页，当前请求 {len(unique)} 页；请缩小 pages 范围。"
        )
    return unique


def _read_pdf(path: Path, pages: str | None) -> tuple[str, dict[str, object]]:
    from backend.research_agent.rag.ingestion.processing import normalize_pdf_text

    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise ReadFileError("读取 PDF 需要安装 pypdf（pip install pypdf）。") from exc

    try:
        reader = PdfReader(str(path))
        total = len(reader.pages)
        selected = _parse_page_spec(pages, total)
        sections: list[str] = []
        for page_number in selected:
            extracted = normalize_pdf_text(reader.pages[page_number - 1].extract_text() or "")
            sections.append(
                f"<!-- page:{page_number} -->\n\n{extracted or '(本页没有可提取的文本)'}"
            )
    except ReadFileError:
        raise
    except Exception as exc:
        raise ReadFileError(f"解析 PDF 失败：{exc}") from exc

    start, end = selected[0], selected[-1]
    body = "\n\n".join(sections)
    budget = MAX_CHARS - 160  # 留给 footer 的空间
    if len(body) > budget:
        body = body[:budget] + "\n\n…(本页内容超长已截断；请缩小 pages 范围继续读取)"
    footer = (
        f"(Showing pages {start}-{end} of {total}. Use pages={end + 1}- to continue.)"
        if end < total
        else f"(End of document — {total} pages total)"
    )
    return body + "\n\n" + footer, {
        "start": start,
        "end": end,
        "total": total,
        "pages": selected,
    }


# --- Office 文档 --------------------------------------------------------


def _docx_text(path: Path) -> str:
    try:
        from docx import Document
    except ModuleNotFoundError as exc:
        raise ReadFileError(
            "读取 .docx 需要安装 python-docx（pip install python-docx）。"
        ) from exc

    document = Document(str(path))
    parts = [
        paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()
    ]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append("\t".join(cells))
    return "\n".join(parts)


def _xlsx_text(path: Path) -> str:
    try:
        from openpyxl import load_workbook
    except ModuleNotFoundError as exc:
        raise ReadFileError(
            "读取 .xlsx 需要安装 openpyxl（pip install openpyxl）。"
        ) from exc

    workbook = load_workbook(filename=str(path), read_only=True, data_only=True)
    lines: list[str] = []
    try:
        for sheet in workbook.worksheets:
            lines.append(f"### {sheet.title}")
            for row in sheet.iter_rows(values_only=True):
                cells = ["" if value is None else str(value) for value in row]
                if any(cell.strip() for cell in cells):
                    lines.append("\t".join(cells))
                if len(lines) >= MAX_OFFICE_LINES:
                    lines.append("…(表格内容过长，已截断)")
                    return "\n".join(lines)
    finally:
        workbook.close()
    return "\n".join(lines)


def _pptx_text(path: Path) -> str:
    try:
        from pptx import Presentation
    except ModuleNotFoundError as exc:
        raise ReadFileError(
            "读取 .pptx 需要安装 python-pptx（pip install python-pptx）。"
        ) from exc

    presentation = Presentation(str(path))
    lines: list[str] = []
    for index, slide in enumerate(presentation.slides, start=1):
        lines.append(f"### Slide {index}")
        for shape in slide.shapes:
            text = getattr(shape, "text", "")
            if text and text.strip():
                lines.extend(text.splitlines())
        if len(lines) >= MAX_OFFICE_LINES:
            lines.append("…(幻灯片内容过长，已截断)")
            break
    return "\n".join(lines)


def _read_office(
    path: Path,
    *,
    offset: int,
    limit: int,
) -> tuple[str, dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        text = _docx_text(path)
    elif suffix == ".xlsx":
        text = _xlsx_text(path)
    else:
        text = _pptx_text(path)
    content, meta = _format_lines(text.splitlines(), offset=offset, limit=limit)
    meta["format"] = suffix.lstrip(".")
    return _clip(content), meta


# --- 工具 ---------------------------------------------------------------


class ReadFileTool(Tool[ReadFileInput]):
    """读取单个文件的内容，供模型查看具体文件而不是整库检索。"""

    name = "read_file"
    description = (
        "按路径读取单个文件的内容：文本按行编号返回，PDF 按页返回，"
        "也支持 .docx/.xlsx/.pptx 文档；可用 offset/limit 或 pages 分段读取。"
        "路径必须在工作区内。当需要查看具体文件（README、日志、上传目录中的资料等）时调用。"
    )
    input_model = ReadFileInput
    read_only = True
    risk_level = "low"
    tags = ("filesystem", "read")
    intent = "file_read"

    def execute(self, ctx: ToolContext, args: ReadFileInput) -> ToolResult:
        path = _resolve_read_path(args.path)

        if _is_blocked_device(path):
            raise ReadFileError(
                f"拒绝读取 {args.path}：这是可能挂起或产生无限输出的设备路径。"
            )
        if not path.exists():
            raise ReadFileError(f"文件不存在：{args.path}", details={"path": str(path)})
        if not path.is_file():
            raise ReadFileError(f"不是文件：{args.path}", details={"path": str(path)})

        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ReadFileError(f"无法读取文件信息 {args.path}：{exc}") from exc
        if size > MAX_FILE_BYTES:
            raise ReadFileError(
                f"文件 {args.path} 有 {size} 字节，"
                f"超过 {MAX_FILE_BYTES // (1024 * 1024)} MB 上限。"
            )

        suffix = path.suffix.lower()
        limit = args.limit or DEFAULT_LIMIT
        if suffix == ".pdf":
            kind = "pdf"
            content, meta = _read_pdf(path, args.pages)
        elif suffix in OFFICE_SUFFIXES:
            kind = "office"
            if args.pages is not None:
                raise ReadFileError(
                    f"pages 参数只对 PDF 生效；{suffix} 文档请使用 offset/limit。"
                )
            content, meta = _read_office(path, offset=args.offset, limit=limit)
        else:
            if args.pages is not None:
                raise ReadFileError(
                    "pages 参数只对 PDF 生效；读取文本请使用 offset/limit。"
                )
            kind, content, meta = _read_plain(path, offset=args.offset, limit=limit)

        meta = {"path": str(path), "kind": kind, "bytes": size, **meta}

        return ToolResult(
            tool_name=self.name,
            summary=self._summarize(args, kind, meta),
            content=content,
            evidence_items=[],
            metadata=meta,
        )

    @staticmethod
    def _summarize(args: ReadFileInput, kind: str, meta: dict[str, object]) -> str:
        name = Path(args.path).name
        if kind == "image":
            return f"{name} 是图片文件（{meta.get('mime', 'image')}）。"
        if kind == "pdf":
            return (
                f"读取 PDF {name}：第 {meta['start']}-{meta['end']} 页"
                f"（共 {meta['total']} 页）。"
            )
        total = int(meta.get("total", 0) or 0)
        start = int(meta.get("start", 0) or 0)
        if total == 0:
            return f"{name} 是空文件。"
        if start == 0:
            return f"读取 {name}：offset={args.offset} 超过文件总行数 {total}。"
        return f"读取 {name}：第 {start}-{meta['end']} 行（共 {total} 行）。"
