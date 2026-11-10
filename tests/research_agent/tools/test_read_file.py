"""Regression tests for the read_file tool's path and range handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.research_agent.config import settings
from backend.research_agent.runtime.bootstrap import build_tool_registry
from backend.research_agent.tools.read_file.tool import (
    ReadFileError,
    ReadFileInput,
    ReadFileTool,
)


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "workspace_dir", tmp_path)
    monkeypatch.setattr(settings, "restrict_to_workspace", True)
    monkeypatch.setattr(settings, "resumable_upload_local_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "read_file_extra_roots", [])
    return tmp_path


def _read(**kwargs: object):
    return ReadFileTool().execute(None, ReadFileInput(**kwargs))  # type: ignore[arg-type]


def test_registry_exposes_read_file_tool() -> None:
    tool = build_tool_registry().get("read_file")

    assert tool.read_only is True
    assert "path" in tool.input_schema()["properties"]


def test_reads_whole_text_file_with_line_numbers(workspace: Path) -> None:
    (workspace / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    result = _read(path="notes.txt")

    assert "alpha" in result.content and "beta" in result.content
    assert result.metadata["total"] == 3
    assert "(End of file — 3 lines total)" in result.content


def test_offset_and_limit_window(workspace: Path) -> None:
    (workspace / "notes.txt").write_text("a\nb\nc\nd\n", encoding="utf-8")

    result = _read(path="notes.txt", offset=2, limit=2)

    assert "a\n" not in result.content
    assert result.metadata["start"] == 2
    assert result.metadata["end"] == 3
    assert "Use offset=4 to continue." in result.content


def test_gb18030_fallback_matches_upload_decoding(workspace: Path) -> None:
    (workspace / "gbk.txt").write_text("中文测试\n第二行\n", encoding="gb18030")

    result = _read(path="gbk.txt")

    assert "中文测试" in result.content
    assert result.metadata["encoding"] == "gb18030"


def test_binary_content_is_rejected(workspace: Path) -> None:
    (workspace / "blob.bin").write_bytes(b"\x00\x01\x02payload")

    with pytest.raises(ReadFileError):
        _read(path="blob.bin")


def test_paths_outside_workspace_are_rejected(workspace: Path) -> None:
    (workspace / "notes.txt").write_text("inside\n", encoding="utf-8")

    with pytest.raises(ReadFileError) as excinfo:
        _read(path="../escape.txt")

    assert "不在允许的工作区内" in excinfo.value.message


def test_pages_parameter_only_applies_to_pdf(workspace: Path) -> None:
    (workspace / "notes.txt").write_text("inside\n", encoding="utf-8")

    with pytest.raises(ReadFileError):
        _read(path="notes.txt", pages="1-2")


def test_pdf_without_extractable_text_reports_placeholder(workspace: Path) -> None:
    pypdf = pytest.importorskip("pypdf")

    writer = pypdf.PdfWriter()
    for _ in range(2):
        writer.add_blank_page(width=200, height=200)
    with open(workspace / "blank.pdf", "wb") as handle:
        writer.write(handle)

    result = _read(path="blank.pdf")

    assert result.metadata["total"] == 2
    assert "<!-- page:1 -->" in result.content
    assert "本页没有可提取的文本" in result.content
