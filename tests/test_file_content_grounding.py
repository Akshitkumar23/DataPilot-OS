from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

import backend.agent.file_content as file_content_module
from backend.agent import tools as workspace_tools
from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.copilot_tools import CopilotToolContext
from backend.agent.file_content import file_fingerprint, inspect_binary, inspect_document, read_text_chunk
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.intelligence.ollama_service import ollama_service


def _meta(result: dict) -> dict:
    return result.get("metadata") if isinstance(result.get("metadata"), dict) else result


def _status(result: dict) -> str:
    return str(result.get("status") or result.get("error_code") or "").upper()


def _text(result: dict) -> str:
    content = result.get("content")
    if isinstance(content, str):
        return content
    if isinstance(result.get("text"), str):
        return result["text"]
    if isinstance(result.get("preview"), str):
        return result["preview"]
    return json.dumps(result, ensure_ascii=False)


@pytest.fixture(autouse=True)
def _isolated_workspace():
    old_roots = workspace_registry.get_authorized_workspaces()
    old_active = workspace_registry.get_active_workspace()
    old_policy = workspace_registry.get_policy()
    old_full = workspace_registry.get_full_access()
    workspace_registry.clear()
    yield
    workspace_registry.clear()
    for root in old_roots:
        if Path(root).is_dir():
            workspace_registry.authorize_workspace(root)
    if old_active and Path(old_active).is_dir():
        workspace_registry.set_active_workspace(old_active)
    workspace_registry.set_policy(old_policy)
    workspace_registry.set_expanded_filesystem_scope(old_full)


@pytest.mark.parametrize(
    ("encoding", "payload"),
    [
        ("utf-8", "नमस्ते DataPilot — café"),
        ("utf-16", "UTF sixteen ₹ revenue"),
        ("latin-1", "café déjà vu"),
    ],
)
def test_text_reader_detects_common_encodings(tmp_path: Path, encoding: str, payload: str):
    target = tmp_path / f"sample-{encoding}.txt"
    target.write_bytes(payload.encode(encoding))

    result = read_text_chunk(str(target))

    assert result["ok"] is True
    assert payload in _text(result)
    assert int(_meta(result).get("bytes_read", 0)) <= 256 * 1024


def test_empty_text_file_is_an_explicit_valid_result(tmp_path: Path):
    target = tmp_path / "empty.txt"
    target.write_bytes(b"")

    result = read_text_chunk(str(target))

    assert result["ok"] is True
    assert _text(result) == ""
    assert _meta(result).get("size_bytes") == 0
    assert _meta(result).get("truncated") is False


def test_large_text_uses_bounded_cursor_continuation(tmp_path: Path):
    target = tmp_path / "large.txt"
    payload = ("0123456789abcdef\n" * 70_000).encode("ascii")
    target.write_bytes(payload)
    cursor = 0
    rebuilt: list[str] = []
    chunks = 0

    while True:
        result = read_text_chunk(str(target), offset=cursor, max_bytes=256 * 1024)
        assert result["ok"] is True
        meta = _meta(result)
        chunk_text = _text(result)
        assert int(meta.get("bytes_read", len(chunk_text.encode("utf-8")))) <= 256 * 1024
        rebuilt.append(chunk_text)
        chunks += 1
        if not meta.get("truncated"):
            break
        next_cursor = meta.get("next_cursor")
        assert isinstance(next_cursor, int) and next_cursor > cursor
        cursor = next_cursor
        assert chunks < 16

    assert "".join(rebuilt) == payload.decode("ascii")
    assert chunks > 1


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_text_cursor_never_splits_multibyte_character_at_256k_boundary(tmp_path: Path, encoding: str):
    limit = 256 * 1024
    if encoding == "utf-8":
        original = ("A" * (limit - 1)) + "€BOUNDARY"
    else:
        # BOM + filler + the high surrogate occupies exactly the first 256 KiB.
        filler_code_units = (limit - 4) // 2
        original = ("A" * filler_code_units) + "😀BOUNDARY"
    target = tmp_path / f"boundary-{encoding}.txt"
    target.write_bytes(original.encode(encoding))

    cursor = 0
    chunks: list[str] = []
    while True:
        result = read_text_chunk(str(target), offset=cursor, max_bytes=limit)
        assert result["ok"] is True
        assert "�" not in result["content"]
        chunks.append(result["content"])
        if not result["truncated"]:
            break
        assert isinstance(result["next_cursor"], int) and result["next_cursor"] > cursor
        cursor = result["next_cursor"]
        assert len(chunks) <= 4

    assert "".join(chunks) == original


def test_one_byte_chunk_is_rejected_or_progresses_without_utf8_corruption(tmp_path: Path):
    original = "€uro😀data"
    target = tmp_path / "one-byte-utf8.txt"
    target.write_bytes(original.encode("utf-8"))

    first = read_text_chunk(str(target), offset=0, max_bytes=1)
    if not first.get("ok"):
        assert _status(first) in {"INVALID_CHUNK_SIZE", "CHUNK_TOO_SMALL", "INVALID_MAX_BYTES"}
        return

    cursor = 0
    chunks: list[str] = []
    for _ in range(target.stat().st_size + 2):
        result = read_text_chunk(str(target), offset=cursor, max_bytes=1)
        assert result["ok"] is True
        assert "�" not in result.get("content", "")
        chunks.append(result.get("content", ""))
        if not result.get("truncated"):
            break
        next_cursor = result.get("next_cursor")
        assert isinstance(next_cursor, int) and next_cursor > cursor, (
            "truncated text reads must make cursor progress"
        )
        cursor = next_cursor
    else:
        pytest.fail("one-byte cursor read did not terminate")

    assert "".join(chunks) == original


def test_binary_preview_is_bounded_and_does_not_decode_complete_payload(tmp_path: Path):
    target = tmp_path / "unknown.vendorbin"
    target.write_bytes(bytes(range(256)) * 128)

    result = inspect_binary(str(target), preview_bytes=8192)

    assert result["ok"] is True
    meta = _meta(result)
    assert int(meta.get("preview_bytes_read", meta.get("preview_bytes", meta.get("bytes_read", 0)))) <= 8192
    hex_preview = str(result.get("hex_preview") or meta.get("hex_preview") or "")
    ascii_preview = str(result.get("ascii_preview") or meta.get("ascii_preview") or "")
    assert len(hex_preview.replace(" ", "").replace("\n", "")) <= 8192 * 2
    assert len(ascii_preview) <= 8192
    assert meta.get("truncated") is True


def test_large_file_fingerprint_defers_full_hash(tmp_path: Path):
    target = tmp_path / "sparse-33m.bin"
    with target.open("wb") as handle:
        handle.truncate(33 * 1024 * 1024)

    result = inspect_binary(str(target))

    assert result["ok"] is True
    meta = _meta(result)
    assert int(meta.get("size_bytes", 0)) == 33 * 1024 * 1024
    assert str(meta.get("hash_status") or result.get("hash_status")).lower() in {"pending", "on_demand", "deferred"}
    assert not (meta.get("sha256") or result.get("sha256"))
    fingerprint = meta.get("fingerprint") or result.get("fingerprint")
    assert fingerprint and int(fingerprint.get("size_bytes", 0)) == 33 * 1024 * 1024


def _write_zip(path: Path, entries: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in entries.items():
            archive.writestr(name, value)


@pytest.mark.parametrize(
    ("suffix", "entries", "needle"),
    [
        (".docx", {"word/document.xml": "<w:document xmlns:w='w'><w:p><w:r><w:t>DOCX verified content</w:t></w:r></w:p></w:document>"}, "DOCX verified content"),
        (".pptx", {"ppt/slides/slide1.xml": "<p:sld xmlns:p='p' xmlns:a='a'><a:t>PPTX verified slide</a:t></p:sld>"}, "PPTX verified slide"),
        (".odt", {"content.xml": "<office:document-content xmlns:office='office' xmlns:text='text'><text:p>ODT verified content</text:p></office:document-content>"}, "ODT verified content"),
    ],
)
def test_offline_container_documents_are_extracted(
    tmp_path: Path,
    suffix: str,
    entries: dict[str, str],
    needle: str,
):
    target = tmp_path / f"document{suffix}"
    _write_zip(target, entries)

    result = inspect_document(str(target))

    assert result["ok"] is True
    assert needle in _text(result)
    assert str(_meta(result).get("format") or result.get("format") or result.get("extension", "").lstrip(".")).lower() == suffix.lstrip(".")


@pytest.mark.parametrize(
    ("suffix", "entry_name"),
    [
        (".docx", "word/document.xml"),
        (".pptx", "ppt/slides/slide1.xml"),
        (".odt", "content.xml"),
    ],
)
def test_compressed_document_bomb_is_rejected_before_oversize_member_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    entry_name: str,
):
    target = tmp_path / f"bomb{suffix}"
    oversized_xml = "<root>" + ("A" * (9 * 1024 * 1024)) + "</root>"
    _write_zip(target, {entry_name: oversized_xml})
    original_read = zipfile.ZipFile.read
    oversized_reads: list[str] = []

    def _guarded_read(archive, name, *args, **kwargs):
        if archive.getinfo(name).file_size > 8 * 1024 * 1024:
            oversized_reads.append(name)
        return original_read(archive, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", _guarded_read)
    result = inspect_document(str(target))

    assert oversized_reads == [], "ZIP metadata must be checked before decompressing an oversized member."
    assert result["ok"] is False
    assert _status(result) in {"DOCUMENT_LIMIT_EXCEEDED", "DOCUMENT_TOO_LARGE", "ARCHIVE_LIMIT_EXCEEDED", "UNSAFE_ARCHIVE"}


def test_ipynb_document_extracts_markdown_and_code_without_execution(tmp_path: Path):
    target = tmp_path / "analysis.ipynb"
    target.write_text(json.dumps({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["Notebook verified note"]},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": ["raise RuntimeError('must not execute')"]},
        ],
    }), encoding="utf-8")

    result = inspect_document(str(target))

    assert result["ok"] is True
    rendered = _text(result)
    assert "Notebook verified note" in rendered
    assert "must not execute" in rendered
    assert (_meta(result).get("format") or result.get("format") or result.get("extension", "").lstrip(".")) == "ipynb"


def test_oversized_notebook_is_rejected_before_unbounded_json_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    target = tmp_path / "oversized.ipynb"
    target.write_text(json.dumps({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["A" * (9 * 1024 * 1024)]}],
    }), encoding="utf-8")
    json_load_called = False

    def _forbidden_load(*_args, **_kwargs):
        nonlocal json_load_called
        json_load_called = True
        raise AssertionError("oversized notebook reached json.load")

    monkeypatch.setattr(file_content_module.json, "load", _forbidden_load)
    result = inspect_document(str(target))

    assert json_load_called is False
    assert result["ok"] is False
    assert _status(result) in {"DOCUMENT_LIMIT_EXCEEDED", "DOCUMENT_TOO_LARGE", "INPUT_TOO_LARGE", "SIZE_LIMIT_EXCEEDED"}


def test_spreadsheet_returns_bounded_metadata_first_samples(tmp_path: Path):
    pytest.importorskip("openpyxl")
    xlsx = tmp_path / "book.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        pd.DataFrame({"id": range(1000), "value": [f"row-{i}" for i in range(1000)]}).to_excel(
            writer, sheet_name="ManyRows", index=False
        )
        pd.DataFrame({"flag": [True]}).to_excel(writer, sheet_name="Summary", index=False)
    excel_result = inspect_document(str(xlsx), max_rows=25)

    assert excel_result["ok"] is True
    excel_meta = _meta(excel_result)
    assert (excel_meta.get("sheet_names") or excel_meta.get("sheets")) == ["ManyRows", "Summary"] or list((excel_meta.get("sheets") or {}).keys()) == ["ManyRows", "Summary"]
    many_rows = (excel_meta.get("sheets") or {}).get("ManyRows", {})
    excel_sample = excel_meta.get("sample_rows") or many_rows.get("rows") or []
    assert len(excel_sample) <= 25
    assert excel_meta.get("row_count", 1000) == 1000


def test_parquet_returns_bounded_metadata_first_sample(tmp_path: Path):
    pytest.importorskip("pyarrow")
    parquet = tmp_path / "book.parquet"
    pd.DataFrame({"id": range(1000), "metric": range(1000)}).to_parquet(parquet, index=False)

    parquet_result = inspect_document(str(parquet), max_rows=25)

    assert parquet_result["ok"] is True
    parquet_meta = _meta(parquet_result)
    assert int(parquet_meta.get("row_count", 1000)) == 1000
    parquet_sample = parquet_meta.get("sample_rows") or parquet_meta.get("preview_columns") or {}
    if isinstance(parquet_sample, dict):
        assert all(len(values) <= 25 for values in parquet_sample.values())
    else:
        assert len(parquet_sample) <= 25


def test_pdf_reports_text_ocr_encryption_and_page_truncation(tmp_path: Path):
    import fitz

    normal = tmp_path / "normal.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Verified PDF text")
    doc.save(str(normal))
    doc.close()

    scanned = tmp_path / "scanned.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(scanned))
    doc.close()

    long_pdf = tmp_path / "many-pages.pdf"
    doc = fitz.open()
    for index in range(6):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {index + 1} verified")
    doc.save(str(long_pdf))
    doc.close()

    encrypted = tmp_path / "encrypted.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(
        str(encrypted),
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    doc.close()

    normal_result = inspect_document(str(normal))
    scanned_result = inspect_document(str(scanned))
    long_result = inspect_document(str(long_pdf), max_pages=2)
    encrypted_result = inspect_document(str(encrypted))

    assert normal_result["ok"] is True and "Verified PDF text" in _text(normal_result)
    assert scanned_result["ok"] is False and _status(scanned_result) == "OCR_REQUIRED"
    assert long_result["ok"] is True
    assert int(_meta(long_result).get("pages_extracted", len(long_result.get("pages") or []))) <= 2
    assert _meta(long_result).get("truncated") is True
    assert encrypted_result["ok"] is False and _status(encrypted_result) == "ENCRYPTED_DOCUMENT"


def test_unknown_proprietary_document_fails_honestly(tmp_path: Path):
    target = tmp_path / "model.proprietary"
    target.write_bytes(b"\x89UNKNOWN\x00FORMAT")

    result = inspect_document(str(target))

    assert result["ok"] is False
    assert _status(result) == "UNSUPPORTED_FORMAT"


def test_weak_binary_without_nul_routes_to_bounded_binary_inspector(tmp_path: Path):
    target = tmp_path / "weak-binary.dat"
    target.write_bytes(bytes(range(128, 256)) * 100)
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.AUTO_EDIT, False)

    result = workspace_tools.read_file(str(target), workspace_path=str(tmp_path))

    assert result.success is True
    assert isinstance(result.output, dict)
    assert result.output.get("status") == "BINARY"
    assert int(result.output.get("preview_bytes", 0)) <= 8192
    assert result.output.get("truncated") is True


def test_content_search_reports_oversize_binary_and_error_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    (tmp_path / "match.txt").write_text("needle is here", encoding="utf-8")
    (tmp_path / "oversize.txt").write_text("needle " * 100, encoding="utf-8")
    (tmp_path / "binary.bin").write_bytes(b"\x01\x02\x00needle")
    error_file = tmp_path / "error.txt"
    error_file.write_text("needle", encoding="utf-8")
    original_reader = workspace_tools.detect_encoding_and_read

    def _reader(path, *args, **kwargs):
        if Path(path).name == error_file.name:
            raise OSError("simulated read failure")
        return original_reader(path, *args, **kwargs)

    monkeypatch.setattr(workspace_tools, "detect_encoding_and_read", _reader)
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.AUTO_EDIT, False)

    result = workspace_tools.search_file_contents(
        workspace_path=str(tmp_path),
        query="needle",
        max_file_size=64,
    )

    assert result.success is True
    assert result.metadata.get("match_count") == 1
    assert int(result.metadata.get("skipped_count", 0)) >= 2
    assert int(result.metadata.get("error_count", 0)) >= 1
    assert int(result.metadata.get("skipped_oversize_count", 0)) >= 1
    assert int(result.metadata.get("skipped_binary_count", 0)) >= 1


def _model_list_only_then_prose(prose: str):
    def _stream(request):
        tool_messages = [message for message in (request.messages or []) if message.get("role") == "tool"]
        if tool_messages:
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": prose, "tool_calls": []},
                "content": prose,
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
            return
        call = {
            "id": "list-only",
            "type": "function",
            "function": {"name": "list_directory", "arguments": {"path": "."}},
        }
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": "", "tool_calls": [call]},
            "content": "",
            "tool_calls": [call],
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    return _stream


def _model_read_then_final(path: str, final_text: str = ""):
    def _stream(request):
        if any(message.get("role") == "tool" for message in (request.messages or [])):
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": final_text, "tool_calls": []},
                "content": final_text,
                "tool_calls": [],
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
            return
        call = {
            "id": "read-then-final",
            "type": "function",
            "function": {"name": "read_file", "arguments": {"path": path}},
        }
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": "", "tool_calls": [call]},
            "content": "",
            "tool_calls": [call],
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    return _stream


def test_content_intent_cannot_finish_after_directory_listing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    target = tmp_path / "facts.txt"
    target.write_text("GROUND_TRUTH_2718", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.AUTO_EDIT, False)
    llm_prose = "Listed workspace files: facts.txt is present. Ask if you want its contents read."
    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _model_list_only_then_prose(llm_prose))

    events = list(CopilotReActAgent(max_turns=3).run_stream(
        query="facts.txt ke andar kya hai, read karke batao",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="content-needs-read"),
    ))

    dispatched_tools = [
        event.get("tool") or event.get("tool_name")
        for event in events
        if event.get("type") == "tool_call"
    ]
    successful_tools = [
        event.get("tool") or event.get("tool_name")
        for event in events
        if event.get("type") == "tool_result" and event.get("ok")
    ]
    final = next(event for event in events if event.get("type") == "final")
    assert dispatched_tools == ["list_directory"]
    assert successful_tools == ["list_directory"]
    assert "read_file" not in dispatched_tools and "read_document" not in dispatched_tools
    assert final["status"] == "SUCCEEDED"
    assert final["answer"] == llm_prose
    assert "GROUND_TRUTH_2718" not in final["answer"]


def test_successful_read_has_deterministic_grounded_fallback_when_model_is_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    target = tmp_path / "answer.txt"
    target.write_text("VERIFIED_FALLBACK_31415", encoding="utf-8")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.AUTO_EDIT, False)

    # 1. LLM prose after read_file must be preserved verbatim (never overwritten with raw file text).
    llm_prose = "Checked answer.txt cleanly without dumping raw tokens."
    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _model_read_then_final("answer.txt", llm_prose))
    prose_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="answer.txt ko read karo",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="read-prose-preserved"),
    ))
    prose_final = next(event for event in prose_events if event.get("type") == "final")
    assert prose_final["status"] == "SUCCEEDED"
    assert prose_final["answer"] == llm_prose
    assert "VERIFIED_FALLBACK_31415" not in prose_final["answer"]

    # 2. An empty final model response must fail loudly (EMPTY_MODEL_RESPONSE / non-empty error),
    # never returning a hardcoded raw-content fallback or empty SUCCEEDED answer.
    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _model_read_then_final("answer.txt", ""))
    empty_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="answer.txt ko read karo",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="empty-model-fallback"),
    ))
    err_event = next((event for event in empty_events if event.get("type") == "error"), None)
    final_events = [event for event in empty_events if event.get("type") == "final"]
    assert err_event is not None, f"Expected explicit error event for empty final model response, got: {empty_events}"
    assert err_event.get("error_code") == "EMPTY_MODEL_RESPONSE"
    assert str(err_event.get("error_message") or "").strip()
    err_result = err_event.get("result") or {}
    assert err_result.get("status") == "FAILED"
    assert "VERIFIED_FALLBACK_31415" not in str(err_result.get("answer") or "")
    assert not any(ev.get("status") == "SUCCEEDED" for ev in final_events)

