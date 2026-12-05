"""Bounded, offline file-content inspection shared by agent tools and artifacts."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import threading
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.etree import ElementTree


TEXT_CHUNK_BYTES = 256 * 1024
SYNC_HASH_MAX_BYTES = 32 * 1024 * 1024
BINARY_PREVIEW_BYTES = 8 * 1024
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
DOCUMENT_TEXT_MAX_CHARS = 64 * 1024
ZIP_MEMBER_MAX_BYTES = 8 * 1024 * 1024
ZIP_TOTAL_MAX_BYTES = 32 * 1024 * 1024
NOTEBOOK_MAX_BYTES = 8 * 1024 * 1024
_HASH_CACHE: "OrderedDict[str, str]" = OrderedDict()
_HASH_CACHE_LOCK = threading.Lock()
_HASH_CACHE_MAX = 128


class DocumentLimitError(ValueError):
    pass


def file_fingerprint(path: str) -> Dict[str, Any]:
    stat = os.stat(path)
    return {
        "kind": "path-size-mtime_ns",
        "value": f"{os.path.normcase(os.path.abspath(path))}|{stat.st_size}|{stat.st_mtime_ns}",
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _hash_status(path: str, size_bytes: int) -> Dict[str, Any]:
    if size_bytes > SYNC_HASH_MAX_BYTES:
        return {"sha256": None, "hash_status": "pending", "hash_reason": "file_exceeds_sync_hash_budget"}
    fingerprint = str(file_fingerprint(path)["value"])
    with _HASH_CACHE_LOCK:
        cached = _HASH_CACHE.get(fingerprint)
        if cached:
            _HASH_CACHE.move_to_end(fingerprint)
            return {"sha256": cached, "hash_status": "complete", "hash_cached": True}
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _HASH_CACHE_LOCK:
        _HASH_CACHE[fingerprint] = value
        _HASH_CACHE.move_to_end(fingerprint)
        while len(_HASH_CACHE) > _HASH_CACHE_MAX:
            _HASH_CACHE.popitem(last=False)
    return {"sha256": value, "hash_status": "complete", "hash_cached": False}


def _decode_text(raw: bytes) -> tuple[str, str]:
    encodings = ("utf-16", "utf-8-sig", "utf-8", "latin-1") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "utf-8", "latin-1")
    for encoding in encodings:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8-replace"


def _detect_file_encoding(path: str) -> tuple[str, int]:
    with open(path, "rb") as handle:
        sample = handle.read(4096)
    if sample.startswith(b"\xff\xfe"):
        return "utf-16-le", 2
    if sample.startswith(b"\xfe\xff"):
        return "utf-16-be", 2
    if sample.startswith(b"\xef\xbb\xbf"):
        return "utf-8", 3
    try:
        sample.decode("utf-8")
        return "utf-8", 0
    except UnicodeDecodeError:
        return "latin-1", 0


def _read_boundary_safe(path: str, requested_offset: int, limit: int) -> tuple[bytes, str, int, int]:
    encoding, bom_bytes = _detect_file_encoding(path)
    size = os.path.getsize(path)
    start = max(bom_bytes, min(requested_offset, size))
    if encoding.startswith("utf-16"):
        if (start - bom_bytes) % 2:
            start += 1
        read_limit = max(0, min(limit - (limit % 2), size - start))
        with open(path, "rb") as handle:
            handle.seek(start)
            raw = handle.read(read_limit)
        return raw, encoding, start, start + len(raw)

    with open(path, "rb") as handle:
        handle.seek(start)
        raw = handle.read(min(limit, size - start))
    if encoding == "utf-8":
        # An arbitrary caller cursor may land inside a UTF-8 continuation.
        while raw and (raw[0] & 0xC0) == 0x80:
            raw = raw[1:]
            start += 1
        while raw:
            try:
                raw.decode("utf-8")
                break
            except UnicodeDecodeError as exc:
                if exc.reason == "unexpected end of data" or exc.end >= len(raw):
                    raw = raw[:exc.start]
                    continue
                # Invalid UTF-8 in a file detected from a short prefix: fail
                # over honestly to single-byte decoding without data loss.
                encoding = "latin-1"
                break
    return raw, encoding, start, start + len(raw)


def read_text_chunk(path: str, offset: int = 0, max_bytes: int = TEXT_CHUNK_BYTES) -> Dict[str, Any]:
    clean_offset = max(0, int(offset or 0))
    requested_limit = int(max_bytes)
    # Four bytes can hold one complete UTF-8 scalar or one UTF-16 surrogate pair.
    clean_limit = max(4, min(requested_limit, TEXT_CHUNK_BYTES))
    size = os.path.getsize(path)
    raw, encoding, actual_offset, next_offset = _read_boundary_safe(path, clean_offset, clean_limit)
    content = raw.decode(encoding, errors="strict")
    truncated = next_offset < size
    result = {
        "ok": True,
        "status": "TEXT",
        "content": content,
        "encoding": encoding,
        "requested_offset": clean_offset,
        "offset": actual_offset,
        "bytes_read": len(raw),
        "requested_max_bytes": requested_limit,
        "effective_max_bytes": clean_limit,
        "size_bytes": size,
        "truncated": truncated,
        "next_cursor": next_offset if truncated else None,
        "fingerprint": file_fingerprint(path),
    }
    result.update(_hash_status(path, size))
    return result


def _signature_label(raw: bytes) -> Optional[str]:
    signatures = (
        (b"%PDF-", "application/pdf"),
        (b"PK\x03\x04", "application/zip"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"PAR1", "application/vnd.apache.parquet"),
        (b"SQLite format 3\x00", "application/vnd.sqlite3"),
        (b"MZ", "application/vnd.microsoft.portable-executable"),
    )
    return next((mime for signature, mime in signatures if raw.startswith(signature)), None)


def inspect_binary(path: str, preview_bytes: int = BINARY_PREVIEW_BYTES) -> Dict[str, Any]:
    limit = max(1, min(int(preview_bytes or BINARY_PREVIEW_BYTES), BINARY_PREVIEW_BYTES))
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        raw = handle.read(limit)
    extension = os.path.splitext(path)[1].lower()
    guessed = _signature_label(raw) or mimetypes.guess_type(path)[0] or "application/octet-stream"
    ascii_preview = "".join(chr(byte) if 32 <= byte < 127 else "." for byte in raw)
    result: Dict[str, Any] = {
        "ok": True,
        "status": "BINARY",
        "name": os.path.basename(path),
        "mime_type": guessed,
        "extension": extension,
        "size_bytes": size,
        "preview_bytes": len(raw),
        "hex_preview": raw.hex(" "),
        "ascii_preview": ascii_preview,
        "truncated": len(raw) < size,
        "fingerprint": file_fingerprint(path),
    }
    if extension in IMAGE_EXTENSIONS:
        try:
            from PIL import Image

            with Image.open(path) as img:
                result["image_metadata"] = {
                    "format": img.format,
                    "width": int(img.width),
                    "height": int(img.height),
                    "mode": img.mode,
                }
                if guessed == "application/octet-stream" and img.format in Image.MIME:
                    result["mime_type"] = Image.MIME[img.format]
        except Exception:
            pass
    result.update(_hash_status(path, size))
    return result


def _bounded_text(parts: List[str]) -> tuple[str, bool]:
    combined = "\n".join(part.strip() for part in parts if part and part.strip())
    return combined[:DOCUMENT_TEXT_MAX_CHARS], len(combined) > DOCUMENT_TEXT_MAX_CHARS


def _extract_zip_xml(path: str, extension: str) -> Dict[str, Any]:
    patterns = {
        ".docx": re.compile(r"^word/document\.xml$"),
        ".pptx": re.compile(r"^ppt/slides/slide\d+\.xml$"),
        ".odt": re.compile(r"^content\.xml$"),
    }
    matcher = patterns[extension]
    parts: List[str] = []
    with zipfile.ZipFile(path) as archive:
        infos = [info for info in archive.infolist() if matcher.match(info.filename)]
        infos.sort(key=lambda item: item.filename)
        total_uncompressed = 0
        for info in infos[:500]:
            if info.file_size > ZIP_MEMBER_MAX_BYTES or info.compress_size > ZIP_MEMBER_MAX_BYTES:
                raise DocumentLimitError("ZIP_MEMBER_TOO_LARGE")
            if info.compress_size > 0 and info.file_size / info.compress_size > 100:
                raise DocumentLimitError("ZIP_COMPRESSION_RATIO_EXCEEDED")
            total_uncompressed += info.file_size
            if total_uncompressed > ZIP_TOTAL_MAX_BYTES:
                raise DocumentLimitError("ZIP_TOTAL_SIZE_EXCEEDED")
            chunks: List[bytes] = []
            received = 0
            with archive.open(info, "r") as member:
                while True:
                    chunk = member.read(min(64 * 1024, ZIP_MEMBER_MAX_BYTES + 1 - received))
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > ZIP_MEMBER_MAX_BYTES:
                        raise DocumentLimitError("ZIP_MEMBER_TOO_LARGE")
                    chunks.append(chunk)
            raw = b"".join(chunks)
            root = ElementTree.fromstring(raw)
            parts.extend(text for text in root.itertext() if text and text.strip())
    text, truncated = _bounded_text(parts)
    return {"ok": bool(text), "status": "DOCUMENT" if text else "EMPTY_DOCUMENT", "content": text, "truncated": truncated}


def inspect_document(path: str, max_pages: int = 8, max_rows: int = 25) -> Dict[str, Any]:
    extension = Path(path).suffix.lower()
    size = os.path.getsize(path)
    base: Dict[str, Any] = {
        "ok": False,
        "path": path,
        "extension": extension,
        "size_bytes": size,
        "fingerprint": file_fingerprint(path),
    }
    base.update(_hash_status(path, size))
    try:
        if extension == ".pdf":
            import fitz

            pages: List[Dict[str, Any]] = []
            with fitz.open(path) as document:
                if bool(getattr(document, "needs_pass", False)):
                    return {**base, "status": "ENCRYPTED_DOCUMENT", "error_code": "ENCRYPTED_DOCUMENT", "error": "PDF requires a password."}
                total_pages = len(document)
                for index in range(min(total_pages, max(1, min(int(max_pages), 50)))):
                    text = (document[index].get_text("text") or "").strip()
                    if text:
                        pages.append({"page": index + 1, "text": text[:12000]})
            combined, text_truncated = _bounded_text([p["text"] for p in pages])
            if not combined and total_pages:
                return {**base, "status": "OCR_REQUIRED", "error_code": "OCR_REQUIRED", "error": "PDF contains no extractable text; OCR is required.", "total_pages": total_pages}
            return {**base, "ok": True, "status": "DOCUMENT", "format": "pdf", "content": combined, "pages": pages, "pages_extracted": len(pages), "total_pages": total_pages, "truncated": total_pages > max_pages or text_truncated}

        if extension in {".xlsx", ".xls"}:
            import pandas as pd

            book = pd.ExcelFile(path)
            previews: Dict[str, Any] = {}
            for sheet in book.sheet_names[:50]:
                frame = pd.read_excel(book, sheet_name=sheet, nrows=max(1, min(int(max_rows), 100)))
                previews[str(sheet)] = {"columns": [str(c) for c in frame.columns], "rows": frame.where(frame.notna(), None).to_dict(orient="records")}
            chosen_name = next(iter(previews), None)
            chosen = previews.get(chosen_name, {}) if chosen_name else {}
            row_count = None
            try:
                if extension == ".xlsx" and chosen_name is not None:
                    from openpyxl import load_workbook

                    workbook = load_workbook(path, read_only=True, data_only=True)
                    try:
                        worksheet = workbook[chosen_name]
                        row_count = max(0, int(worksheet.max_row or 1) - 1)
                    finally:
                        workbook.close()
                elif chosen_name is not None:
                    worksheet = book.book.sheet_by_name(chosen_name)
                    row_count = max(0, int(getattr(worksheet, "nrows", 1)) - 1)
            except Exception:
                row_count = None
            return {**base, "ok": True, "status": "DOCUMENT", "format": extension.lstrip("."), "sheet_names": list(book.sheet_names), "sheets": previews, "active_sheet": chosen_name, "columns": chosen.get("columns", []), "sample_rows": chosen.get("rows", []), "row_count": row_count, "truncated": len(book.sheet_names) > 50 or bool(row_count is not None and row_count > max_rows)}

        if extension == ".parquet":
            import pyarrow.parquet as parquet

            parquet_file = parquet.ParquetFile(path)
            batch = next(parquet_file.iter_batches(batch_size=max(1, min(int(max_rows), 100))), None)
            rows = batch.to_pydict() if batch is not None else {}
            sample_rows = [dict(zip(rows.keys(), values)) for values in zip(*rows.values())] if rows else []
            return {**base, "ok": True, "status": "DOCUMENT", "format": "parquet", "schema": str(parquet_file.schema_arrow), "num_row_groups": parquet_file.num_row_groups, "row_count": int(parquet_file.metadata.num_rows) if parquet_file.metadata else None, "columns": list(rows.keys()), "sample_rows": sample_rows, "preview_columns": rows, "truncated": bool(parquet_file.metadata and parquet_file.metadata.num_rows > max_rows)}

        if extension in {".docx", ".pptx", ".odt"}:
            return {**base, "format": extension.lstrip("."), **_extract_zip_xml(path, extension)}

        if extension == ".ipynb":
            if size > NOTEBOOK_MAX_BYTES:
                return {**base, "status": "DOCUMENT_LIMIT_EXCEEDED", "error_code": "DOCUMENT_LIMIT_EXCEEDED", "error": "Notebook exceeds the bounded parse budget."}
            with open(path, "rb") as handle:
                raw_notebook = handle.read(NOTEBOOK_MAX_BYTES + 1)
            if len(raw_notebook) > NOTEBOOK_MAX_BYTES:
                return {**base, "status": "DOCUMENT_LIMIT_EXCEEDED", "error_code": "DOCUMENT_LIMIT_EXCEEDED", "error": "Notebook exceeds the bounded parse budget."}
            notebook = json.loads(raw_notebook.decode("utf-8-sig"))
            parts: List[str] = []
            for cell in (notebook.get("cells") or [])[:500]:
                source = cell.get("source") if isinstance(cell, dict) else None
                parts.append("".join(source) if isinstance(source, list) else str(source or ""))
            text, truncated = _bounded_text(parts)
            return {**base, "ok": True, "status": "DOCUMENT", "format": "ipynb", "content": text, "cell_count": len(notebook.get("cells") or []), "truncated": truncated or len(notebook.get("cells") or []) > 500}

        if extension in {".txt", ".md", ".py", ".json", ".csv", ".log", ".yaml", ".yml", ".rtf"}:
            return {**base, **read_text_chunk(path)}

        return {**base, "status": "UNSUPPORTED_FORMAT", "error_code": "UNSUPPORTED_FORMAT", "error": f"No safe offline extractor is registered for '{extension or 'this format'}'.", "binary": inspect_binary(path)}
    except DocumentLimitError as exc:
        return {**base, "status": "DOCUMENT_LIMIT_EXCEEDED", "error_code": "DOCUMENT_LIMIT_EXCEEDED", "error": str(exc)}
    except (zipfile.BadZipFile, ElementTree.ParseError, json.JSONDecodeError) as exc:
        return {**base, "status": "MALFORMED_DOCUMENT", "error_code": "MALFORMED_DOCUMENT", "error": str(exc)}
    except Exception as exc:
        message = str(exc)
        lowered = message.lower()
        if "password" in lowered or "encrypt" in lowered:
            return {**base, "status": "ENCRYPTED_DOCUMENT", "error_code": "ENCRYPTED_DOCUMENT", "error": message}
        return {**base, "status": "DOCUMENT_READ_ERROR", "error_code": "DOCUMENT_READ_ERROR", "error": message}

