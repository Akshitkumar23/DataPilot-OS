"""Unknown binaries get bounded honest metadata, never a lossy text fallback."""

from __future__ import annotations

import json
from pathlib import Path

from backend.agent.file_content import inspect_binary
from backend.core.display_bundle import build_display_bundle


def _serialized(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def test_binary_inspector_caps_preview_at_eight_kib_and_reports_truncation(tmp_path: Path):
    binary = tmp_path / "opaque.vendor"
    payload = (bytes(range(128, 256)) + b"VENDOR") * 200
    binary.write_bytes(payload)

    result = inspect_binary(str(binary))
    assert result["ok"] is True
    data = result.get("data") if isinstance(result.get("data"), dict) else result
    preview_bytes = data.get("preview_bytes") or data.get("bytes_read") or 0
    assert 0 < int(preview_bytes) <= 8 * 1024
    assert data.get("truncated") is True
    assert data.get("size_bytes") == len(payload)
    hex_preview = str(data.get("hex_preview") or data.get("hex") or "")
    assert hex_preview
    assert len(bytes.fromhex("".join(hex_preview.split()))) <= 8 * 1024


def test_binary_display_uses_bounded_descriptor_and_never_replacement_text(tmp_path: Path):
    binary = tmp_path / "payload.proprietary"
    binary.write_bytes((b"\x81\x82\x83\xfe\xff" * 3000) + b"END")
    inspected = inspect_binary(str(binary))

    bundle = build_display_bundle(
        {"binary_preview": inspected, "path": str(binary), "size_bytes": binary.stat().st_size},
        artifact_type="unknown_binary",
        title="Proprietary binary",
    )
    encoded = _serialized(bundle)
    assert bundle, "Unknown binary requires a first-class bounded descriptor card"
    assert "�" not in encoded and "\\ufffd" not in encoded.lower()
    assert len(encoded.encode("utf-8")) < 128 * 1024
    assert str(binary.stat().st_size) in encoded
    assert "hex" in encoded.lower() or "binary" in encoded.lower()


def test_arbitrary_bytes_in_structured_output_are_not_utf8_decoded_with_replacement():
    bundle = build_display_bundle(
        {"python_result": {"blob": b"\xff\xfe\x80not-text"}},
        artifact_type="python_result",
    )
    encoded = _serialized(bundle)
    assert "�" not in encoded and "\\ufffd" not in encoded.lower()
    assert "not-text" not in encoded, "Raw binary bytes must not be presented as decoded text"

