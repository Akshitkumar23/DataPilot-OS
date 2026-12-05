from __future__ import annotations

import os
from collections import namedtuple
from types import SimpleNamespace

import pytest

from backend.ds_engine.streaming_engine import (
    MemoryGuard,
    StreamingEngine,
    StreamingResourceError,
    SystemMemoryInfo,
)
from backend.core.source_execution_planner import SourceExecutionPlanner


MIB = 1024 * 1024


def _memory(available: int) -> SystemMemoryInfo:
    return SystemMemoryInfo(
        total_bytes=2 * 1024 * MIB,
        available_bytes=available,
        used_bytes=(2 * 1024 * MIB) - available,
        percent_used=50.0,
        pressure_detected=False,
    )


def test_memory_limit_is_capped_by_available_minus_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(MemoryGuard, "get_memory_status", lambda self: _memory(512 * MIB))
    engine = StreamingEngine(
        temp_directory=str(tmp_path),
        memory_limit="1GiB",
        memory_reserve_bytes=128 * MIB,
        spill_quota="128MiB",
        thread_count=2,
    )
    try:
        telemetry = engine.resource_telemetry()
        assert telemetry["memory_limit_bytes"] == 384 * MIB
        assert telemetry["memory_limit_bytes"] <= telemetry["available_memory_bytes"] - telemetry["memory_reserve_bytes"]
        assert telemetry["spill_quota_bytes"] == 128 * MIB
        assert telemetry["thread_count"] == 2
    finally:
        engine.close()


def test_spill_directory_is_isolated_and_removed_on_close(tmp_path, monkeypatch):
    monkeypatch.setattr(MemoryGuard, "get_memory_status", lambda self: _memory(1024 * MIB))
    first = StreamingEngine(temp_directory=str(tmp_path), memory_reserve_bytes=128 * MIB)
    second = StreamingEngine(temp_directory=str(tmp_path), memory_reserve_bytes=128 * MIB)
    first_path = first.temp_directory
    second_path = second.temp_directory
    assert first_path != second_path
    assert os.path.isdir(first_path)
    assert os.path.isdir(second_path)
    first.close()
    second.close()
    assert not os.path.exists(first_path)
    assert not os.path.exists(second_path)


def test_low_spill_disk_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setattr(MemoryGuard, "get_memory_status", lambda self: _memory(1024 * MIB))
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr("backend.ds_engine.streaming_engine.shutil.disk_usage", lambda path: usage(100 * MIB, 99 * MIB, 1 * MIB))
    with pytest.raises(StreamingResourceError, match="Insufficient spill disk"):
        StreamingEngine(temp_directory=str(tmp_path), spill_quota="128MiB", memory_reserve_bytes=128 * MIB)


def test_oom_error_is_actionable_and_does_not_weaken_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(MemoryGuard, "get_memory_status", lambda self: _memory(1024 * MIB))
    engine = StreamingEngine(temp_directory=str(tmp_path), memory_reserve_bytes=128 * MIB)
    try:
        error = engine._translate_query_error(RuntimeError("Out of Memory Error: memory limit reached"))
        assert "Reduce selected columns" in str(error)
        assert str(engine.memory_limit_bytes) in str(error)
    finally:
        engine.close()


def test_query_telemetry_records_real_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(MemoryGuard, "get_memory_status", lambda self: _memory(1024 * MIB))
    engine = StreamingEngine(temp_directory=str(tmp_path), memory_reserve_bytes=128 * MIB)
    try:
        assert engine._execute("SELECT ?::INTEGER + 1", [4]).fetchone()[0] == 5
        telemetry = engine.resource_telemetry()
        assert telemetry["completed_queries"] == 1
        assert telemetry["active_queries"] == 0
        assert telemetry["spilling_active"] is False
        assert telemetry["last_query_elapsed_ms"] >= 0
    finally:
        engine.close()


def test_cancel_is_fail_closed_before_query(tmp_path, monkeypatch):
    monkeypatch.setattr(MemoryGuard, "get_memory_status", lambda self: _memory(1024 * MIB))
    engine = StreamingEngine(temp_directory=str(tmp_path), memory_reserve_bytes=128 * MIB)
    try:
        engine.cancel()
        with pytest.raises(StreamingResourceError, match="cancelled"):
            engine._execute("SELECT 1")
    finally:
        engine.close()


def test_read_only_profile_uses_existing_unmutated_source(tmp_path):
    source = tmp_path / "large.csv"
    source.write_text("value\n1\n", encoding="utf-8")
    entry = SimpleNamespace(
        file_path=str(source),
        format="CSV",
        sheet_name=None,
        is_mutated=False,
        check_drift=lambda: False,
    )
    plan = SourceExecutionPlanner.plan_operation("profile", entry)
    assert plan.mode == "direct_file_scan"
    assert plan.pushdown_supported is True


def test_drifted_source_never_claims_direct_scan(tmp_path):
    source = tmp_path / "changed.parquet"
    source.write_bytes(b"PAR1")
    entry = SimpleNamespace(
        file_path=str(source),
        format="PARQUET",
        sheet_name=None,
        is_mutated=False,
        check_drift=lambda: True,
    )
    plan = SourceExecutionPlanner.plan_operation("aggregate", entry)
    assert plan.mode == "in_memory_dataframe"
    assert plan.pushdown_supported is False
