"""
DataPilot OS — UX Phase 4 Tests:
Dependency-Aware Dynamic Tool Selection, Structured History Folding,
Inspect Result Lineage, and PII-Redacted Feedback Capture.
"""

from __future__ import annotations

import os
from pathlib import Path
from fastapi.testclient import TestClient

from backend.agent.copilot_agent import _fold_structured_history
from backend.agent.copilot_tools import select_copilot_tools
from backend.core.run_events import run_execution_manager
from backend.main import app


def test_dependency_aware_tool_selection_includes_prereqs():
    specs = select_copilot_tools(
        query="Train an automl classification model",
        has_dataset=True,
        has_workspace=False,
        max_tools=6,
        extra_tools=["export_receipt"],
    )
    names = {s.name for s in specs}
    assert "train_automl" in names
    assert "profile_dataset" in names
    assert "diagnose_missingness" in names
    assert "export_receipt" in names


def test_structured_history_folding_preserves_working_memory():
    long_history = [
        {"role": "user", "content": f"Turn {i} question about revenue"}
        if i % 2 == 0
        else {"role": "assistant", "content": f"Turn {i} answer"}
        for i in range(10)
    ]
    folded = _fold_structured_history(
        objective="Check @monthly_revenue growth",
        exec_context={"dataset_id": "ds_1", "dataset_name": "sales.csv"},
        pinned_refs=[{"type": "column_reference", "column_id": "monthly_revenue", "display_name": "monthly_revenue"}],
        executed_tool_logs=[{"tool": "profile_dataset", "ok": True, "observation": {"summary": "100x5"}}],
        collected_artifacts=[{"title": "Profile Table", "type": "operator_result"}],
        history=long_history,
    )
    assert folded[0]["role"] == "system"
    assert "STRUCTURED WORKING MEMORY" in folded[0]["content"]
    assert "monthly_revenue" in folded[0]["content"]
    assert "sales.csv" in folded[0]["content"]
    # Last 4 turns preserved verbatim
    assert len(folded) == 5


def test_inspect_run_and_pii_redacted_feedback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "ux-phase4-token")
    monkeypatch.setenv("DATAPILOT_FEEDBACK_DIR", str(tmp_path / "fb"))
    headers = {"Authorization": "Bearer ux-phase4-token"}

    run_id = "run-ux-p4-001"
    run_execution_manager.start_run(run_id, query="Check token sk-secret1234567890abcdef", mode="act", dataset_id=None)
    run_execution_manager.emit_event(run_id, "run_started", status="running", payload={"query": "Check token sk-secret1234567890abcdef", "dataset_id": None})
    run_execution_manager.emit_event(run_id, "tool_call_completed", status="succeeded", step_id="step_1", tool_id="list_datasets", payload={"ok": True, "duration_ms": 12.5, "row_count": 0, "summary": "0 datasets"})
    run_execution_manager.emit_event(run_id, "run_completed", status="succeeded", payload={"model_used": "qwen2.5:3b-instruct"}, task_status="succeeded")

    with TestClient(app) as client:
        insp = client.get(f"/api/runs/{run_id}/inspect", headers=headers)
        assert insp.status_code == 200
        data = insp.json()
        assert data["run_id"] == run_id
        assert data["model_used"] == "qwen2.5:3b-instruct"
        assert data["tool_calls"][0]["tool"] == "list_datasets"
        assert data["tool_calls"][0]["duration_ms"] == 12.5

        fb = client.post(
            f"/api/runs/{run_id}/feedback",
            json={"rating": "up", "correction_note": "Great, secret sk-secret1234567890abcdef removed"},
            headers=headers,
        )
        assert fb.status_code == 200
        fb_rec = fb.json()
        assert fb_rec["rating"] == "up"
        assert "sk-secret1234567890abcdef" not in fb_rec["objective"]
        assert "sk-secret1234567890abcdef" not in fb_rec["correction_note"]
        assert (tmp_path / "fb" / "feedback.jsonl").exists()
