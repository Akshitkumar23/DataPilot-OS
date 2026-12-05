"""
DataPilot OS — UX Phase 1 Integration Tests:
Versioned SSE Execution Events, Artifact Registry, Persistence/Reconnection, and Run Cancellation.
"""

from __future__ import annotations

import json
import os
import pandas as pd
from fastapi.testclient import TestClient

from backend.agent.copilot_agent import copilot_react_agent
from backend.core.run_events import run_execution_manager
from backend.intelligence.ollama_service import ollama_service
from backend.main import app


def _parse_sse_events(raw_text: str):
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        data_line = next((l for l in block.splitlines() if l.startswith("data: ")), None)
        if data_line:
            events.append(json.loads(data_line[6:]))
    return events


def test_ux_phase1_streaming_events_artifacts_and_reconnection(monkeypatch):
    os.environ["DATAPILOT_API_TOKEN"] = "ux-phase1-token"
    headers = {"Authorization": "Bearer ux-phase1-token"}

    # Deterministic multi-turn tool call producing a real SQL artifact via DuckDB
    turn = {"n": 0}

    def fake_stream(request):
        turn["n"] += 1
        if turn["n"] == 1:
            yield {
                "type": "message",
                "content": "",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "query_sql",
                            "arguments": {"query": "SELECT COUNT(*) AS n FROM active_dataset"},
                        },
                    }],
                },
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
        else:
            yield {"type": "token", "text": "The dataset has 3 rows."}
            yield {
                "type": "message",
                "content": "The dataset has 3 rows.",
                "message": {"role": "assistant", "content": "The dataset has 3 rows."},
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)

    with TestClient(app) as client:
        from backend.core.dataset_registry import DatasetEntry, dataset_registry
        from datetime import datetime, timezone
        ds_id = "ux_phase1_ds"
        df = pd.DataFrame({"x": [10, 20, 30]})
        dataset_registry.register(ds_id, DatasetEntry(
            dataset_id=ds_id,
            name="ux_test.csv",
            file_path="ux_test.csv",
            format="csv",
            row_count=3,
            column_count=1,
            knowledge_model={"columns": ["x"]},
            loaded_at=datetime.now(timezone.utc).isoformat(),
            file_hash="hash_ux_1",
        ))
        dataset_registry._dataframes_cache[ds_id] = df
        dataset_registry.set_active(ds_id)
        try:
            res = client.post(
                "/api/chat/stream",
                json={"query": "Count rows with SQL", "dataset_id": ds_id, "mode": "act", "request_id": "run-ux-001"},
                headers=headers,
            )
            assert res.status_code == 200
            events = _parse_sse_events(res.text)
            ev_types = [e.get("event_type") or e.get("type") for e in events]

            for expected in ("run_started", "plan_created", "step_started", "tool_call_started", "tool_call_completed", "artifact_created", "token", "run_completed", "final"):
                assert expected in ev_types, f"Missing {expected} in {ev_types}"

            # Verify versioned envelope fields & lightweight artifact_created (no raw table blob in SSE)
            art_evt = next(e for e in events if (e.get("event_type") or e.get("type")) == "artifact_created")
            assert art_evt["schema_version"] == "1.0"
            assert art_evt["run_id"] == "run-ux-001"
            assert art_evt["artifact_id"]
            assert "table" not in art_evt.get("payload", {})

            # Fetch full artifact content via GET /api/artifacts/{artifact_id}
            art_res = client.get(f"/api/artifacts/{art_evt['artifact_id']}", headers=headers)
            assert art_res.status_code == 200
            art_doc = art_res.json()
            assert art_doc["run_id"] == "run-ux-001"
            tbl = art_doc["content"]["table"]
            rows = tbl["rows"] if isinstance(tbl, dict) else tbl
            assert rows[0]["n"] == 3

            # Verify persisted event recovery via GET /api/runs/{run_id}/events
            rec_res = client.get("/api/runs/run-ux-001/events?after_seq=1", headers=headers)
            assert rec_res.status_code == 200
            rec_events = rec_res.json()["events"]
            assert len(rec_events) >= 2
        finally:
            dataset_registry.unregister(ds_id)


def test_ux_phase1_run_cancellation_stops_execution(monkeypatch):
    os.environ["DATAPILOT_API_TOKEN"] = "ux-phase1-token"
    headers = {"Authorization": "Bearer ux-phase1-token"}

    def slow_stream_that_cancels(request):
        run_execution_manager.request_cancel("run-cancel-001")
        yield {"type": "token", "text": "partial"}
        yield {
            "type": "message",
            "content": "partial",
            "message": {"role": "assistant", "content": "partial"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", slow_stream_that_cancels)

    with TestClient(app) as client:
        cancel_res = client.post("/api/runs/run-cancel-001/cancel", headers=headers)
        assert cancel_res.status_code == 200
        assert cancel_res.json()["status"] == "cancellation_requested"

        res = client.post(
            "/api/chat/stream",
            json={"query": "Hi!", "mode": "act", "request_id": "run-cancel-001"},
            headers=headers,
        )
        assert res.status_code == 200
        events = _parse_sse_events(res.text)
        ev_types = [e.get("event_type") or e.get("type") for e in events]
        assert "run_cancelled" in ev_types
        assert "run_completed" not in ev_types
