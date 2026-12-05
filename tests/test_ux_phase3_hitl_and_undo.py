"""
DataPilot OS — UX Phase 3 Tests:
Bound HITL Approvals (plan_hash / edit invalidation / resign) & Versioned Dataset Undo/Redo.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
import pandas as pd
from fastapi.testclient import TestClient

from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.intelligence.ollama_service import ollama_service
from backend.persistence.provenance_store import provenance_store
from backend.main import app


def _parse_sse(raw: str):
    out = []
    for block in raw.strip().split("\n\n"):
        line = next((l for l in block.splitlines() if l.startswith("data: ")), None)
        if line:
            out.append(json.loads(line[6:]))
    return out


def test_hitl_bound_approval_edit_invalidation_and_versioned_undo_redo(monkeypatch):
    os.environ["DATAPILOT_API_TOKEN"] = "ux-phase3-token"
    headers = {"Authorization": "Bearer ux-phase3-token"}

    ds_id = "ux_phase3_ds"
    df_orig = pd.DataFrame({"val": [10.0, None, 30.0], "grp": ["a", "a", "b"]})

    def fake_plan_mutating(request):
        yield {
            "type": "message",
            "content": "I propose imputing missing values in val.",
            "message": {
                "role": "assistant",
                "content": "I propose imputing missing values in val.",
                "tool_calls": [{
                    "id": "m1",
                    "type": "function",
                    "function": {
                        "name": "clean_nulls",
                        "arguments": {"method": "impute_median", "columns": ["val"]},
                    },
                }],
            },
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    with TestClient(app) as client:
        dataset_registry.register(ds_id, DatasetEntry(
            dataset_id=ds_id,
            name="phase3_test.csv",
            file_path="phase3_test.csv",
            format="csv",
            row_count=3,
            column_count=2,
            knowledge_model={"columns": ["val", "grp"]},
            loaded_at=datetime.now(timezone.utc).isoformat(),
            file_hash="p3_hash",
        ))
        dataset_registry._dataframes_cache[ds_id] = df_orig.copy(deep=True)
        dataset_registry.set_active(ds_id)
        try:
            # 1. Plan mode proposes clean_nulls and emits bound approval_required
            monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_plan_mutating)
            r_plan = client.post(
                "/api/chat/stream",
                json={"query": "Clean missing values in val", "dataset_id": ds_id, "mode": "plan", "request_id": "run-p3-001"},
                headers=headers,
            )
            assert r_plan.status_code == 200
            ev_list = _parse_sse(r_plan.text)
            apr_ev = next(e for e in ev_list if (e.get("event_type") or e.get("type")) == "approval_required")
            apr_payload = apr_ev["payload"]
            assert apr_payload["approval_id"]
            assert apr_payload["plan_hash"]
            assert apr_payload["impact_preview"]["reversible"] is True
            assert apr_payload["impact_preview"]["expected_rows_affected"] == 3

            # 2. Tampering with arguments without re-signing must fail closed with 409 APPROVAL_HASH_MISMATCH
            tampered_calls = [{"tool": "clean_nulls", "arguments": {"method": "drop_missing", "columns": ["val"]}}]
            r_tamper = client.post(
                "/api/chat/stream",
                json={
                    "query": "Clean missing values in val",
                    "dataset_id": ds_id,
                    "mode": "act",
                    "plan_id": "run-p3-001",
                    "approval_id": apr_payload["approval_id"],
                    "approved_tool_calls": tampered_calls,
                },
                headers=headers,
            )
            assert r_tamper.status_code == 409
            assert r_tamper.json()["detail"]["code"] == "APPROVAL_HASH_MISMATCH"

            # 3. Re-sign edited args cleanly, then execute approved_tool_calls
            r_resign = client.post(
                "/api/runs/run-p3-001/resign-approval",
                json={"old_approval_id": apr_payload["approval_id"], "proposed_tool_calls": apr_payload["proposed_tool_calls"], "dataset_id": ds_id},
                headers=headers,
            )
            assert r_resign.status_code == 200
            fresh_apr = r_resign.json()

            monkeypatch.setattr(
                ollama_service,
                "chat_with_tools_stream",
                lambda req: iter([
                    {"type": "token", "text": "Imputed val with median."},
                    {"type": "message", "content": "Imputed val with median.", "message": {"role": "assistant", "content": "Imputed val with median."}},
                ]),
            )
            r_exec = client.post(
                "/api/chat/stream",
                json={
                    "query": "Clean missing values in val",
                    "dataset_id": ds_id,
                    "mode": "act",
                    "plan_id": "run-p3-001",
                    "approval_id": fresh_apr["approval_id"],
                    "approved_tool_calls": apr_payload["proposed_tool_calls"],
                },
                headers=headers,
            )
            assert r_exec.status_code == 200
            assert dataset_registry.get_dataframe(ds_id)["val"].isna().sum() == 0

            # 4. Version history shows v1 -> v2, Undo restores v1 (with null), Redo restores v2 (0 nulls)
            v_res = client.get(f"/api/datasets/{ds_id}/versions", headers=headers)
            assert v_res.status_code == 200
            v_data = v_res.json()
            assert v_data["active_version"] == "v2"
            assert v_data["can_undo"] is True
            assert v_data["can_redo"] is False

            u_res = client.post(f"/api/datasets/{ds_id}/undo", headers=headers)
            assert u_res.status_code == 200
            assert u_res.json()["active_version"] == "v1"
            assert u_res.json()["can_redo"] is True
            assert dataset_registry.get_dataframe(ds_id)["val"].isna().sum() == 1

            # Verify UNDO_TRANSITION recorded non-destructively in ProvenanceStore
            ops = [e.operation for e in provenance_store.get_events(dataset_id=ds_id)]
            assert "UNDO_TRANSITION" in ops

            r_res = client.post(f"/api/datasets/{ds_id}/redo", headers=headers)
            assert r_res.status_code == 200
            assert r_res.json()["active_version"] == "v2"
            assert dataset_registry.get_dataframe(ds_id)["val"].isna().sum() == 0
        finally:
            dataset_registry.unregister(ds_id)
