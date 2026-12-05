"""
DataPilot OS — UX Phase 2 Tests:
Context Catalog (@dataset, @column, @file, @sheet), PII-Safe Metadata,
Capability-Grounded Suggestions, and Pinned Reference Injection.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
import pandas as pd
from fastapi.testclient import TestClient

from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.intelligence.ollama_service import ollama_service
from backend.main import app


def test_context_catalog_metadata_no_sample_values_and_grounded_suggestions():
    os.environ["DATAPILOT_API_TOKEN"] = "ux-phase2-token"
    headers = {"Authorization": "Bearer ux-phase2-token"}

    ds_id = "ux_phase2_ds"
    secret_email = "secret_user_123@private.example"
    df = pd.DataFrame({
        "email": [secret_email, "other@private.example"],
        "monthly_revenue": [100.5, None],
        "region": ["North", "South"],
    })

    with TestClient(app) as client:
        dataset_registry.register(ds_id, DatasetEntry(
            dataset_id=ds_id,
            name="revenue_test.xlsx",
            file_path="revenue_test.xlsx",
            format="xlsx",
            row_count=2,
            column_count=3,
            knowledge_model={"columns": ["email", "monthly_revenue", "region"]},
            loaded_at=datetime.now(timezone.utc).isoformat(),
            file_hash="schema_v2_hash",
            sheet_name="Orders",
            available_sheets=["Orders", "Customers"],
        ))
        dataset_registry._dataframes_cache[ds_id] = df
        dataset_registry.set_active(ds_id)
        try:
            res = client.get(f"/api/copilot/context-catalog?dataset_id={ds_id}", headers=headers)
            assert res.status_code == 200
            body = res.json()

            # Zero sample values / PII leaked in catalog response
            assert secret_email not in res.text

            col_names = [c["display_name"] for c in body["columns"]]
            assert col_names == ["email", "monthly_revenue", "region"]
            rev_col = next(c for c in body["columns"] if c["display_name"] == "monthly_revenue")
            assert rev_col["type"] == "column_reference"
            assert rev_col["dataset_id"] == ds_id
            assert rev_col["schema_version"] == "schema_v2_hash"
            assert rev_col["nullable"] is True

            assert [s["sheet_name"] for s in body["sheets"]] == ["Orders", "Customers"]

            caps = {s["capability"] for s in body["suggestions"]}
            assert "eda_data" in caps
            assert "diagnose_missingness" in caps
        finally:
            dataset_registry.unregister(ds_id)


def test_pinned_context_references_injected_into_copilot_prompt(monkeypatch):
    os.environ["DATAPILOT_API_TOKEN"] = "ux-phase2-token"
    headers = {"Authorization": "Bearer ux-phase2-token"}

    captured_system = {"text": ""}

    def fake_stream(request):
        sys_msg = next((m["content"] for m in (request.messages or []) if m.get("role") == "system"), "")
        captured_system["text"] = sys_msg
        yield {"type": "token", "text": "Using monthly_revenue."}
        yield {
            "type": "message",
            "content": "Using monthly_revenue.",
            "message": {"role": "assistant", "content": "Using monthly_revenue."},
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)

    with TestClient(app) as client:
        res = client.post(
            "/api/chat/stream",
            json={
                "query": "Summarize @monthly_revenue",
                "mode": "act",
                "context_references": [
                    {
                        "type": "column_reference",
                        "dataset_id": "ds_123",
                        "schema_version": "h_abc",
                        "column_id": "monthly_revenue",
                        "display_name": "monthly_revenue",
                        "dtype": "float64",
                    }
                ],
            },
            headers=headers,
        )
        assert res.status_code == 200
        assert "USER-PINNED CONTEXT REFERENCES" in captured_system["text"]
        assert "monthly_revenue" in captured_system["text"]
        assert "h_abc" in captured_system["text"]
