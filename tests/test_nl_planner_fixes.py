import os
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server import app
from backend.core.dataset_registry import dataset_registry

def test_nl_planner_dataset_queries():
    client = TestClient(app)
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    # 1. Connect dataset without source_type (test auto-detection and default)
    from backend.api.datasets import issue_source_authorization
    conn_payload = {
        "file_path": "sample_datasets/bank_marketing.csv",
        "source_authorization": issue_source_authorization("sample_datasets/bank_marketing.csv")["source_authorization"],
    }
    conn_res = client.post("/api/datasets/connect", json=conn_payload, headers=headers)
    assert conn_res.status_code == 200, f"Connect failed: {conn_res.status_code} - {conn_res.text}"
    conn_data = conn_res.json()
    dataset_id = conn_data.get("dataset_id") or conn_data.get("profile_summary", {}).get("dataset_id")
    assert dataset_id is not None, "dataset_id not found in connect response"

    test_queries = [
        "summarize this dataset",
        "show summary of age",
        "clean data",
        "what is this dataset about",
        "how many rows in this dataset"
    ]

    for q in test_queries:
        payload = {
            "query": q,
            "dataset_id": dataset_id,
            "context": {"dataset_name": "bank_marketing.csv", "dataset_id": dataset_id}
        }
        res = client.post("/api/chat", json=payload, headers=headers)
        assert res.status_code == 200, f"Query '{q}' returned status {res.status_code}: {res.text}"
        data = res.json()
        status = data.get("status", "").upper()
        assert status == "SUCCEEDED", f"Query '{q}' status was not SUCCEEDED: {status}"
        result = data.get("result")
        assert result is not None, f"Query '{q}' had empty result"
        answer = result.get("answer") or result.get("response") or result.get("summary")
        assert answer or result.get("type") or result.get("data"), f"Query '{q}' had no answer or data: {result}"
        print(f"PASS: '{q}' -> 200 OK | Status: {status}")

if __name__ == "__main__":
    test_nl_planner_dataset_queries()
    print("ALL TESTS PASSED SUCCESSFULLY!")
