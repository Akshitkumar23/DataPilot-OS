"""
Unit & Live-Qwen Tests for Antigravity-Style Copilot Tools & ReAct Agent
=========================================================================
"""

from __future__ import annotations

import pandas as pd
import pytest

from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.copilot_tools import CopilotToolCatalog, CopilotToolContext
from backend.intelligence.ollama_service import ollama_service


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": [1, 2, 3, 4, 5, 6],
        "segment": ["pro", "pro", "free", "free", "pro", "free"],
        "spend": [120.0, 150.0, 20.0, None, 200.0, 35.0],
        "churned": [0, 0, 1, 1, 0, 1],
    })


def test_copilot_tool_catalog_sql_and_plan_gating():
    catalog = CopilotToolCatalog()
    df = _sample_df()

    # 1. Plan mode allows read-only profiling and SELECT SQL
    ctx_plan = CopilotToolContext(mode="plan", dataset_id="ds_test", df=df.copy(), dataset_name="sample.csv")
    prof = catalog.execute("profile_dataset", {}, ctx_plan)
    assert prof["ok"] is True
    assert prof["observation"]["row_count"] == 6

    sql_ok = catalog.execute("query_sql", {"query": "SELECT segment, COUNT(*) AS n FROM active_dataset GROUP BY segment ORDER BY segment"}, ctx_plan)
    assert sql_ok["ok"] is True
    assert sql_ok["observation"]["row_count"] == 2
    assert len(ctx_plan.artifacts) == 1

    # 2. SQL read-only security gate rejects mutating SQL
    sql_bad = catalog.execute("query_sql", {"query": "DROP TABLE active_dataset"}, ctx_plan)
    assert sql_bad["ok"] is False
    assert sql_bad["error_code"] == "SQL_READ_ONLY_VIOLATION"

    # 3. Plan mode gates mutating tools (clean_nulls)
    gated = catalog.execute("clean_nulls", {"method": "impute_median", "columns": ["spend"]}, ctx_plan)
    assert gated["ok"] is False
    assert gated["gated_in_plan"] is True
    assert gated["requires_approval"] is True

    # 4. Act mode executes clean_nulls genuinely
    ctx_act = CopilotToolContext(mode="act", dataset_id="ds_test", df=df.copy(), dataset_name="sample.csv")
    cleaned = catalog.execute("clean_nulls", {"method": "impute_median", "columns": ["spend"]}, ctx_act)
    assert cleaned["ok"] is True


def test_copilot_react_agent_multi_turn_loop(monkeypatch):
    catalog = CopilotToolCatalog()
    agent = CopilotReActAgent(catalog=catalog)
    df = _sample_df()
    ctx = CopilotToolContext(mode="act", dataset_id="ds_test", df=df, dataset_name="sample.csv")

    turn_counter = {"n": 0}

    def fake_stream(request):
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            yield {
                "type": "message",
                "content": "",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "query_sql",
                                "arguments": {"query": "SELECT COUNT(*) AS cnt FROM active_dataset WHERE churned = 1"},
                            },
                        }
                    ],
                },
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }
        else:
            # Verify the tool observation was injected into messages
            tool_msgs = [m for m in (request.messages or []) if m.get("role") == "tool"]
            assert len(tool_msgs) == 1
            assert '"cnt": 3' in tool_msgs[0]["content"] or '"cnt":3' in tool_msgs[0]["content"]
            yield {"type": "token", "text": "There are 3 churned users in the dataset."}
            yield {
                "type": "message",
                "content": "There are 3 churned users in the dataset.",
                "message": {"role": "assistant", "content": "There are 3 churned users in the dataset."},
                "metrics": {"model_used": "qwen2.5:3b-instruct"},
            }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", fake_stream)
    res = agent.run("How many churned users are in the dataset?", ctx=ctx)

    assert res["decision"] == "execute"
    assert "3 churned users" in res["response"]
    assert len(res["tool_calls"]) == 1
    assert res["tool_calls"][0]["tool"] == "query_sql"
    assert res["tool_calls"][0]["ok"] is True
    assert len(res["artifacts"]) == 1


def test_copilot_react_agent_live_qwen_conversation():
    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        pytest.skip(f"Ollama not available locally: {readiness.error_message}")

    agent = CopilotReActAgent()
    ctx = CopilotToolContext(mode="plan", dataset_id=None, df=None)
    res = agent.run("Hi! Explain what Simpson's Paradox is in 2 short sentences.", ctx=ctx)

    assert res["decision"] in {"converse", "execute"}
    assert len(res["response"].strip()) > 20
    assert res["model_used"]


def test_chat_and_stream_endpoints_conversational_plan_and_act():
    import os
    from fastapi.testclient import TestClient
    from backend.main import app

    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        pytest.skip(f"Ollama not available locally: {readiness.error_message}")

    token = "test-copilot-token"
    old_token = os.environ.get("DATAPILOT_API_TOKEN")
    os.environ["DATAPILOT_API_TOKEN"] = token
    try:
        with TestClient(app) as client:
            headers = {"Authorization": f"Bearer {token}"}
            # 1. Conversational greeting in PLAN mode returns HTTP 200 (never 422 clarification!)
            r_plan = client.post("/api/chat", json={"query": "Hi there!", "mode": "plan"}, headers=headers)
            assert r_plan.status_code == 200, r_plan.text
            d_plan = r_plan.json()
            assert d_plan["status"] == "SUCCEEDED"
            assert d_plan["decision"] in {"converse", "execute"}
            assert len((d_plan.get("response") or "").strip()) > 5

            # 2. Conversational conceptual question in ACT mode returns HTTP 200
            r_act = client.post("/api/chat", json={"query": "What is A/B testing SRM in one sentence?", "mode": "act"}, headers=headers)
            assert r_act.status_code == 200, r_act.text
            d_act = r_act.json()
            assert d_act["status"] == "SUCCEEDED"
            assert len((d_act.get("response") or "").strip()) > 10

            # 3. SSE /api/chat/stream streams token and final events
            r_stream = client.post("/api/chat/stream", json={"query": "Say hello in 5 words.", "mode": "act"}, headers=headers)
            assert r_stream.status_code == 200, r_stream.text
            body = r_stream.text
            assert "event: final" in body
            assert "event: token" in body
    finally:
        if old_token is not None:
            os.environ["DATAPILOT_API_TOKEN"] = old_token
        else:
            os.environ.pop("DATAPILOT_API_TOKEN", None)
