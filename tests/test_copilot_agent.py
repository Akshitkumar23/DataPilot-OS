"""
Comprehensive Verification & Adversarial Test Suite for DataPilot Copilot Agent + Qwen Tool Calling.
Covers:
1. Natural conversation & domain routing (CONVERSATIONAL vs AMBIGUOUS)
2. Multi-turn read-only tool chaining in both Plan & Act modes
3. SQL & argument self-correction bounded by RepairBudgetManager
4. Plan-mode approval gating on mutating tools + Act-mode ExecutionReceipt/Provenance
5. Qwen native tool_calls & split <tool_call> XML streaming tag suppression
6. Flat Qwen/Ollama schema generation (zero $defs/$ref/null-anyOf/root-oneOf)
7. Model selection sync between OllamaService and ModelGateway
8. Adversarial security checks (sensitive paths, SQL DROP, path traversal, target leakage, unknown tools)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import backend.agent.copilot_agent as copilot_agent_module
from backend.agent.coordinator import TaskDomain, UnifiedTaskCoordinator, UnifiedTaskEnvelope
from backend.agent.copilot_agent import CopilotReActAgent
from backend.agent.copilot_tools import (
    COPILOT_TOOL_CATALOG,
    CopilotToolContext,
    build_ollama_tool_schemas,
    get_active_copilot_tools,
    is_destructive_tool_call,
    is_mutating_tool_call,
    select_copilot_tools,
    trigger_pending_backend_restart,
    validate_and_execute_copilot_tool,
)
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.core.dataset_registry import DatasetEntry, dataset_registry
from backend.ds_engine.execution_receipt import receipt_repo, verify_receipt
from backend.intelligence.model_gateway import ProviderType, model_gateway
from backend.intelligence.ollama_service import (
    OllamaModel,
    OllamaReadinessStatus,
    OllamaRequest,
    OllamaService,
    ollama_service,
)
from modules.capability_registry import capability_registry


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5, 6],
        "region": ["North", "South", "North", "East", "South", "North"],
        "revenue": [100.0, 250.0, 150.0, 300.0, None, 200.0],
        "email": [
            "alice@example.com", "bob@example.com", "carol@example.com",
            "dave@example.com", "eve@example.com", "frank@example.com",
        ],
    })


def _register_temp_dataset(ds_id: str, df: pd.DataFrame, name: str = "sales_demo.csv") -> None:
    dataset_registry.register(
        ds_id,
        DatasetEntry(
            dataset_id=ds_id,
            name=name,
            file_path=f"/tmp/{name}",
            format="csv",
            row_count=len(df),
            column_count=len(df.columns),
            knowledge_model={},
            loaded_at="2026-01-01T00:00:00Z",
            file_hash="abc123",
        ),
    )
    dataset_registry.update_dataframe(ds_id, df)
    dataset_registry.set_active(ds_id)


# ---------------------------------------------------------------------------
# 1. Schema Flattening & Registry Completeness
# ---------------------------------------------------------------------------

def _assert_qwen_safe_schema(schema: Dict[str, Any], label: str) -> None:
    serialized = json.dumps(schema)
    assert '"$defs"' not in serialized, f"{label} retained $defs"
    assert '"$ref"' not in serialized, f"{label} retained $ref"
    assert '"oneOf"' not in schema, f"{label} has root oneOf"
    assert '{"type": "null"}' not in serialized, f"{label} retained nullable null branch"
    assert schema.get("type") == "object", f"{label} missing root type=object"


def test_ollama_flattened_schemas_have_no_refs_null_anyof_or_root_oneof():
    canonical_defs = capability_registry.get_ollama_tool_definitions()
    assert len(canonical_defs) >= 29
    names = {item["function"]["name"] for item in canonical_defs}
    assert {
        "query_sql",
        "survival_analysis",
        "ab_experiment",
        "simpson_paradox_check",
        "sessionize_events",
        "diagnose_missingness",
    } <= names

    for tool_def in canonical_defs:
        assert tool_def["type"] == "function"
        fn = tool_def["function"]
        _assert_qwen_safe_schema(fn["parameters"], f"canonical:{fn['name']}")

    copilot_defs = build_ollama_tool_schemas(list(COPILOT_TOOL_CATALOG.values()))
    assert len(copilot_defs) == len(COPILOT_TOOL_CATALOG)
    for tool_def in copilot_defs:
        fn = tool_def["function"]
        _assert_qwen_safe_schema(fn["parameters"], f"copilot:{fn['name']}")


def test_select_copilot_tools_caps_active_set_to_ten():
    selected = select_copilot_tools(
        "analyze revenue correlations, run SQL query, and check workspace files",
        has_dataset=True,
        has_workspace=True,
        max_tools=14,
    )
    assert len(selected) <= 14
    selected_names = {spec.name for spec in selected}
    assert {"profile_dataset", "query_sql", "read_file", "ws_edit_file"}.issubset(selected_names)
    selected_no_ds = select_copilot_tools(
        "hello",
        has_dataset=False,
        has_workspace=False,
        max_tools=14,
    )
    assert all(not spec.requires_dataset and not spec.requires_workspace for spec in selected_no_ds)


# ---------------------------------------------------------------------------
# 2. Qwen XML <tool_call> Parsing & Streaming Suppression + Model Sync
# ---------------------------------------------------------------------------

def test_qwen_xml_tool_call_extraction_and_streaming_suppression(monkeypatch):
    svc = OllamaService()
    msg = {
        "role": "assistant",
        "content": 'Let me check that.\n<tool_call>\n{"name": "query_sql", "arguments": {"query": "SELECT COUNT(*) AS n FROM active_dataset"}}\n</tool_call>\nDone.',
    }
    calls, cleaned = svc._extract_qwen_tool_calls(msg)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "query_sql"
    assert calls[0]["function"]["arguments"]["query"] == "SELECT COUNT(*) AS n FROM active_dataset"
    assert "<tool_call>" not in cleaned
    assert "Let me check that." in cleaned

    # Verify streaming strips split <tool_call>...</tool_call> tags cleanly from yielded tokens
    chunks = [
        json.dumps({"message": {"role": "assistant", "content": "Hello "}, "done": False}).encode() + b"\n",
        json.dumps({"message": {"role": "assistant", "content": "<tool_"}, "done": False}).encode() + b"\n",
        json.dumps({"message": {"role": "assistant", "content": 'call>{"name": "list_datasets", "arguments": {}}</tool_call>'}, "done": False}).encode() + b"\n",
        json.dumps({"message": {"role": "assistant", "content": " world"}, "done": True, "eval_count": 12, "prompt_eval_count": 20}).encode() + b"\n",
    ]

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def __iter__(self):
            return iter(chunks)

    monkeypatch.setattr(svc, "_resolve_request_model", lambda m: ("qwen2.5:3b-instruct", None))
    monkeypatch.setattr(svc, "_get_active_gateway_provider", lambda: None)
    captured_payload: Dict[str, Any] = {}

    def _fake_urlopen(req, timeout=None):
        captured_payload.update(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    events = list(svc.chat_with_tools_stream(OllamaRequest(
        messages=[{"role": "user", "content": "list datasets"}],
        tools=build_ollama_tool_schemas([COPILOT_TOOL_CATALOG["list_datasets"]]),
        response_schema=None,
    )))

    streamed_text = "".join(e["text"] for e in events if e["type"] == "token")
    assert "<tool_call>" not in streamed_text
    assert "list_datasets" not in streamed_text
    assert "Hello " in streamed_text and "world" in streamed_text
    assert captured_payload.get("think") is False
    assert "format" not in captured_payload
    assert int(captured_payload["options"]["num_ctx"]) >= 8192

    msg_events = [e for e in events if e["type"] == "message"]
    assert len(msg_events) == 1
    assert msg_events[0]["tool_calls"][0]["function"]["name"] == "list_datasets"


def test_set_active_model_syncs_model_gateway_and_fails_closed(monkeypatch):
    svc = OllamaService()
    installed = [
        OllamaModel(name="qwen2.5:3b-instruct", size_gb=1.9),
        OllamaModel(name="llama3.2:3b", size_gb=2.0),
    ]
    monkeypatch.setattr(svc, "list_models", lambda: installed)

    orig_provider = model_gateway.config.active_provider
    orig_model = model_gateway.config.active_model
    ollama_adapter = model_gateway.get_adapter(ProviderType.OLLAMA)
    orig_adapter_default = ollama_adapter.default_model
    try:
        model_gateway.config.active_provider = ProviderType.OLLAMA
        assert svc.set_active_model("llama3.2:3b") is True
        assert svc.get_active_model() == "llama3.2:3b"
        assert model_gateway.config.active_model == "llama3.2:3b"
        assert model_gateway.get_adapter(ProviderType.OLLAMA).default_model == "llama3.2:3b"
        assert svc.set_active_model("nonexistent-model:99b") is False
    finally:
        model_gateway.config.active_provider = orig_provider
        model_gateway.config.active_model = orig_model
        ollama_adapter.default_model = orig_adapter_default


# ---------------------------------------------------------------------------
# 3. Coordinator CONVERSATIONAL vs AMBIGUOUS Domain Routing
# ---------------------------------------------------------------------------

def test_coordinator_routes_greetings_to_conversational_and_preserves_ambiguous():
    coord = UnifiedTaskCoordinator()
    for greeting in ("hi", "hello", "Hello!", "thanks", "Thank you", "What is a p-value?"):
        assert coord.determine_domain(greeting) == TaskDomain.CONVERSATIONAL

    for amb in ("fix it", "fix the error", "clean", "analyze", "do it", "make it work", "update it"):
        assert coord.determine_domain(amb) == TaskDomain.AMBIGUOUS

    assert coord.determine_domain("What is a confidence interval?") == TaskDomain.CONVERSATIONAL
    assert coord.determine_domain("Read server.py and check routes") == TaskDomain.WORKSPACE


# ---------------------------------------------------------------------------
# 4. CopilotReActAgent End-to-End Loops (Converse, Chaining, Self-Repair, Plan/Act)
# ---------------------------------------------------------------------------

def test_copilot_agent_natural_conversation_without_tools(monkeypatch):
    def _fake_stream(request: OllamaRequest):
        assert request.response_schema is None
        assert request.think is False
        yield {"type": "token", "text": "Hello! I am DataPilot Copilot."}
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": "Hello! I am DataPilot Copilot."},
            "content": "Hello! I am DataPilot Copilot.",
            "tool_calls": [],
            "metrics": {"prompt_eval_count": 30, "eval_count": 8, "model_used": "qwen2.5:3b-instruct"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_stream)
    agent = CopilotReActAgent()
    res = agent.run(query="Hello, who are you? My email is user@example.com", df=None, mode="plan")
    assert res["status"] == "SUCCEEDED"
    assert res["decision"] == "converse"
    assert "DataPilot Copilot" in res["answer"]
    assert res["tool_calls"] == []


def test_pure_conversational_greeting_uses_slim_persona_prompt(monkeypatch):
    built_prompts: List[str] = []
    orig_build_prompt = copilot_agent_module._build_system_prompt

    def _spy_build_prompt(*args, **kwargs):
        prompt = orig_build_prompt(*args, **kwargs)
        built_prompts.append(prompt)
        return prompt

    monkeypatch.setattr(copilot_agent_module, "_build_system_prompt", _spy_build_prompt)

    requests: List[OllamaRequest] = []

    def _fake_stream(request: OllamaRequest):
        requests.append(request)
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": "Haan, main theek hoon! Aap batao, kya help chahiye?"},
            "content": "Haan, main theek hoon! Aap batao, kya help chahiye?",
            "tool_calls": [],
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    from backend.agent.copilot_tools import get_core_copilot_tools

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_stream)
    agent = CopilotReActAgent()
    has_ws = bool(workspace_registry.get_active_workspace())
    expected_no_ds_tools = {
        spec.name for spec in get_core_copilot_tools(has_dataset=False, has_workspace=has_ws)
    }
    expected_ds_tools = {
        spec.name for spec in get_core_copilot_tools(has_dataset=True, has_workspace=has_ws)
    }

    greeting_query = "hii kya haal hai"
    res = agent.run(query=greeting_query, df=None, mode="act")
    assert res["status"] == "SUCCEEDED"
    assert res["decision"] == "converse"
    assert res["tool_calls"] == []
    assert res["answer"] == "Haan, main theek hoon! Aap batao, kya help chahiye?"
    greeting_req = requests[-1]
    greeting_prompt = greeting_req.messages[0]["content"]
    assert greeting_prompt == built_prompts[-1]
    assert greeting_req.messages[-1] == {"role": "user", "content": greeting_query}
    assert greeting_req.tools is not None
    assert {
        t["function"]["name"] for t in greeting_req.tools if isinstance(t, dict)
    } == expected_no_ds_tools
    assert "Hinglish" in greeting_prompt
    assert "Questions vs. Actions" in greeting_prompt
    assert "DuckDB SQL" in greeting_prompt

    data_query = "show average revenue by region"
    res_data = agent.run(query=data_query, df=_make_sample_df(), mode="act")
    assert res_data["status"] == "SUCCEEDED"
    data_req = requests[-1]
    data_prompt = data_req.messages[0]["content"]
    assert data_prompt == built_prompts[-1]
    assert data_req.messages[-1] == {"role": "user", "content": data_query}
    assert data_req.tools is not None
    assert {
        t["function"]["name"] for t in data_req.tools if isinstance(t, dict)
    } == expected_ds_tools
    assert "DuckDB SQL" in data_prompt


def test_copilot_agent_readonly_chaining_and_sql_self_correction(monkeypatch):
    ds_id = "test_copilot_sql_ds"
    df = _make_sample_df()
    _register_temp_dataset(ds_id, df)
    orig_policy = workspace_registry.get_policy()
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    try:
        turn_responses = [
            # Turn 1: Intentionally bad column name to test SQL self-correction
            {
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "query_sql", "arguments": {"query": "SELECT nonexistent_col FROM active_dataset"}}}],
            },
            # Turn 2: Self-corrected DuckDB SQL using error observation
            {
                "content": "",
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "query_sql", "arguments": {"query": "SELECT region, ROUND(SUM(revenue), 2) AS total_rev FROM active_dataset GROUP BY region ORDER BY total_rev DESC"}}}],
            },
            # Turn 3: Final synthesis
            {
                "content": "North leads total revenue at 450.0, followed by East (300.0) and South (250.0).",
                "tool_calls": [],
            },
        ]
        captured_messages: List[Any] = []

        def _fake_stream(request: OllamaRequest):
            captured_messages.append(request.messages)
            step = turn_responses.pop(0)
            if step["content"]:
                yield {"type": "token", "text": step["content"]}
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": step["content"], **({"tool_calls": step["tool_calls"]} if step["tool_calls"] else {})},
                "content": step["content"],
                "tool_calls": step["tool_calls"],
                "metrics": {"prompt_eval_count": 50, "eval_count": 20, "model_used": "qwen2.5:3b-instruct"},
            }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_stream)
        agent = CopilotReActAgent()
        # Note: Read-only tools execute even in Plan mode!
        res = agent.run(query="Total revenue by region?", df=df, dataset_id=ds_id, dataset_name="sales_demo.csv", mode="plan")

        assert res["status"] == "SUCCEEDED"
        assert res["decision"] == "tool_execution"
        assert len(res["tool_calls"]) == 2
        assert res["tool_calls"][0]["ok"] is False
        assert res["tool_calls"][1]["ok"] is True
        assert res["artifacts"]["table"]["rows"][0]["region"] == "North"
        assert res["artifacts"]["table"]["rows"][0]["total_rev"] == 450.0
        # Ensure error observation was sent back on Turn 2 for self-correction
        assert any(m.get("role") == "tool" and "error" in m.get("content", "").lower() for m in captured_messages[1])
    finally:
        workspace_registry.set_policy(orig_policy)
        dataset_registry.remove(ds_id)


def test_copilot_agent_duplicate_failing_call_hits_repair_budget(monkeypatch):
    ds_id = "test_copilot_loop_ds"
    df = _make_sample_df()
    _register_temp_dataset(ds_id, df)
    orig_policy = workspace_registry.get_policy()
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    try:
        identical_call = [{"id": "loop_1", "type": "function", "function": {"name": "query_sql", "arguments": {"query": "SELECT bad_col FROM active_dataset"}}}]

        def _fake_stream(request: OllamaRequest):
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": "", "tool_calls": identical_call},
                "content": "",
                "tool_calls": identical_call,
                "metrics": {"prompt_eval_count": 20, "eval_count": 10, "model_used": "qwen2.5:3b-instruct"},
            }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_stream)
        agent = CopilotReActAgent()
        res = agent.run(query="Check bad_col", df=df, dataset_id=ds_id, mode="act")
        assert res["status"] == "FAILED"
        assert res["error_code"] == "REPAIR_BUDGET_EXCEEDED"
        assert len(res["tool_calls"]) == 2
    finally:
        workspace_registry.set_policy(orig_policy)
        dataset_registry.remove(ds_id)


def test_copilot_agent_plan_approval_gate_and_act_receipt_recording(monkeypatch):
    ds_id = "test_copilot_plan_act_ds"
    df = _make_sample_df()
    _register_temp_dataset(ds_id, df)
    orig_policy = workspace_registry.get_policy()
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    try:
        # Turn 1 returns read-only profile + mutating clean_nulls
        turn_seq = [
            {
                "content": "I profiled the dataset and propose dropping missing revenue rows.",
                "tool_calls": [
                    {"id": "p1", "type": "function", "function": {"name": "profile_dataset", "arguments": {}}},
                    {"id": "m1", "type": "function", "function": {"name": "clean_nulls", "arguments": {"method": "drop_missing", "columns": ["revenue"]}}},
                ],
            }
        ]

        def _fake_plan_stream(request: OllamaRequest):
            step = turn_seq.pop(0)
            yield {"type": "token", "text": step["content"]}
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": step["content"], "tool_calls": step["tool_calls"]},
                "content": step["content"],
                "tool_calls": step["tool_calls"],
                "metrics": {"prompt_eval_count": 40, "eval_count": 15, "model_used": "qwen2.5:3b-instruct"},
            }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_plan_stream)
        agent = CopilotReActAgent()
        shared_task_id = "plan-act-receipt-test"
        plan_res = agent.run(
            query="Profile and drop null revenue rows",
            df=df,
            dataset_id=ds_id,
            dataset_name="sales_demo.csv",
            mode="plan",
            task_id=shared_task_id,
        )

        assert plan_res["status"] == "AWAITING_APPROVAL"
        assert plan_res["decision"] == "approval_required"
        # Read-only profile_dataset executed immediately even in plan mode
        assert len(plan_res["tool_calls"]) == 1
        assert plan_res["tool_calls"][0]["tool"] == "profile_dataset"
        assert plan_res["tool_calls"][0]["ok"] is True
        # Mutating clean_nulls paused in proposed_tool_calls and did NOT mutate df
        assert len(plan_res["proposed_tool_calls"]) == 1
        assert plan_res["proposed_tool_calls"][0]["name"] == "clean_nulls"
        assert len(dataset_registry.get_dataframe(ds_id)) == 6

        # Now approve & execute in Act mode
        def _fake_act_stream(request: OllamaRequest):
            yield {"type": "token", "text": "Dropped 1 missing row; 5 rows remain."}
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": "Dropped 1 missing row; 5 rows remain."},
                "content": "Dropped 1 missing row; 5 rows remain.",
                "tool_calls": [],
                "metrics": {"prompt_eval_count": 45, "eval_count": 12, "model_used": "qwen2.5:3b-instruct"},
            }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_act_stream)
        act_res = agent.run(
            query="Proceed with dropping null revenue rows",
            df=df,
            dataset_id=ds_id,
            dataset_name="sales_demo.csv",
            mode="act",
            task_id=shared_task_id,
            approved_tool_calls=plan_res["proposed_tool_calls"],
        )

        assert act_res["status"] == "SUCCEEDED"
        assert len(dataset_registry.get_dataframe(ds_id)) == 5
        assert act_res["artifacts"]["dataset_updated"] is True
        rid = act_res["artifacts"].get("receipt_id")
        assert rid is not None
        receipt = receipt_repo.get_receipt(rid)
        assert receipt is not None
        assert verify_receipt(receipt).valid is True
    finally:
        workspace_registry.set_policy(orig_policy)
        dataset_registry.remove(ds_id)


# ---------------------------------------------------------------------------
# 5. Dynamic Side-Effects & Adversarial Security Checks
# ---------------------------------------------------------------------------

def test_dynamic_mutating_classification_and_adversarial_blocks(tmp_path):
    assert is_mutating_tool_call("audit_pii", {"action": "scan"}) is False
    assert is_mutating_tool_call("audit_pii", {"action": "audit_log"}) is False
    assert is_mutating_tool_call("audit_pii", {"action": "tokenize"}) is True
    assert is_mutating_tool_call("diagnose_missingness", {"action": "diagnose", "impute": False}) is False
    assert is_mutating_tool_call("diagnose_missingness", {"action": "diagnose_and_impute", "impute": True}) is True
    assert is_mutating_tool_call("unknown_tool", {}) is True

    # 1. Sensitive system paths blocked
    obs_win, _ = validate_and_execute_copilot_tool(
        "connect_dataset",
        {"file_path": r"C:\Windows\System32\drivers\etc\hosts"},
        {"act_approved": True},
    )
    assert obs_win["ok"] is False
    assert obs_win["error_code"] == "ACCESS_DENIED"

    obs_etc, _ = validate_and_execute_copilot_tool(
        "reconcile_folder",
        {"folder_path": "/etc"},
        {"act_approved": True},
    )
    assert obs_etc["ok"] is False
    assert obs_etc["error_code"] == "ACCESS_DENIED"

    # 2. Destructive SQL blocked cleanly
    df = _make_sample_df()
    obs_drop, _ = validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "DROP TABLE active_dataset"},
        {"df": df},
    )
    assert obs_drop["ok"] is False
    assert len(df) == 6

    # 3. Target leakage blocked before ML training
    leaky_df = pd.DataFrame({
        "id": list(range(30)),
        "feature_copy": [i % 2 for i in range(30)],
        "noisy": np.linspace(0.0, 1.0, 30),
        "target": [i % 2 for i in range(30)],
    })
    obs_leak, _ = validate_and_execute_copilot_tool(
        "train_automl",
        {"target_column": "target", "feature_columns": ["feature_copy", "noisy"], "task": "classification"},
        {"df": leaky_df, "dataset_id": "leaky_test", "act_approved": True},
    )
    assert obs_leak["ok"] is False
    assert obs_leak["error_code"] == "TARGET_LEAKAGE_DETECTED"

    # 4. Workspace path traversal blocked cleanly
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    orig_ws = workspace_registry.get_active_workspace()
    orig_policy = workspace_registry.get_policy()
    try:
        workspace_registry.set_active_workspace(str(ws_dir))
        workspace_registry.set_policy(AgentPolicy.REVIEW)
        obs_trav, _ = validate_and_execute_copilot_tool(
            "read_file",
            {"path": "../../outside_secret.txt"},
            {"workspace_path": str(ws_dir), "task_id": "t_trav"},
        )
        assert obs_trav["ok"] is False
    finally:
        workspace_registry.set_policy(orig_policy)
        if orig_ws:
            workspace_registry.set_active_workspace(orig_ws)

    # 5. PII in observation output is automatically redacted
    obs_sql, _ = validate_and_execute_copilot_tool(
        "query_sql",
        {"query": "SELECT customer_id, email FROM active_dataset LIMIT 3"},
        {"df": df, "dataset_id": "pii_sql_test"},
    )
    assert obs_sql["ok"] is True
    assert "alice@example.com" not in json.dumps(obs_sql)

    # 6. Unknown tool & empty dataset fail closed cleanly
    obs_unk, _ = validate_and_execute_copilot_tool("made_up_tool", {}, {})
    assert obs_unk["ok"] is False and obs_unk["error_code"] == "UNKNOWN_TOOL"
    obs_empty, _ = validate_and_execute_copilot_tool("profile_dataset", {}, {"df": None})
    assert obs_empty["ok"] is False and obs_empty["error_code"] == "NO_DATASET"


# ---------------------------------------------------------------------------
# 10. No Silent Fabrication: empty/failed LLM turns must fail loudly
# ---------------------------------------------------------------------------

def test_copilot_agent_empty_final_answer_fails_loudly(monkeypatch):
    def _fake_stream(request: OllamaRequest):
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": ""},
            "content": "",
            "tool_calls": [],
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_stream)
    agent = CopilotReActAgent()
    res = agent.run(query="hii kya haal hai", df=None, mode="act")
    assert res["status"] == "FAILED"
    assert res.get("error_code") == "EMPTY_MODEL_RESPONSE"
    assert (res.get("answer") or "") == ""


def test_general_chat_planner_never_fabricates_dataset_answers(monkeypatch):
    from types import SimpleNamespace

    import modules.query_orchestrator as qo

    monkeypatch.setattr(
        qo.ollama_service,
        "verify_ready",
        lambda: SimpleNamespace(ready=True, error_code=None, error_message=None),
    )
    monkeypatch.setattr(
        qo.SemanticPlanner,
        "extract_semantic_intent",
        classmethod(lambda cls, **kwargs: {"intent_type": "GENERAL_CHAT", "tool_name": "general_chat"}),
    )

    df = _make_sample_df()
    context = {"dataset_name": "sales_demo.csv"}

    def _raising_completion(**kwargs):
        raise RuntimeError("ollama offline")

    monkeypatch.setattr(qo.ollama_service, "chat_completion", _raising_completion)
    failed = qo.QueryOrchestrator.process_query(
        "What rows are in this dataset?",
        df=df,
        context=context,
        request_id="test-general-chat-offline",
    )
    assert failed.status == "FAILED"
    assert failed.result is None
    # The fabricated template answer must never appear as a successful result.
    assert "contains" not in json.dumps(failed.model_dump(), default=str)

    monkeypatch.setattr(qo.ollama_service, "chat_completion", lambda **kwargs: {"content": "   "})
    empty = qo.QueryOrchestrator.process_query(
        "What rows are in this dataset?",
        df=df,
        context=context,
        request_id="test-general-chat-empty",
    )
    assert empty.status == "FAILED"
    assert empty.result is None


# ---------------------------------------------------------------------------
# 11. Calendar & capability questions pass full prompt/tools and natural LLM reply
# ---------------------------------------------------------------------------

def test_datetime_and_capability_questions_route_without_tools(monkeypatch):
    built_prompts: List[str] = []
    orig_build_prompt = copilot_agent_module._build_system_prompt

    def _spy_build_prompt(*args, **kwargs):
        prompt = orig_build_prompt(*args, **kwargs)
        built_prompts.append(prompt)
        return prompt

    monkeypatch.setattr(copilot_agent_module, "_build_system_prompt", _spy_build_prompt)

    captured: List[OllamaRequest] = []
    replies = [
        "DataPilot: Aaj Wednesday, 02 December 2026 hai.",
        "Main dataset profile, DuckDB SQL, charts aur workspace tools chala sakta hoon.",
    ]

    def _fake_stream(request: OllamaRequest):
        captured.append(request)
        reply = replies.pop(0)
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": reply},
            "content": reply,
            "tool_calls": [],
            "metrics": {"model_used": "qwen2.5:3b-instruct"},
        }

    from backend.agent.copilot_tools import get_core_copilot_tools

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_stream)
    agent = CopilotReActAgent()
    has_ws = bool(workspace_registry.get_active_workspace())
    expected_ds_tools = {
        spec.name for spec in get_core_copilot_tools(has_dataset=True, has_workspace=has_ws)
    }

    dt_query = "aaj kya date hai"
    res = agent.run(query=dt_query, df=_make_sample_df(), mode="act")
    assert res["status"] == "SUCCEEDED"
    assert res["decision"] == "converse"
    assert res["tool_calls"] == []
    assert res["answer"] == "DataPilot: Aaj Wednesday, 02 December 2026 hai."
    dt_req = captured[-1]
    dt_prompt = dt_req.messages[0]["content"]
    assert dt_prompt == built_prompts[-1]
    assert dt_req.messages[-1] == {"role": "user", "content": dt_query}
    assert dt_req.tools is not None
    assert {
        t["function"]["name"] for t in dt_req.tools if isinstance(t, dict)
    } == expected_ds_tools
    assert "Current Date/Time:" in dt_prompt
    assert "Date/Time:" in dt_prompt
    assert "DuckDB SQL" in dt_prompt

    cap_query = "tu kya kar sakta hai"
    res_cap = agent.run(query=cap_query, df=_make_sample_df(), mode="act")
    assert res_cap["status"] == "SUCCEEDED"
    assert res_cap["decision"] == "converse"
    assert res_cap["tool_calls"] == []
    assert res_cap["answer"] == "Main dataset profile, DuckDB SQL, charts aur workspace tools chala sakta hoon."
    cap_req = captured[-1]
    cap_prompt = cap_req.messages[0]["content"]
    assert cap_prompt == built_prompts[-1]
    assert cap_req.messages[-1] == {"role": "user", "content": cap_query}
    assert cap_req.tools is not None
    assert {
        t["function"]["name"] for t in cap_req.tools if isinstance(t, dict)
    } == expected_ds_tools
    assert "Questions vs. Actions" in cap_prompt
    assert "DuckDB SQL" in cap_prompt


# ---------------------------------------------------------------------------
# 9. Destructive tools, full-control gating, and supervised self-restart
# ---------------------------------------------------------------------------

def test_destructive_tool_flags_and_restart_guard(monkeypatch):
    assert is_destructive_tool_call("delete_file") is True
    assert is_destructive_tool_call("move_file") is False
    assert is_destructive_tool_call("restart_backend") is False
    assert is_destructive_tool_call("execute_command") is False

    monkeypatch.delenv("DATAPILOT_LOG_FILE", raising=False)
    obs, _ = validate_and_execute_copilot_tool("restart_backend", {"reason": "reload edited backend"}, {})
    assert obs["ok"] is False
    assert obs["error_code"] == "NOT_SUPERVISED"
    assert trigger_pending_backend_restart() is False


def test_delete_requires_approval_even_in_act_mode(tmp_path, monkeypatch):
    from backend.agent.permissions import workspace_registry as _registry

    ws = tmp_path / "ws"
    ws.mkdir()
    victim = ws / "obsolete.csv"
    victim.write_text("a,b\n1,2\n", encoding="utf-8")
    _registry.clear()
    _registry.authorize_workspace(str(ws))
    _registry.set_policy(AgentPolicy.AUTONOMOUS)

    plan_stream = [
        {
            "content": "Deleting the obsolete export.",
            "tool_calls": [
                {"id": "d1", "type": "function", "function": {"name": "delete_file", "arguments": {"path": str(victim)}}},
            ],
        },
    ]

    def _fake_first_stream(request: OllamaRequest):
        step = plan_stream.pop(0)
        yield {"type": "token", "text": step["content"]}
        yield {
            "type": "message",
            "message": {"role": "assistant", "content": step["content"], "tool_calls": step["tool_calls"]},
            "content": step["content"],
            "tool_calls": step["tool_calls"],
            "metrics": {"prompt_eval_count": 30, "eval_count": 8, "model_used": "qwen2.5:3b-instruct"},
        }

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_first_stream)
    agent = CopilotReActAgent()
    ctx = CopilotToolContext(mode="act", workspace_root=str(ws), task_id="delete-gate-test")
    try:
        first = agent.run(query="delete the obsolete csv file", ctx=ctx)
        assert first["status"] == "AWAITING_APPROVAL"
        assert first["decision"] in {"approval_required", "plan_proposal"}
        assert [c["name"] for c in first["proposed_tool_calls"]] == ["delete_file"]
        assert first["proposed_tool_calls"][0]["destructive"] is True
        # Nothing was deleted before explicit approval.
        assert victim.exists()

        approved_calls = first["proposed_tool_calls"]

        def _fake_followup_stream(request: OllamaRequest):
            yield {"type": "token", "text": "Deleted obsolete.csv."}
            yield {
                "type": "message",
                "message": {"role": "assistant", "content": "Deleted obsolete.csv."},
                "content": "Deleted obsolete.csv.",
                "tool_calls": [],
                "metrics": {"prompt_eval_count": 30, "eval_count": 8, "model_used": "qwen2.5:3b-instruct"},
            }

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _fake_followup_stream)
        approved = agent.run(
            query="delete the obsolete csv file",
            ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="delete-gate-test"),
            approved_tool_calls=approved_calls,
        )
        assert approved["status"] == "SUCCEEDED"
        assert [t["tool"] for t in approved["tool_calls"]] == ["delete_file"]
        assert approved["tool_calls"][0]["ok"] is True
        assert not victim.exists()
    finally:
        _registry.clear()
