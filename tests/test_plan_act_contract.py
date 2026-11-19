"""Black-box contract tests for the canonical Copilot Plan/Act boundary."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.api.chat as chat_api
import backend.api.agent as agent_api
from backend.core.dataset_registry import dataset_registry
from backend.ds_engine.dataset_profiler import DatasetProfiler
from backend.persistence.investigation_store import InvestigationStore
from modules.capability_registry import capability_registry
from modules.models.execution_result import CanonicalQueryResponse
from modules.planning_agent import AIPlanningAgent
from server import app


@pytest.fixture()
def client(tmp_path, monkeypatch) -> TestClient:
    store = InvestigationStore(tmp_path / "chat-investigations.sqlite3")
    monkeypatch.setattr(chat_api, "_investigation_store", store)
    monkeypatch.setattr(agent_api, "_investigation_store", store)
    return TestClient(app)


@pytest.fixture()
def plan_dataset() -> str:
    dataset_id = "plan_act_contract_dataset"
    dataset_registry.register(
        dataset_id,
        pd.DataFrame(
            {
                "account_key": ["A-1", "A-2", "A-3"],
                "net_value": [10.0, None, 30.0],
                "observed_at": ["2026-01-01", "2026-01-02", "2026-01-03"],
            }
        ),
    )
    yield dataset_id
    dataset_registry.remove(dataset_id)


class _CapturingStore:
    def __init__(self) -> None:
        self.saved: list[dict[str, Any]] = []

    def save(self, record: dict[str, Any]) -> str:
        self.saved.append(record)
        return str(record["workflow_id"])


class _StoredPlanStore(_CapturingStore):
    def __init__(self, record: Any | None) -> None:
        super().__init__()
        self.record = record

    def load(self, identifier: str) -> Any | None:
        if self.record is None:
            return None
        intent = getattr(self.record, "intent", {}) or {}
        if identifier in {getattr(self.record, "workflow_id", None), intent.get("plan_id")}:
            return self.record
        return None

    get = load


def _stored_plan_record(
    dataset_id: str | None,
    *,
    status: str = "NEEDS_REVIEW",
    version: int = 3,
) -> Any:
    frame = dataset_registry.get_dataframe(dataset_id)
    dataset_hash = (
        DatasetProfiler.compute_hash(frame)
        if frame is not None
        else (None if dataset_id is None else "different-dataset-hash")
    )
    steps = [
        {
            "step_number": 1,
            "step_name": "Filter approved rows",
            "action_type": "filter_data",
            "parameters": {"column": "net_value", "condition": ">", "value": 15},
            "side_effect_level": "modifies_data",
            "expected_artifacts": ["table"],
        }
    ]
    return SimpleNamespace(
        workflow_id="wf-approved-plan",
        user_query="Filter net_value greater than 15 exactly as approved",
        dataset_ids=[dataset_id] if dataset_id else [],
        status=status,
        intent={
            "mode": "plan",
            "plan_id": "plan-approved-123",
            "plan_version": version,
            "status": "needs_review",
            "dataset_id": dataset_id,
            "dataset_hash": dataset_hash,
            "commands": [
                {
                    "tool": "filter_data",
                    "arguments": {"column": "net_value", "condition": ">", "value": 15},
                }
            ],
            "steps": steps,
            "approvals": [{"step_number": 1, "status": "required"}],
            "approval_required": True,
            "artifacts": ["table"],
        },
    )


def _response_payload(response) -> dict[str, Any]:
    raw = response.json()
    return raw.get("detail", raw.get("message", raw))


def _success_response(request_id: str = "req-contract") -> CanonicalQueryResponse:
    return CanonicalQueryResponse(
        request_id=request_id,
        status="SUCCEEDED",
        phase="SUCCEEDED",
        plan={"primary_intent": "GENERAL_EDA", "arguments": {}},
        result={"response": "Analysis completed through the deterministic executor."},
    )


def _valid_plan() -> dict[str, Any]:
    return {
        "intent_type": "DATA_PROFILING",
        "primary_intent": "DATA_PROFILING",
        "execution_plan": [
            {
                "step_number": 1,
                "step_name": "Data profiling",
                "description": "Profile observed columns without modifying the dataset.",
                "action_type": "profile_data",
                "parameters": {"columns": ["net_value"]},
                "requires_dataset": True,
                "side_effect_level": "read_only",
                "expected_artifacts": ["table"],
            }
        ],
    }


@pytest.mark.parametrize("invalid_mode", ["PLAN", "Act", "execute", "", None, 1, True])
def test_chat_rejects_invalid_explicit_modes(client: TestClient, invalid_mode: Any) -> None:
    response = client.post("/api/chat", json={"query": "profile the data", "mode": invalid_mode})
    assert response.status_code == 422, response.text


def test_omitted_mode_preserves_existing_act_execution(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_process_query(*, query_raw: str, **_kwargs: Any) -> CanonicalQueryResponse:
        calls.append(query_raw)
        return _success_response()

    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_query", staticmethod(fake_process_query))
    response = client.post("/api/chat", json={"query": "profile the data"})

    assert response.status_code == 200, response.text
    assert calls == ["profile the data"], "Omitting mode must remain backward-compatible Act behavior"
    assert response.json()["status"] == "SUCCEEDED"


def test_plan_mode_returns_a_plan_without_execution_or_dataset_mutation(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
) -> None:
    before = dataset_registry.get_dataframe(plan_dataset).copy(deep=True)

    def forbidden_executor(**_kwargs: Any) -> CanonicalQueryResponse:
        raise AssertionError("Plan mode crossed into the execution orchestrator")

    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_query", staticmethod(forbidden_executor))
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_kwargs: _valid_plan())

    response = client.post(
        "/api/chat",
        json={
            "query": "Fill missing net_value values with an evidence-based method",
            "mode": "plan",
            "dataset_id": plan_dataset,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["decision"] == "plan"
    assert body["status"] in {"PLANNED", "NEEDS_REVIEW", "NEEDS_CLARIFICATION"}
    assert body["phase"] in {"PLANNING", "PLAN_VALIDATION"}
    assert body["plan"]["mode"] == "plan"
    assert body["plan"].get("steps"), "Plan mode must return substantive executable steps"
    pd.testing.assert_frame_equal(before, dataset_registry.get_dataframe(plan_dataset))


def test_act_mode_uses_the_existing_deterministic_executor(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_process_query(**kwargs: Any) -> CanonicalQueryResponse:
        calls.append(kwargs)
        return _success_response(kwargs["request_id"])

    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_query", staticmethod(fake_process_query))
    response = client.post(
        "/api/chat",
        json={"query": "Profile net_value", "mode": "act", "dataset_id": plan_dataset},
    )

    assert response.status_code == 200, response.text
    assert len(calls) == 1
    assert calls[0]["query_raw"] == "Profile net_value"
    assert response.json()["status"] == "SUCCEEDED"


def test_plan_mode_persists_mode_status_and_plan_metadata(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
) -> None:
    store = _CapturingStore()
    monkeypatch.setattr(chat_api, "workflow_store", store)
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_kwargs: _valid_plan())

    response = client.post(
        "/api/chat",
        json={"query": "Plan a quality investigation", "mode": "plan", "dataset_id": plan_dataset},
    )

    assert response.status_code == 200, response.text
    assert len(store.saved) == 1
    persisted = store.saved[0]
    assert persisted["status"] in {"PLANNED", "NEEDS_REVIEW", "NEEDS_CLARIFICATION"}
    assert persisted["intent"]["mode"] == "plan"
    assert persisted["intent"].get("plan_version")
    assert isinstance(persisted["intent"].get("approvals"), list)
    assert isinstance(persisted["intent"].get("artifacts"), list)


@pytest.mark.parametrize("side_effect_level", ["modifies_data", "trains_model"])
def test_mutating_or_training_plan_is_top_level_needs_review(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
    side_effect_level: str,
) -> None:
    planned = _valid_plan()
    planned["execution_plan"][0]["side_effect_level"] = side_effect_level
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_kwargs: planned)
    monkeypatch.setattr(chat_api, "workflow_store", _CapturingStore())

    response = client.post(
        "/api/chat",
        json={"query": "Prepare a governed operation", "mode": "plan", "dataset_id": plan_dataset},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "NEEDS_REVIEW"
    assert body["decision"] == "plan"
    assert body["phase"] == "PLAN_VALIDATION"
    assert body["plan"]["status"] == "needs_review"
    assert body["plan"]["approvals"] == [{"step_number": 1, "status": "required"}]


def test_llm_empty_command_list_fails_closed() -> None:
    with pytest.raises(ValueError, match="at least one|empty|command"):
        AIPlanningAgent().construct_multi_step_plan(
            "profile data", {"commands": []}, pd.DataFrame({"x": [1]})
        )


def test_llm_command_list_over_safety_limit_fails_closed() -> None:
    tool_name = capability_registry.list_tool_specs()[0].name
    commands = [{"tool": tool_name, "arguments": {}} for _ in range(9)]
    with pytest.raises(ValueError, match="8|too many|limit"):
        AIPlanningAgent().construct_multi_step_plan(
            "run many operations", {"commands": commands}, pd.DataFrame({"x": [1]})
        )


def test_plan_mode_never_turns_planner_failure_into_fake_success(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
) -> None:
    def fail_planning(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("configured model unavailable")

    monkeypatch.setattr(chat_api.planning_agent, "plan_query", fail_planning)
    response = client.post(
        "/api/chat",
        json={"query": "Plan a quality investigation", "mode": "plan", "dataset_id": plan_dataset},
    )

    assert response.status_code >= 400, response.text
    payload = response.json().get("detail", response.json())
    assert payload["status"] == "FAILED"
    assert payload.get("decision") != "execute"
    assert "unavailable" in str(payload.get("error", {})).lower()


def test_ambiguous_plan_fails_closed_without_execution(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
) -> None:
    monkeypatch.setattr(
        chat_api.planning_agent,
        "plan_query",
        lambda **_kwargs: {
            "is_ambiguous": True,
            "ambiguity_reason": "Choose which value column defines success.",
            "candidate_columns": ["net_value", "account_key"],
        },
    )

    def forbidden_executor(**_kwargs: Any) -> CanonicalQueryResponse:
        raise AssertionError("Ambiguous Plan request crossed into execution")

    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_query", staticmethod(forbidden_executor))
    before = dataset_registry.get_dataframe(plan_dataset).copy(deep=True)

    response = client.post(
        "/api/chat",
        json={"query": "Investigate success", "mode": "plan", "dataset_id": plan_dataset},
    )

    assert response.status_code == 422, response.text
    payload = response.json().get("detail", response.json())
    assert payload["status"] == "NEEDS_CLARIFICATION"
    assert payload["decision"] == "clarify"
    assert "Choose which value column" in payload["clarification"]
    pd.testing.assert_frame_equal(before, dataset_registry.get_dataframe(plan_dataset))


def test_act_with_plan_id_executes_exact_stored_commands_without_replanning(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
) -> None:
    record = _stored_plan_record(plan_dataset)
    monkeypatch.setattr(chat_api, "workflow_store", _StoredPlanStore(record))
    executed_commands: list[dict[str, Any]] = []

    def capture_validated_command(*args: Any, **_kwargs: Any) -> CanonicalQueryResponse:
        executed_commands.append(args[2])
        return _success_response(args[6])

    def forbidden_replan(**_kwargs: Any) -> CanonicalQueryResponse:
        raise AssertionError("Approved stored plan was sent through the natural-language replanner")

    monkeypatch.setattr(chat_api.QueryOrchestrator, "_process_intent", staticmethod(capture_validated_command))
    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_query", staticmethod(forbidden_replan))

    response = client.post(
        "/api/chat",
        json={
            "query": "Ignore the approved plan and train a different model",
            "mode": "act",
            "dataset_id": plan_dataset,
            "plan_id": "plan-approved-123",
            "plan_version": 3,
            "approval": True,
        },
    )

    assert response.status_code == 200, response.text
    assert len(executed_commands) == 1
    assert executed_commands[0]["tool"] == record.intent["commands"][0]["tool"]
    for key, value in record.intent["commands"][0]["arguments"].items():
        assert executed_commands[0]["arguments"][key] == value
    body = response.json()
    assert body["workflow_id"] == "plan-approved-123"
    assert body["plan"]["execution_mode"] == "act"
    reported_args = body["plan"]["execution_steps"][0]["arguments"]
    for key, value in record.intent["commands"][0]["arguments"].items():
        assert reported_args[key] == value


@pytest.mark.parametrize(
    ("store_record", "request_overrides", "expected_code"),
    [
        (None, {}, "PLAN_NOT_FOUND"),
        ("stale", {}, "PLAN_STALE"),
        ("valid", {"plan_version": 4}, "PLAN_VERSION_MISMATCH"),
        ("other_dataset", {}, "PLAN_DATASET_MISMATCH"),
        ("valid", {"approval": False}, "PLAN_APPROVAL_REQUIRED"),
    ],
)
def test_act_rejects_untrusted_stored_plan_handoffs(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
    store_record: str | None,
    request_overrides: dict[str, Any],
    expected_code: str,
) -> None:
    if store_record is None:
        record = None
    elif store_record == "stale":
        record = _stored_plan_record(plan_dataset, status="CANCELLED")
    elif store_record == "other_dataset":
        record = _stored_plan_record("different-dataset")
    else:
        record = _stored_plan_record(plan_dataset)
    monkeypatch.setattr(chat_api, "workflow_store", _StoredPlanStore(record))
    calls: list[dict[str, Any]] = []

    def unexpected_execution(*_args: Any, **kwargs: Any) -> CanonicalQueryResponse:
        calls.append(kwargs)
        return _success_response(kwargs.get("request_id", "unexpected"))

    monkeypatch.setattr(chat_api.QueryOrchestrator, "_process_intent", staticmethod(unexpected_execution))
    monkeypatch.setattr(chat_api.QueryOrchestrator, "process_query", staticmethod(unexpected_execution))
    payload = {
        "query": "Run approved plan",
        "mode": "act",
        "dataset_id": plan_dataset,
        "plan_id": "plan-approved-123",
        "plan_version": 3,
        "approval": True,
        **request_overrides,
    }

    response = client.post("/api/chat", json=payload)

    assert response.status_code in {404, 409, 422}, response.text
    error = _response_payload(response)
    assert error["status"] == "FAILED"
    assert error["error"]["code"] == expected_code
    assert not calls, "Rejected stored plans must never reach any executor"


def test_dataset_bound_plan_without_persisted_hash_rejects_before_executor(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
) -> None:
    record = _stored_plan_record(plan_dataset)
    record.intent.pop("dataset_hash")
    monkeypatch.setattr(chat_api, "workflow_store", _StoredPlanStore(record))
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        chat_api.QueryOrchestrator,
        "_process_intent",
        staticmethod(lambda *_args, **kwargs: calls.append(kwargs) or _success_response()),
    )

    response = client.post(
        "/api/chat",
        json={
            "query": record.user_query,
            "mode": "act",
            "dataset_id": plan_dataset,
            "plan_id": record.intent["plan_id"],
            "plan_version": record.intent["plan_version"],
            "approval": True,
        },
    )

    assert response.status_code == 422, response.text
    assert _response_payload(response)["error"]["code"] == "PLAN_DATASET_HASH_REQUIRED"
    assert not calls


def test_dataset_bound_plan_without_current_hash_rejects_before_executor(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
) -> None:
    record = _stored_plan_record(plan_dataset)
    monkeypatch.setattr(chat_api, "workflow_store", _StoredPlanStore(record))
    monkeypatch.setattr(DatasetProfiler, "compute_hash", staticmethod(lambda _df: None))
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        chat_api.QueryOrchestrator,
        "_process_intent",
        staticmethod(lambda *_args, **kwargs: calls.append(kwargs) or _success_response()),
    )

    response = client.post(
        "/api/chat",
        json={
            "query": record.user_query,
            "mode": "act",
            "dataset_id": plan_dataset,
            "plan_id": record.intent["plan_id"],
            "plan_version": record.intent["plan_version"],
            "approval": True,
        },
    )

    assert response.status_code == 422, response.text
    assert _response_payload(response)["error"]["code"] == "PLAN_DATASET_HASH_REQUIRED"
    assert not calls


def test_datasetless_stored_plan_does_not_require_dataset_hash(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_registry.clear()
    record = _stored_plan_record(None)
    monkeypatch.setattr(chat_api, "workflow_store", _StoredPlanStore(record))
    executed_commands: list[dict[str, Any]] = []

    def capture_command(*args: Any, **_kwargs: Any) -> CanonicalQueryResponse:
        executed_commands.append(args[2])
        return _success_response(args[6])

    monkeypatch.setattr(chat_api.QueryOrchestrator, "_process_intent", staticmethod(capture_command))
    monkeypatch.setattr(
        chat_api.QueryOrchestrator,
        "process_query",
        staticmethod(lambda **_kwargs: pytest.fail("Stored plan was replanned")),
    )

    response = client.post(
        "/api/chat",
        json={
            "query": record.user_query,
            "mode": "act",
            "plan_id": record.intent["plan_id"],
            "plan_version": record.intent["plan_version"],
            "approval": True,
        },
    )

    assert response.status_code == 200, response.text
    assert executed_commands and executed_commands[0]["tool"] == "filter_data"


def test_plan_and_act_use_durable_versioned_task_state(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    plan_dataset: str,
    tmp_path,
) -> None:
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    monkeypatch.setattr(chat_api, "_investigation_store", store)
    monkeypatch.setattr(agent_api, "_investigation_store", store)
    candidate = _valid_plan()
    candidate["execution_plan"][0]["action_type"] = "filter_data"
    candidate["execution_plan"][0]["parameters"] = {
        "column": "net_value",
        "condition": ">",
        "value": 15,
    }
    monkeypatch.setattr(chat_api.planning_agent, "plan_query", lambda **_kwargs: candidate)

    planned = client.post(
        "/api/chat",
        json={"query": "Profile the selected dataset", "mode": "plan", "dataset_id": plan_dataset},
    )
    assert planned.status_code == 200, planned.text
    plan = planned.json()["plan"]
    persisted = store.get_plan_version(plan["plan_id"], plan["plan_version"])
    assert persisted is not None
    assert persisted["plan"]["task_envelope"]["domain"] == "DATA_SCIENCE"

    executions: list[str] = []
    monkeypatch.setattr(
        chat_api.QueryOrchestrator,
        "_process_intent",
        staticmethod(
            lambda *_args, **_kwargs: executions.append("executed") or _success_response("req-durable-act")
        ),
    )
    act_payload = {
        "query": "Run the approved persisted plan",
        "mode": "act",
        "dataset_id": plan_dataset,
        "plan_id": plan["plan_id"],
        "plan_version": plan["plan_version"],
        "approval": True,
    }
    acted = client.post("/api/chat", json=act_payload)
    assert acted.status_code == 200, acted.text
    task_id = acted.json()["plan"]["task_id"]
    resumed = store.resume_task(task_id)
    assert resumed is not None and resumed["status"] == "succeeded"
    assert [event["kind"] for event in store.list_events_after(task_id)] == [
        "execution_started",
        "execution_finished",
    ]
    event_response = client.get(f"/api/agent/durable/tasks/{task_id}/events?cursor=0")
    assert event_response.status_code == 200
    assert event_response.json()["next_cursor"] > 0

    replayed = client.post("/api/chat", json=act_payload)
    assert replayed.status_code == 422
    assert _response_payload(replayed)["error"]["code"] == "PLAN_APPROVAL_INVALID"
    assert executions == ["executed"]

