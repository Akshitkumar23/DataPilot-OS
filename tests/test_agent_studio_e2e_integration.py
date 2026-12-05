"""
DataPilot OS — Agent Studio End-to-End Integration & Acceptance Test Suite.
Verifies all Phase 4 Acceptance Criteria (A-K):
- A. Correct task submission using verified request contract
- B. Returned task ID is used to retrieve evidence for the same task
- C. Real task lifecycle states are rendered and tracked correctly
- D. Approval-required operations do not execute before explicit approval
- E. Approval triggers the existing authorized execution path
- F. A real failed command displays failure state and exit information (never synthetic success)
- G. An unavailable configured model produces an explicit error (zero silent fallback)
- H. Invalid or unauthorized workspace input is rejected (fail-closed)
- I. Empty input and ambiguous requests handled without fabricating results
- J. Multiple tasks cannot accidentally display one another's evidence or approval state (isolation)
- K. Home view block of App.jsx (marker-anchored) remains unaltered
"""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.coordinator import (
    TaskDomain,
    UnifiedTaskCoordinator,
    UnifiedTaskEnvelope,
    UnifiedTaskReport,
)
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.planner import (
    PlannerError,
    TaskStep,
    WorkspaceTaskPlan,
    generate_task_plan,
)
from backend.agent.orchestrator import task_orchestrator
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent.security import SecurityContainmentError
from backend.agent import tools
from backend.core.error_contract import ErrorEnvelope
from backend.intelligence.ollama_service import (
    OllamaModel,
    OllamaReadinessStatus,
    OllamaResponse,
    OllamaService,
    OllamaStatus,
    ollama_service,
)
from backend.main import app


@pytest.fixture
def test_workspace(tmp_path):
    """Sets up an isolated, authorized workspace fixture for Agent Studio testing."""
    ws = tmp_path / "studio_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    src = ws / "src"
    src.mkdir(parents=True, exist_ok=True)

    # Initial sample files
    (ws / "README.md").write_text("# Studio Test Workspace\n", encoding="utf-8")
    (src / "app.py").write_text("def run():\n    return 'OK'\n", encoding="utf-8")

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    yield ws

    workspace_registry.clear()


@pytest.fixture
def auth_client():
    """Provides a TestClient with valid authorization headers if token authentication is enabled."""
    token = os.getenv("DATAPILOT_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    client = TestClient(app)
    client.headers.update(headers)
    return client


# ─────────────────────────────────────────────────────────────────────────────
# Criterion A: Correct Task Submission Request Contract
# ─────────────────────────────────────────────────────────────────────────────

def test_criterion_a_task_submission_verified_contract(test_workspace, auth_client, monkeypatch):
    """A. Verifies task planning and execution contracts through FastAPI agent endpoints."""
    # Mock LLM generation to test deterministic API contract handling
    mock_plan = WorkspaceTaskPlan(
        task_id="task_studio_sub_01",
        objective="Inspect project structure and dependencies",
        workspace_path=str(test_workspace),
        steps=[
            TaskStep(
                step_id="step_inspect_01",
                tool_name="inspect_project_structure",
                arguments={"workspace_path": str(test_workspace)},
                explanation="Examine workspace layout and entry points",
                requires_approval=False,
            )
        ],
        status="PLANNED",
    )
    monkeypatch.setattr("backend.api.agent.generate_task_plan", lambda **kwargs: mock_plan)

    # 1. Plan submission
    res_plan = auth_client.post(
        "/api/agent/plan",
        json={"prompt": "Inspect project structure", "workspace_path": str(test_workspace)},
    )
    assert res_plan.status_code == 200
    plan_body = res_plan.json()
    assert plan_body["task_id"] == "task_studio_sub_01"
    assert plan_body["status"] == "PLANNED"
    assert len(plan_body["steps"]) == 1
    assert plan_body["steps"][0]["tool_name"] == "inspect_project_structure"

    # 2. Execution submission
    res_exec = auth_client.post(
        "/api/agent/execute",
        json={"task_id": "task_studio_sub_01"},
    )
    assert res_exec.status_code == 200
    exec_body = res_exec.json()
    assert exec_body["task_id"] == "task_studio_sub_01"
    assert exec_body["status"] == "COMPLETED"
    assert exec_body["steps"][0]["status"] == "SUCCEEDED"
    assert exec_body["steps"][0]["result"] is not None


# ─────────────────────────────────────────────────────────────────────────────
# Criterion B & J: Evidence Retrieval and Cross-Task Isolation
# ─────────────────────────────────────────────────────────────────────────────

def test_criterion_b_and_j_evidence_retrieval_and_isolation(test_workspace, auth_client):
    """B & J. Verifies that evidence is retrieved by task ID and multiple tasks do not leak evidence."""
    from backend.agent.coordinator import unified_task_coordinator

    # Task 1: Read a file
    env_1 = UnifiedTaskEnvelope(
        task_id="task_studio_ev_1",
        prompt="read file README.md",
        workspace_path=str(test_workspace),
    )
    rep_1 = unified_task_coordinator.coordinate_task(env_1)
    assert rep_1.status == "COMPLETED"

    # Task 2: Inspection
    env_2 = UnifiedTaskEnvelope(
        task_id="task_studio_ev_2",
        prompt="inspect project structure",
        workspace_path=str(test_workspace),
    )
    rep_2 = unified_task_coordinator.coordinate_task(env_2)
    assert rep_2.status == "COMPLETED"

    # Fetch evidence via API endpoint
    res_ev_1 = auth_client.get(f"/api/agent/unified/evidence/{rep_1.task_id}")
    assert res_ev_1.status_code == 200
    ev_data_1 = res_ev_1.json()
    assert ev_data_1["task_id"] == rep_1.task_id

    res_ev_2 = auth_client.get(f"/api/agent/unified/evidence/{rep_2.task_id}")
    assert res_ev_2.status_code == 200
    ev_data_2 = res_ev_2.json()
    assert ev_data_2["task_id"] == rep_2.task_id

    # Verify task isolation: task 1 evidence must not match task 2
    fact_types_1 = [e["fact_type"] for e in ev_data_1["evidence"]]
    fact_types_2 = [e["fact_type"] for e in ev_data_2["evidence"]]
    assert any("read_file" in ft for ft in fact_types_1)
    assert any("inspect_project_structure" in ft for ft in fact_types_2)
    assert not any("inspect_project_structure" in ft for ft in fact_types_1)


# ─────────────────────────────────────────────────────────────────────────────
# Criterion C, D & E: Approval Gate and Execution Resumption
# ─────────────────────────────────────────────────────────────────────────────

def test_criterion_c_d_e_approval_gate_lifecycle(test_workspace, auth_client, monkeypatch):
    """C, D & E. Verifies that sensitive operations do not execute before approval and resume after."""
    target_file = test_workspace / "src" / "new_module.py"
    assert not target_file.exists()

    # Plan a file creation step under REVIEW policy
    mock_plan = WorkspaceTaskPlan(
        task_id="task_studio_approval_01",
        objective="Create new_module.py with helper function",
        workspace_path=str(test_workspace),
        steps=[
            TaskStep(
                step_id="step_write_01",
                tool_name="create_file",
                arguments={"path": str(target_file), "content": "def helper(): return 42\n"},
                explanation="Write new helper module",
                requires_approval=True,
                status="PENDING",
            )
        ],
        status="PLANNED",
    )
    monkeypatch.setattr("backend.api.agent.generate_task_plan", lambda **kwargs: mock_plan)

    # 1. Plan task
    res_plan = auth_client.post(
        "/api/agent/plan",
        json={"prompt": "Create new_module.py", "workspace_path": str(test_workspace)},
    )
    assert res_plan.status_code == 200

    # 2. Execute task: must pause at AWAITING_APPROVAL under REVIEW policy
    res_exec = auth_client.post(
        "/api/agent/execute",
        json={"task_id": "task_studio_approval_01"},
    )
    assert res_exec.status_code == 200
    plan_paused = res_exec.json()
    assert plan_paused["status"] == "AWAITING_APPROVAL"
    assert plan_paused["steps"][0]["status"] == "AWAITING_APPROVAL"

    # CRITERION D: The file MUST NOT exist on disk prior to approval!
    assert not target_file.exists(), "Protected file must NOT be written before approval!"

    # 3. Approve step
    res_appr = auth_client.post(
        f"/api/agent/tasks/{plan_paused['task_id']}/approve",
        json={"step_id": "step_write_01"},
    )
    assert res_appr.status_code == 200
    plan_done = res_appr.json()
    assert plan_done["status"] == "COMPLETED"
    assert plan_done["steps"][0]["status"] == "SUCCEEDED"

    # CRITERION E: File must now exist with exact content!
    assert target_file.exists()
    assert target_file.read_text(encoding="utf-8") == "def helper(): return 42\n"


# ─────────────────────────────────────────────────────────────────────────────
# Criterion F: Honest Failed Command Reporting (No False Success)
# ─────────────────────────────────────────────────────────────────────────────

def test_criterion_f_command_failure_honest_exit_reporting(test_workspace, auth_client, monkeypatch):
    """F. Verifies that a failed command reports non-zero exit code and failure status honestly."""
    mock_plan = WorkspaceTaskPlan(
        task_id="task_studio_fail_cmd",
        objective="Run failing command",
        workspace_path=str(test_workspace),
        steps=[
            TaskStep(
                step_id="step_fail_cmd_01",
                tool_name="execute_command",
                arguments={"command": "python -c \"import sys; sys.stderr.write('Fatal Syntax Error\\n'); sys.exit(42)\"", "cwd": str(test_workspace)},
                explanation="Run command that triggers fatal error",
                requires_approval=True,
                status="PENDING",
            )
        ],
        status="PLANNED",
    )
    monkeypatch.setattr("backend.api.agent.generate_task_plan", lambda **kwargs: mock_plan)

    # 1. Plan
    auth_client.post("/api/agent/plan", json={"prompt": "Run failing command", "workspace_path": str(test_workspace)})

    # 2. Execute up to approval
    auth_client.post("/api/agent/execute", json={"task_id": "task_studio_fail_cmd"})

    # 3. Approve execution
    res_appr = auth_client.post(
        "/api/agent/tasks/task_studio_fail_cmd/approve",
        json={"step_id": "step_fail_cmd_01"},
    )
    assert res_appr.status_code == 200
    failed_plan = res_appr.json()

    # MUST report FAILED, not COMPLETED
    assert failed_plan["status"] == "FAILED"
    step_res = failed_plan["steps"][0]
    assert step_res["status"] == "FAILED"
    assert step_res["result"]["exit_code"] == 42
    assert "Fatal Syntax Error" in step_res["result"]["stderr"]


# ─────────────────────────────────────────────────────────────────────────────
# Criterion G: Unavailable Model Fails Closed (No Silent Substitution)
# ─────────────────────────────────────────────────────────────────────────────

def test_criterion_g_unavailable_model_fails_closed(test_workspace, auth_client):
    """G. Verifies that planning with an unavailable model returns explicit 422/503 without silent fallback."""
    res = auth_client.post(
        "/api/agent/plan",
        json={
            "prompt": "Inspect this project",
            "workspace_path": str(test_workspace),
            "model": "non_existent_hallucinated_model:99b",
        },
    )
    assert res.status_code in (422, 503)
    body = res.json()
    assert body["error"] is True
    assert body["code"] in ("CONFIGURED_MODEL_UNAVAILABLE", "OLLAMA_SERVICE_UNAVAILABLE", "MODEL_NOT_FOUND")
    assert "required_action" in body


# ─────────────────────────────────────────────────────────────────────────────
# Criterion H: Unauthorized Workspace Input Rejected
# ─────────────────────────────────────────────────────────────────────────────

def test_criterion_h_unauthorized_workspace_rejected(test_workspace, auth_client):
    """H. Verifies that unauthorized or outside-workspace paths are rejected with fail-closed security error."""
    # When workspace is authorized, accessing an outside folder fails with PATH_NOT_AUTHORIZED
    res_outside = auth_client.post(
        "/api/agent/tools/invoke",
        json={"tool_name": "list_directory", "arguments": {"path": "C:/Windows/System32"}},
    )
    assert res_outside.status_code in (400, 403)
    body_outside = res_outside.json()
    assert body_outside["error"] is True
    assert body_outside["code"] in ("PATH_NOT_AUTHORIZED", "SECURITY_CONTAINMENT_FAILED")

    # When no workspace is authorized, calls fail closed with NO_AUTHORIZED_WORKSPACE
    workspace_registry.clear()
    res_no_ws = auth_client.post(
        "/api/agent/tools/invoke",
        json={"tool_name": "list_directory", "arguments": {"path": "C:/temp"}},
    )
    assert res_no_ws.status_code in (400, 403)
    body_no_ws = res_no_ws.json()
    assert body_no_ws["error"] is True
    assert body_no_ws["code"] in ("NO_AUTHORIZED_WORKSPACE", "PATH_NOT_AUTHORIZED", "SECURITY_CONTAINMENT_FAILED")


# ─────────────────────────────────────────────────────────────────────────────
# Criterion I: Empty and Ambiguous Input Handling
# ─────────────────────────────────────────────────────────────────────────────

def test_criterion_i_empty_and_ambiguous_prompts(test_workspace, auth_client):
    """I. Verifies that empty prompt returns 422 and ambiguous prompt returns NEEDS_CLARIFICATION."""
    # 1. Empty prompt
    res_empty = auth_client.post(
        "/api/agent/plan",
        json={"prompt": "   ", "workspace_path": str(test_workspace)},
    )
    assert res_empty.status_code == 422
    assert res_empty.json()["code"] == "EMPTY_PROMPT"

    # 2. Ambiguous prompt through Unified Coordinator
    res_ambig = auth_client.post(
        "/api/agent/unified/task",
        json={"prompt": "fix the error", "workspace_path": str(test_workspace)},
    )
    assert res_ambig.status_code == 200
    report = res_ambig.json()
    assert report["status"] == "NEEDS_CLARIFICATION"
    assert report["clarification_needed"] is not None
    assert len(report["steps_completed"]) == 0


# ─────────────────────────────────────────────────────────────────────────────
# Criterion K: Inviolable App.jsx Frozen Section Hash
# ─────────────────────────────────────────────────────────────────────────────

def test_criterion_k_frozen_app_jsx_checksum():
    """K. Proves the Home view block of App.jsx matches the re-frozen SHA-256.

    Anchors on the home/preview view markers so line shifts cannot hide a
    content change; the check was re-frozen after the intentional redesign.
    """
    app_jsx_path = Path("src/App.jsx")
    assert app_jsx_path.exists(), "src/App.jsx must exist"
    text = app_jsx_path.read_text(encoding="utf-8")
    start_marker = "{/* VIEW 1: HOME (3-Column AI Data Science Workspace) */}"
    end_marker = "{/* VIEW 2: DATA GRID PREVIEW */}"
    home_block = text[text.index(start_marker):text.index(end_marker)]
    computed_sha = hashlib.sha256(home_block.encode("utf-8")).hexdigest()
    expected_sha = "fbb906caa6e76c3977da85c69ac1e0b9825b2ad6051a28d21d825cad14cf65ee"
    assert computed_sha == expected_sha, (
        f"Home view altered! Expected {expected_sha}, got {computed_sha}"
    )
