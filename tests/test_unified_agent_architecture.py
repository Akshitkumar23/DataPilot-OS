"""
DataPilot OS — Unified Agent Architecture, Model Fallback Prevention & Integration Tests.
Validates:
1. Strict fail-closed model selection with zero silent fallbacks in OllamaService.
2. Unified domain determination (Workspace, Data Science, Coordinated, Ambiguous).
3. Cross-domain task coordination with EvidenceLedger fact tracking.
4. Unified capability catalog discovery across both registries.
5. Privacy-preserving evaluation telemetry logging with secret redaction.
6. Home Copilot remains the single Plan/Act entry point.
"""

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.agent.config import agent_config
from backend.agent.coordinator import (
    EVALUATION_LOG_PATH,
    TaskDomain,
    UnifiedTaskCoordinator,
    UnifiedTaskEnvelope,
    UnifiedTaskReport,
    is_telemetry_enabled,
    unified_task_coordinator,
)
from backend.core.dataset_registry import dataset_registry
from backend.agent.evidence import EvidenceConfidence, EvidenceLedger
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.intelligence.ollama_service import (
    OllamaModel,
    OllamaReadinessStatus,
    OllamaService,
    OllamaStatus,
    ollama_service,
)


@pytest.fixture
def test_workspace(tmp_path):
    orig_policy = workspace_registry.get_policy()
    orig_active = workspace_registry.get_active_workspace()
    ws = str(tmp_path)
    workspace_registry.authorize_workspace(ws)
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    sample_file = tmp_path / "hello.txt"
    sample_file.write_text("Hello from DataPilot Workspace!\n", encoding="utf-8")
    sample_csv = tmp_path / "sample.csv"
    sample_csv.write_text("id,val,category\n1,10.5,A\n2,20.0,B\n3,30.5,A\n", encoding="utf-8")
    try:
        yield ws
    finally:
        workspace_registry.revoke_workspace(ws)
        workspace_registry.set_policy(orig_policy)
        if orig_active and os.path.isdir(orig_active):
            workspace_registry.set_active_workspace(orig_active)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Model Fallback Elimination & Strict Readiness Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_ollama_configured_model_unavailable_fails_closed(monkeypatch):
    """Confirm that an unavailable configured model fails closed and never silently switches models."""
    service = OllamaService()
    monkeypatch.setattr(
        service,
        "detect_server",
        lambda: OllamaStatus(
            is_running=True,
            ollama_url="http://localhost:11434",
            available_models=[
                OllamaModel(name="qwen2.5:3b-instruct", size_gb=1.9),
                OllamaModel(name="llama3.2:3b", size_gb=2.0),
            ],
        ),
    )
    monkeypatch.setenv("OLLAMA_PLANNER_MODEL", "custom-missing-model:latest")

    readiness = service.verify_ready()
    assert readiness.ready is False
    assert readiness.error_code == "CONFIGURED_MODEL_UNAVAILABLE"
    assert "custom-missing-model:latest" in readiness.error_message
    assert "Available models" in readiness.error_message
    assert readiness.model == "custom-missing-model:latest"


def test_ollama_active_model_unavailable_fails_closed(monkeypatch):
    """Confirm that setting an unavailable active model fails closed."""
    service = OllamaService()
    monkeypatch.setattr(
        service,
        "detect_server",
        lambda: OllamaStatus(
            is_running=True,
            ollama_url="http://localhost:11434",
            available_models=[OllamaModel(name="qwen2.5:3b-instruct", size_gb=1.9)],
        ),
    )
    service._active_model = "absent-fine-tuned-model"
    readiness = service.verify_ready()
    assert readiness.ready is False
    assert readiness.error_code == "CONFIGURED_MODEL_UNAVAILABLE"
    assert "absent-fine-tuned-model" in readiness.error_message


def test_ollama_no_fallback_to_arbitrary_first_model(monkeypatch):
    """Confirm that when no compatible models exist, it rejects with OLLAMA_MODEL_NOT_FOUND instead of picking avail_names[0]."""
    service = OllamaService()
    monkeypatch.delenv("OLLAMA_PLANNER_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setattr(
        service,
        "detect_server",
        lambda: OllamaStatus(
            is_running=True,
            ollama_url="http://localhost:11434",
            available_models=[
                OllamaModel(name="random-unsupported-embedding:latest", size_gb=0.3),
            ],
        ),
    )
    readiness = service.verify_ready()
    assert readiness.ready is False
    assert readiness.error_code == "OLLAMA_MODEL_NOT_FOUND"
    assert readiness.model != "random-unsupported-embedding:latest"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Domain Determination Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_unified_domain_determination():
    coordinator = UnifiedTaskCoordinator()

    # Workspace tasks
    assert coordinator.determine_domain("List all files in the src directory") == TaskDomain.WORKSPACE
    assert coordinator.determine_domain("Read package.json and check scripts") == TaskDomain.WORKSPACE
    assert coordinator.determine_domain("Create file test_utils.py with helper code") == TaskDomain.WORKSPACE
    assert coordinator.determine_domain("Run pytest tests/test_agent.py and check exit code") == TaskDomain.WORKSPACE

    # Data Science tasks
    assert coordinator.determine_domain("Calculate mean, median and standard deviation of column price") == TaskDomain.DATA_SCIENCE
    assert coordinator.determine_domain("Show distribution histogram for sales", dataset_id="ds_123") == TaskDomain.DATA_SCIENCE
    assert coordinator.determine_domain("Run correlation matrix between age and income") == TaskDomain.DATA_SCIENCE
    assert coordinator.determine_domain("Find missing values and outliers in the dataset") == TaskDomain.DATA_SCIENCE

    # Coordinated tasks
    assert coordinator.determine_domain("Load data.csv from workspace, analyze columns and write summary report to report.md") == TaskDomain.COORDINATED
    assert coordinator.determine_domain("Analyze sales.parquet and write the findings to findings.txt in the workspace") == TaskDomain.COORDINATED

    # Ambiguous tasks
    assert coordinator.determine_domain("fix the error") == TaskDomain.AMBIGUOUS
    assert coordinator.determine_domain("make it work") == TaskDomain.AMBIGUOUS
    assert coordinator.determine_domain("update it") == TaskDomain.AMBIGUOUS
    assert coordinator.determine_domain("do it") == TaskDomain.AMBIGUOUS
    assert coordinator.determine_domain("clean") == TaskDomain.AMBIGUOUS


# ─────────────────────────────────────────────────────────────────────────────
# 3. Evidence Ledger Tests (REA Pattern Adaptation)
# ─────────────────────────────────────────────────────────────────────────────

def test_evidence_ledger_collection():
    ledger = EvidenceLedger("task_test_001")
    item1 = ledger.record(
        fact_type="file_sha256",
        domain="WORKSPACE",
        source="C:/workspace/data.csv",
        observed_data={"sha256": "abc12345"},
        confidence=EvidenceConfidence.OBSERVED,
    )
    item2 = ledger.record(
        fact_type="column_distribution",
        domain="DATA_SCIENCE",
        source="dataset:sales",
        observed_data={"mean": 42.0, "std": 5.2},
        confidence=EvidenceConfidence.DERIVED,
        limitations="Sample size n=100",
    )

    items = ledger.get_items()
    assert len(items) == 2
    assert items[0].confidence == EvidenceConfidence.OBSERVED
    assert items[1].confidence == EvidenceConfidence.DERIVED
    assert items[1].limitations == "Sample size n=100"

    exported = ledger.export_summary()
    assert len(exported) == 2
    assert exported[0]["fact_type"] == "file_sha256"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Unified Task Execution & Coordination Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_unified_ambiguous_request_handling():
    coordinator = UnifiedTaskCoordinator()
    envelope = UnifiedTaskEnvelope(
        prompt="fix the bug",
    )
    report = coordinator.coordinate_task(envelope)
    assert report.status == "NEEDS_CLARIFICATION"
    assert report.domain == TaskDomain.AMBIGUOUS
    assert report.clarification_needed is not None
    assert len(report.steps_completed) == 0


def test_unified_workspace_task_execution(test_workspace, monkeypatch):
    """Test unified coordinator routing a workspace task to workspace planner & orchestrator."""
    from backend.intelligence.ollama_service import OllamaResponse

    mock_plan = {
        "objective": "Read hello.txt",
        "is_ambiguous": False,
        "steps": [
            {
                "tool_name": "read_file",
                "arguments": {"path": os.path.join(test_workspace, "hello.txt")},
                "explanation": "Read greeting",
            }
        ],
        "verification_criteria": [
            {
                "type": "file_exists",
                "description": "File exists",
                "path": os.path.join(test_workspace, "hello.txt"),
            }
        ],
    }

    monkeypatch.setattr(
        ollama_service,
        "verify_ready",
        lambda: OllamaReadinessStatus(
            ready=True,
            ollama_url="http://localhost:11434",
            model="qwen2.5:3b-instruct",
            model_available=True,
        ),
    )
    monkeypatch.setattr(
        ollama_service,
        "structured_request",
        lambda req: OllamaResponse(
            success=True,
            content=json.dumps(mock_plan),
            parsed_json=mock_plan,
        ),
    )

    coordinator = UnifiedTaskCoordinator()
    envelope = UnifiedTaskEnvelope(
        prompt="Read file hello.txt in workspace",
        workspace_path=test_workspace,
    )
    orig_policy = workspace_registry.get_policy()
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    try:
        report = coordinator.coordinate_task(envelope)
    finally:
        workspace_registry.set_policy(orig_policy)

    assert report.domain == TaskDomain.WORKSPACE
    assert report.status == "COMPLETED"
    assert report.workspace_summary is not None
    assert len(report.steps_completed) == 1
    assert report.steps_completed[0]["tool_name"] == "read_file"
    assert len(report.evidence) >= 1


def test_workspace_process_verification_requires_caller_approval(test_workspace):
    """The orchestrator must never mint PROCESS approval for command verification."""
    from backend.agent.orchestrator import TaskOrchestrator
    from backend.agent.planner import WorkspaceTaskPlan

    plan = WorkspaceTaskPlan(
        objective="Verify a command",
        workspace_path=test_workspace,
        verification_criteria=[{
            "type": "command_exit_zero",
            "description": "Python is available",
            "command": "python --version",
            "cwd": test_workspace,
        }],
    )
    plan.summary["repair_attempts"] = agent_config.MAX_REPAIR_ATTEMPTS
    orchestrator = TaskOrchestrator()
    orchestrator.register_plan(plan)

    result = orchestrator.execute_task(plan.task_id)

    assert result.status == "FAILED"
    assert result.summary["checks_passed"][0]["details"]["error_code"] == "APPROVAL_REQUIRED"


def test_unified_capabilities_catalog():
    """Verify unified capability catalog includes both workspace and data science capabilities."""
    coordinator = UnifiedTaskCoordinator()
    catalog = coordinator.get_unified_capabilities()

    assert "workspace_capabilities" in catalog
    assert "data_science_capabilities" in catalog
    assert catalog["total_capabilities"] > 10

    ws_names = [t["name"] for t in catalog["workspace_capabilities"]]
    assert "read_file" in ws_names
    assert "apply_file_patch" in ws_names
    assert "execute_command" in ws_names

    ds_names = [s["name"] for s in catalog["data_science_capabilities"]]
    assert len(ds_names) > 0


def test_telemetry_disabled_by_default(tmp_path, monkeypatch):
    """Verify that evaluation telemetry is strictly disabled by default and writes no output."""
    monkeypatch.delenv("DATAPILOT_TELEMETRY_ENABLED", raising=False)
    assert not is_telemetry_enabled()

    log_path = tmp_path / "telemetry_test.jsonl"
    monkeypatch.setattr("backend.agent.coordinator.EVALUATION_LOG_PATH", str(log_path))

    coordinator = UnifiedTaskCoordinator()
    envelope = UnifiedTaskEnvelope(prompt="fix the bug")
    report = coordinator.coordinate_task(envelope)

    assert not log_path.exists()


def test_telemetry_invalid_values_remain_disabled(tmp_path, monkeypatch):
    """Verify that empty, malformed, or falsy values leave telemetry disabled."""
    log_path = tmp_path / "telemetry_invalid.jsonl"
    monkeypatch.setattr("backend.agent.coordinator.EVALUATION_LOG_PATH", str(log_path))

    coordinator = UnifiedTaskCoordinator()
    for invalid in ["", "0", "false", "no", "off", "2", "maybe", "ENABLED"]:
        monkeypatch.setenv("DATAPILOT_TELEMETRY_ENABLED", invalid)
        assert not is_telemetry_enabled()
        envelope = UnifiedTaskEnvelope(prompt="fix the bug")
        coordinator.coordinate_task(envelope)
        assert not log_path.exists()


def test_telemetry_explicit_opt_in_with_redaction(tmp_path, monkeypatch):
    """Verify that explicit opt-in writes telemetry records and scrubbed secrets."""
    log_path = tmp_path / "telemetry_enabled.jsonl"
    monkeypatch.setattr("backend.agent.coordinator.EVALUATION_LOG_PATH", str(log_path))
    monkeypatch.setenv("DATAPILOT_TELEMETRY_ENABLED", "true")
    assert is_telemetry_enabled()

    coordinator = UnifiedTaskCoordinator()
    secret_prompt = "Update config with sk-live-1234567890abcdef and password=SuperSecretPassword123"
    envelope = UnifiedTaskEnvelope(prompt=secret_prompt)
    report = coordinator.coordinate_task(envelope)

    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1

    record = json.loads(lines[0])
    assert record["task_id"] == report.task_id
    assert "sk-live-1234567890abcdef" not in record["prompt"]
    assert "SuperSecretPassword123" not in record["prompt"]
    assert "[REDACTED_API_KEY]" in record["prompt"] or "[REDACTED" in record["prompt"]
    assert record.get("label_status") == "unreviewed"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Coordinated Domain Integration Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_coordinated_domain_real_csv_integration(test_workspace, monkeypatch, tmp_path):
    """Real coordinated domain integration test: workspace CSV -> supported registration -> query -> report."""
    from modules.semantic_planner import SemanticPlanner

    # 1. Prepare representative CSV in workspace
    csv_path = Path(test_workspace) / "metrics.csv"
    csv_content = "id,val,category\n1,10.0,alpha\n2,20.0,beta\n3,30.0,alpha\n"
    csv_path.write_text(csv_content, encoding="utf-8")
    initial_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    # 2. Configure telemetry opt-in
    log_path = tmp_path / "coordinated_telemetry.jsonl"
    monkeypatch.setattr("backend.agent.coordinator.EVALUATION_LOG_PATH", str(log_path))
    monkeypatch.setenv("DATAPILOT_TELEMETRY_ENABLED", "1")

    # 3. Deterministic Ollama readiness & semantic plan for unit testing
    from backend.intelligence.ollama_service import OllamaReadinessStatus, ollama_service
    monkeypatch.setattr(
        ollama_service,
        "verify_ready",
        lambda: OllamaReadinessStatus(
            ready=True,
            ollama_url="http://localhost:11434",
            model="qwen2.5:7b-instruct",
            model_available=True,
        ),
    )
    monkeypatch.setattr(
        SemanticPlanner,
        "extract_semantic_intent",
        classmethod(lambda cls, *args, **kwargs: {"tool": "eda_data", "arguments": {"columns": ["val"]}}),
    )

    coordinator = UnifiedTaskCoordinator()
    from backend.api.datasets import issue_source_authorization
    envelope = UnifiedTaskEnvelope(
        prompt="Analyze metrics.csv in workspace and report summary statistics to summary.md",
        workspace_path=test_workspace,
        source_authorization=issue_source_authorization(str(csv_path))["source_authorization"],
    )

    # 4. Execute coordinated task
    report = coordinator.coordinate_task(envelope)

    # 5. Assertions
    assert report.domain == TaskDomain.COORDINATED
    assert report.status == "COMPLETED"
    assert report.workspace_summary is not None
    registered_ds_id = report.workspace_summary["source_dataset_registered"]
    assert registered_ds_id.startswith("ds_")

    # Registry verification
    entry = dataset_registry.get(registered_ds_id)
    assert entry is not None
    assert entry.is_source_native is True
    assert entry.source_storage == "source_native"
    assert entry.file_path == os.path.normpath(str(csv_path))
    assert entry.row_count == 3
    assert entry.column_count == 3

    # Query result verification
    assert report.data_science_summary is not None
    assert report.data_science_summary["result"] is not None

    # Evidence ledger verification
    evidence_types = [e["fact_type"] for e in report.evidence]
    assert "source_native_registration" in evidence_types
    assert "coordinated_ds_execution" in evidence_types

    # Source file immutability check
    after_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert after_sha == initial_sha, "Source CSV file was modified on disk!"

    # Zero copy to uploads check
    from backend.api.datasets import UPLOAD_DIR
    if os.path.exists(UPLOAD_DIR):
        upload_files = os.listdir(UPLOAD_DIR)
        assert "metrics.csv" not in upload_files

    # Telemetry logged check
    assert log_path.exists()
    assert len(log_path.read_text(encoding="utf-8").splitlines()) >= 1


def test_coordinated_domain_missing_file_fails_explicitly(test_workspace):
    """Verify that requesting a missing CSV fails explicitly without swallowing errors or continuing with dataset_id=None."""
    coordinator = UnifiedTaskCoordinator()
    envelope = UnifiedTaskEnvelope(
        prompt="Analyze non_existent_data.csv and write summary to report.md",
        workspace_path=test_workspace,
    )
    report = coordinator.coordinate_task(envelope)

    assert report.domain == TaskDomain.COORDINATED
    assert report.status == "FAILED"
    assert len(report.unresolved_errors) > 0
    assert "does not exist" in report.unresolved_errors[0]
    assert report.workspace_summary is None


def test_coordinated_domain_path_traversal_rejected(test_workspace):
    """Verify that path traversal in coordinated prompt is rejected by path containment."""
    coordinator = UnifiedTaskCoordinator()
    envelope = UnifiedTaskEnvelope(
        prompt="Analyze ../../outside_data.csv and write summary to report.md",
        workspace_path=test_workspace,
    )
    report = coordinator.coordinate_task(envelope)

    assert report.domain == TaskDomain.COORDINATED
    assert report.status == "FAILED"
    assert len(report.unresolved_errors) > 0
    assert "outside workspace root" in report.unresolved_errors[0]


# ─────────────────────────────────────────────────────────────────────────────
# 6. REST API Integration Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_unified_agent_api_routes(test_workspace, monkeypatch):
    """Test unified API endpoints via FastAPI test client."""
    client = TestClient(app)

    # 1. Capabilities endpoint
    res_cap = client.get("/api/agent/unified/capabilities")
    assert res_cap.status_code == 200
    data_cap = res_cap.json()
    assert "workspace_capabilities" in data_cap
    assert "data_science_capabilities" in data_cap

    # 2. Ambiguous task endpoint
    res_task = client.post("/api/agent/unified/task", json={"prompt": "fix error"})
    assert res_task.status_code == 200
    data_task = res_task.json()
    assert data_task["status"] == "NEEDS_CLARIFICATION"
    assert data_task["domain"] == "AMBIGUOUS"

    # 3. Evidence endpoint
    task_id = data_task["task_id"]
    res_evi = client.get(f"/api/agent/unified/evidence/{task_id}")
    assert res_evi.status_code == 200
    data_evi = res_evi.json()
    assert data_evi["task_id"] == task_id
    assert "evidence" in data_evi


# ─────────────────────────────────────────────────────────────────────────────
# 7. Home Copilot Integration Contract
# ─────────────────────────────────────────────────────────────────────────────

def test_home_copilot_is_single_plan_act_entry_point():
    """App wires Plan/Act through Home Copilot without reviving a parallel agent studio."""
    app_jsx_path = os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        "src",
        "App.jsx",
    )
    assert os.path.exists(app_jsx_path)
    with open(app_jsx_path, "r", encoding="utf-8") as f:
        app_source = f.read()

    assert "const handleSubmitQuery = async" in app_source
    assert "fetch(`${API}/api/chat`" in app_source
    assert "onSubmitQuery={handleSubmitQuery}" in app_source
    assert "structuredPayload?.plan_id" in app_source
    assert "structuredPayload?.plan_version" in app_source
    assert "structuredPayload?.approval" in app_source
    assert "<AgentStudio" not in app_source
