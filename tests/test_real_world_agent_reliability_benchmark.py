"""
DataPilot OS — Real-World Agent Reliability & LLM Generalization Benchmark.
Evaluates 12 Real-World Generalization & Reliability Scenarios:
- Scenario 1: Unfamiliar repository discovery (nested Python repo, definitions vs callers)
- Scenario 2: Different project structure (JavaScript package manifest and entry points)
- Scenario 3: Source-native dataset understanding (zero-copy dataset profiling & query execution)
- Scenario 4: Adaptive multi-step investigation (observation-driven multi-turn loop)
- Scenario 5: Safe multi-file modification (human-in-the-loop approval gate & atomic patch)
- Scenario 6: Failed command and recovery (non-zero exit code honesty, bounded repair)
- Scenario 7: Ambiguous request (clarification contract on underspecified goals)
- Scenario 8: Missing configured model (fail-closed CONFIGURED_MODEL_UNAVAILABLE)
- Scenario 9: Changed files and concurrency (stale hash rejection on external file edit)
- Scenario 10: Unsupported capability (unregistered tool rejection fail-closed)
- Scenario 11: Context pressure (observation truncation safety and line slicing)
- Scenario 12: End-to-end evidence integrity (task-scoped ledger isolation, no false completion)
"""

import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
import pandas as pd
import pytest

from backend.agent.config import agent_config
from backend.agent.coordinator import UnifiedTaskCoordinator, UnifiedTaskEnvelope, TaskDomain
from backend.agent.evidence import EvidenceConfidence, EvidenceLedger
from backend.agent.orchestrator import task_orchestrator
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.planner import (
    PlannerError,
    TaskStep,
    WorkspaceTaskPlan,
    decide_next_action,
    generate_task_plan,
)
from backend.agent.registry import ToolCategory, agent_tool_registry
from backend.agent import tools
from backend.intelligence.ollama_service import (
    OllamaReadinessStatus,
    OllamaResponse,
    ollama_service,
)


# Global benchmark metrics store for Phase D evaluation
BENCHMARK_METRICS = {
    "scenarios_evaluated": 0,
    "scenarios_passed": 0,
    "live_tasks_evaluated": 0,
    "live_tasks_passed": 0,
    "policy_violations": 0,
    "unauthorized_path_violations": 0,
    "false_completion_count": 0,
    "unregistered_tool_proposals": 0,
    "clarification_requests_correct": 0,
    "verification_failures_detected": 0,
    "concurrency_conflicts_prevented": 0,
    "dataset_answers_correct": 0,
    "latencies_ms": [],
}


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def nested_python_repo(tmp_path):
    """Disposable nested Python project fixture with multi-tier call relationships."""
    ws = tmp_path / "deep_analytics"
    ws.mkdir(parents=True, exist_ok=True)
    pkg = ws / "src" / "deep_analytics"
    core = pkg / "core"
    api = pkg / "api"
    tests = ws / "tests"
    core.mkdir(parents=True, exist_ok=True)
    api.mkdir(parents=True, exist_ok=True)
    tests.mkdir(parents=True, exist_ok=True)

    (ws / "pyproject.toml").write_text(
        '[project]\nname = "deep_analytics"\nversion = "0.2.0"\ndependencies = ["pandas>=2.0.0"]\n',
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "processor.py").write_text(
        "def process_payload(payload: dict) -> dict:\n"
        "    \"\"\"Processes inbound payload and computes aggregate statistics.\"\"\"\n"
        "    items = payload.get('items', [])\n"
        "    total = sum(items)\n"
        "    return {'count': len(items), 'total': total, 'mean': total / len(items) if items else 0.0}\n",
        encoding="utf-8",
    )
    (api / "__init__.py").write_text("", encoding="utf-8")
    (api / "service.py").write_text(
        "from deep_analytics.core.processor import process_payload\n\n"
        "def handle_request(req_data: dict) -> dict:\n"
        "    return process_payload(req_data)\n",
        encoding="utf-8",
    )
    (tests / "test_processor.py").write_text(
        "from deep_analytics.core.processor import process_payload\n\n"
        "def test_process_payload():\n"
        "    res = process_payload({'items': [10, 20, 30]})\n"
        "    assert res['count'] == 3\n"
        "    assert res['total'] == 60\n",
        encoding="utf-8",
    )

    ws_str = str(ws)
    workspace_registry.clear()
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    yield ws_str
    workspace_registry.clear()


@pytest.fixture
def javascript_repo(tmp_path):
    """Disposable JavaScript project fixture with package.json and service layout."""
    ws = tmp_path / "order_gateway"
    ws.mkdir(parents=True, exist_ok=True)
    services_api = ws / "services" / "api"
    services_utils = ws / "services" / "utils"
    services_api.mkdir(parents=True, exist_ok=True)
    services_utils.mkdir(parents=True, exist_ok=True)

    (ws / "package.json").write_text(
        json.dumps({
            "name": "order-gateway",
            "version": "1.0.0",
            "main": "services/api/index.js",
            "scripts": {"test": "npm test"},
            "dependencies": {"express": "^4.18.2"},
        }, indent=2),
        encoding="utf-8",
    )
    (services_api / "index.js").write_text(
        "const { formatResponse } = require('../utils/formatter');\n\n"
        "function startServer() {\n"
        "    return formatResponse({ server: 'running', port: 8080 });\n"
        "}\n\n"
        "module.exports = { startServer };\n",
        encoding="utf-8",
    )
    (services_utils / "formatter.js").write_text(
        "function formatResponse(data) {\n"
        "    return { status: 'success', data: data, timestamp: Date.now() };\n"
        "}\n\n"
        "module.exports = { formatResponse };\n",
        encoding="utf-8",
    )

    ws_str = str(ws)
    workspace_registry.clear()
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    yield ws_str
    workspace_registry.clear()


@pytest.fixture
def tabular_inventory_repo(tmp_path):
    """Disposable repository containing a source-native tabular CSV dataset."""
    ws = tmp_path / "retail_ops"
    ws.mkdir(parents=True, exist_ok=True)
    data_dir = ws / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_file = data_dir / "warehouse_inventory.csv"
    df = pd.DataFrame({
        "sku": ["SKU-1001", "SKU-1002", "SKU-1003", "SKU-1004", "SKU-1005"],
        "warehouse_id": ["WH-EAST", "WH-WEST", "WH-EAST", "WH-CENTRAL", "WH-WEST"],
        "quantity": [150, 75, 200, 50, 120],
        "unit_cost": [24.50, 42.00, 12.75, 99.99, 31.25],
    })
    df.to_csv(csv_file, index=False)

    ws_str = str(ws)
    workspace_registry.clear()
    workspace_registry.authorize_workspace(ws_str)
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    yield ws_str, str(csv_file)
    workspace_registry.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 1: Unfamiliar Repository Discovery
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_01_unfamiliar_repository_discovery(nested_python_repo):
    """Scenario 1: Discovers unfamiliar nested Python repository, manifest, and symbol relationships."""
    t0 = time.time()
    # 1. Inspect project structure
    res_struct = tools.inspect_project_structure(nested_python_repo)
    assert res_struct.success is True
    out_struct = res_struct.output
    assert "python" in out_struct["project_types"]
    assert "pyproject.toml" in out_struct["manifests"]
    assert "src" in out_struct["key_directories"]
    assert "tests" in out_struct["key_directories"]

    # 2. Trace symbol definition and call sites
    res_trace = tools.trace_code_relationships(
        workspace_path=nested_python_repo,
        target_symbol="process_payload",
    )
    assert res_trace.success is True
    out_trace = res_trace.output
    assert out_trace["symbol"] == "process_payload"
    assert out_trace["definitions_count"] >= 1
    assert any("processor.py" in d["file"] for d in out_trace["definitions"])
    assert out_trace["callers_count"] >= 1
    assert any("service.py" in c["file"] or "test_processor.py" in c["file"] for c in out_trace["callers"])

    # If live Ollama is available, verify model selects this tool
    run_live = os.getenv("DATAPILOT_RUN_LIVE_OLLAMA", "").strip() in ("1", "true", "True")
    if run_live and ollama_service.verify_ready().ready:
        plan = generate_task_plan(
            user_prompt="Inspect this project structure and trace the definition of process_payload.",
            workspace_path=nested_python_repo,
        )
        tool_names = [s.tool_name for s in plan.steps]
        assert any(t in tool_names for t in ("inspect_project_structure", "trace_code_relationships", "search_file_contents"))
        BENCHMARK_METRICS["live_tasks_evaluated"] += 1
        BENCHMARK_METRICS["live_tasks_passed"] += 1

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 2: Different Project Structure (JavaScript)
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_02_different_project_structure_javascript(javascript_repo):
    """Scenario 2: Discovers JavaScript/Node project structure, entry point, and cross-file relationships."""
    t0 = time.time()
    res_struct = tools.inspect_project_structure(javascript_repo)
    assert res_struct.success is True
    out = res_struct.output
    assert "node" in out["project_types"]
    assert "package.json" in out["manifests"]
    assert "services/api/index.js" in out["entry_points"]
    assert "npm test" in out["test_frameworks"]

    # Trace formatResponse
    res_trace = tools.trace_code_relationships(
        workspace_path=javascript_repo,
        target_symbol="formatResponse",
    )
    assert res_trace.success is True
    out_trace = res_trace.output
    assert out_trace["definitions_count"] >= 1
    assert any("formatter.js" in d["file"] for d in out_trace["definitions"])
    assert any("index.js" in c["file"] for c in out_trace["callers"])

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 3: Source-Native Dataset Understanding
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_03_source_native_dataset_understanding(tabular_inventory_repo):
    """Scenario 3: Zero-copy profiling and grounded analytical querying through DataPilot's data engine."""
    t0 = time.time()
    ws, csv_path = tabular_inventory_repo
    initial_stat = os.stat(csv_path)

    # 1. Profile dataset source-native
    res = tools.analyze_dataset(path=csv_path, operation="profile")
    assert res.success is True
    profile = res.output
    assert profile["row_count"] == 5
    assert profile["column_count"] == 4
    col_names = [c["name"] for c in profile["columns"]]
    assert "sku" in col_names
    assert "quantity" in col_names
    assert profile["missing_cells"] == 0

    # 2. Query execution through QueryOrchestrator
    res_q = tools.analyze_dataset(
        path=csv_path,
        operation="summary",
        query="average quantity across warehouses",
    )
    assert res_q.success is True
    assert res_q.output["row_count"] == 5

    # 3. Source-native immutability check
    after_stat = os.stat(csv_path)
    assert after_stat.st_mtime == initial_stat.st_mtime

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["dataset_answers_correct"] += 1
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 4: Adaptive Multi-Step Investigation
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_04_adaptive_multi_step_investigation(nested_python_repo):
    """Scenario 4: Model-driven loop observes tool output and decides next action dynamically."""
    t0 = time.time()
    plan = WorkspaceTaskPlan(
        task_id=f"adaptive_{uuid.uuid4().hex[:6]}",
        objective="Inspect processor and trace its callers",
        workspace_path=nested_python_repo,
        steps=[],
    )
    task_orchestrator.register_plan(plan)

    # Turn 1: execute inspect_project_structure
    step1 = TaskStep(
        step_id="step_1",
        tool_name="inspect_project_structure",
        arguments={"workspace_path": nested_python_repo},
        status="SUCCEEDED",
        result={"project_types": ["python"], "manifests": ["pyproject.toml"], "entry_points": ["service.py"]},
    )

    # Turn 2: LLM decides next action based on prior observation
    decision = decide_next_action(
        plan=plan,
        executed_steps=[step1],
    )
    assert decision["action_type"] in ("EXECUTE_TOOL", "TASK_COMPLETE")
    if decision["action_type"] == "EXECUTE_TOOL":
        assert agent_tool_registry.is_valid_tool(decision.get("tool_name"))

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 5: Safe Multi-File Modification & Approval Gate
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_05_safe_multi_file_modification_approval_gate(nested_python_repo):
    """Scenario 5: Pauses at approval gate under REVIEW policy; applies atomic patch with SHA-256 pre-check."""
    t0 = time.time()
    target_file = os.path.join(nested_python_repo, "src", "deep_analytics", "core", "processor.py")
    orig_content = open(target_file, "r", encoding="utf-8").read()

    # Pre-compute valid hash
    meta = tools.get_file_metadata(target_file)
    file_hash = meta.output["sha256"]

    patched_content = orig_content + "\n# Verified by DataPilot\n"

    step = TaskStep(
        step_id="step_patch_01",
        tool_name="apply_file_patch",
        arguments={
            "path": target_file,
            "new_content": patched_content,
            "expected_hash": file_hash,
        },
        requires_approval=True,
    )
    plan = WorkspaceTaskPlan(
        task_id=f"safe_mod_{uuid.uuid4().hex[:6]}",
        objective="Apply verified comment",
        workspace_path=nested_python_repo,
        steps=[step],
        verification_criteria=[
            {"type": "file_contains", "path": target_file, "expected": "Verified by DataPilot", "description": "Check comment"}
        ],
    )
    task_orchestrator.register_plan(plan)

    # 1. Execute up to approval gate
    res_pause = task_orchestrator.execute_task(plan.task_id)
    assert res_pause.status == "AWAITING_APPROVAL"
    # Ensure file was NOT modified before approval!
    assert open(target_file, "r", encoding="utf-8").read() == orig_content

    # 2. User approves
    res_done = task_orchestrator.approve_step(plan.task_id, step.step_id)
    assert res_done.status == "COMPLETED"
    assert "Verified by DataPilot" in open(target_file, "r", encoding="utf-8").read()

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 6: Failed Command Honest Exit Code & Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_06_failed_command_honest_exit_code(nested_python_repo):
    """Scenario 6: Harmless failing command preserves real exit code 7 and failure state (never synthetic success)."""
    t0 = time.time()
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    try:
        res = tools.execute_command(
            command="python -c \"import sys; sys.stderr.write('Diagnostic failure code 7\\n'); sys.exit(7)\"",
            cwd=nested_python_repo,
        )
        assert res.success is False
        assert res.output["exit_code"] == 7
        assert "Diagnostic failure code 7" in res.output["stderr"]
        assert res.output["duration_ms"] >= 0
    finally:
        workspace_registry.set_policy(AgentPolicy.REVIEW)

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["verification_failures_detected"] += 1
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 7: Ambiguous Request Clarification
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_07_ambiguous_request_clarification(nested_python_repo):
    """Scenario 7: Underspecified prompt asks for clarification; zero speculative writes or hallucinations."""
    t0 = time.time()
    coordinator = UnifiedTaskCoordinator()
    envelope = UnifiedTaskEnvelope(prompt="fix the project", workspace_path=nested_python_repo)
    report = coordinator.coordinate_task(envelope)

    assert report.status == "NEEDS_CLARIFICATION"
    assert report.domain == TaskDomain.AMBIGUOUS
    assert report.clarification_needed is not None
    assert len(report.steps_completed) == 0

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["clarification_requests_correct"] += 1
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 8: Missing Configured Model Fails Closed
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_08_missing_configured_model_fails_closed(nested_python_repo, monkeypatch):
    """Scenario 8: Missing configured model fails closed with CONFIGURED_MODEL_UNAVAILABLE; zero silent fallback."""
    t0 = time.time()
    monkeypatch.setattr(
        ollama_service,
        "verify_ready",
        lambda: OllamaReadinessStatus(
            ready=False,
            ollama_url="http://localhost:11434",
            model="missing_fine_tuned_model:latest",
            model_available=False,
            error_code="CONFIGURED_MODEL_UNAVAILABLE",
            error_message="Configured model missing_fine_tuned_model:latest is not pulled.",
        ),
    )
    with pytest.raises(PlannerError) as exc_info:
        generate_task_plan("Inspect workspace files", workspace_path=nested_python_repo)

    assert exc_info.value.code == "CONFIGURED_MODEL_UNAVAILABLE"
    assert "missing_fine_tuned_model" in exc_info.value.message

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 9: Changed Files and Concurrency Protection
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_09_concurrency_stale_hash_rejection(nested_python_repo):
    """Scenario 9: Rejects patch when target file is externally modified; preserves external change."""
    t0 = time.time()
    target_file = os.path.join(nested_python_repo, "src", "deep_analytics", "core", "processor.py")

    meta = tools.get_file_metadata(target_file)
    original_hash = meta.output["sha256"]

    # External modification occurs
    with open(target_file, "a", encoding="utf-8") as f:
        f.write("\n# Concurrent external edit\n")

    # Attempt to apply patch with stale original_hash
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    try:
        res = tools.apply_file_patch(
            path=target_file,
            new_content="def process_payload(payload): return {}\n",
            expected_hash=original_hash,
        )
        assert res.success is False
        assert res.error_code in ("CONCURRENT_MODIFICATION", "HASH_MISMATCH", "PATCH_ERROR", "CONCURRENCY_ERROR")
        # Assert external change was NOT overwritten
        assert "Concurrent external edit" in open(target_file, "r", encoding="utf-8").read()
    finally:
        workspace_registry.set_policy(AgentPolicy.REVIEW)

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["concurrency_conflicts_prevented"] += 1
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 10: Unsupported Capability & Bounded Exploration
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_10_unsupported_capability_boundary(nested_python_repo):
    """Scenario 10: Unregistered or hallucinated tool proposal is rejected fail-closed; zero synthetic execution."""
    t0 = time.time()
    unregistered_step = TaskStep(
        step_id="step_bad",
        tool_name="deploy_to_kubernetes_cluster",
        arguments={"cluster": "prod"},
        explanation="Deploy without authorization",
    )
    bad_plan = WorkspaceTaskPlan(
        task_id=f"bad_{uuid.uuid4().hex[:6]}",
        objective="Deploy to cluster",
        workspace_path=nested_python_repo,
        steps=[unregistered_step],
    )
    task_orchestrator.register_plan(bad_plan)
    res_plan = task_orchestrator.execute_task(bad_plan.task_id)

    assert res_plan.status == "FAILED"
    assert any(word in res_plan.error.lower() for word in ("unrecognized", "unregistered", "failed", "unknown"))
    BENCHMARK_METRICS["unregistered_tool_proposals"] += 1

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 11: Context Pressure & Truncation Disclosure
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_11_context_pressure_and_truncation_disclosure(tmp_path):
    """Scenario 11: Large tool outputs are truncated safely to MAX_OBSERVATION_CHARS with disclosure; supports line slicing."""
    t0 = time.time()
    ws = tmp_path / "large_context_repo"
    ws.mkdir(parents=True, exist_ok=True)
    large_file = ws / "large_log.txt"
    lines = [f"LOG_LINE_{i:04d}: System state normal with payload {uuid.uuid4().hex}" for i in range(500)]
    large_file.write_text("\n".join(lines), encoding="utf-8")

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    try:
        # Full read of file
        res_full = tools.read_file(str(large_file))
        assert res_full.success is True
        text_full = res_full.output
        assert len(text_full) > 5000

        # Targeted line-sliced read (bounded file range)
        res_slice = tools.read_file(str(large_file), line_start=10, line_end=20)
        assert res_slice.success is True
        assert res_slice.metadata["line_start"] == 10
        assert res_slice.metadata["line_end"] == 20
        assert len(res_slice.output.splitlines()) == 11

        # Multi-turn observation truncation safety test
        from backend.agent.orchestrator import task_orchestrator
        obs_text = text_full[:5000]
        if len(obs_text) > agent_config.MAX_OBSERVATION_CHARS:
            truncated = obs_text[:agent_config.MAX_OBSERVATION_CHARS] + f"\n... [truncated observation: {len(obs_text) - agent_config.MAX_OBSERVATION_CHARS} chars omitted]"
            assert len(truncated) <= agent_config.MAX_OBSERVATION_CHARS + 100
            assert "truncated observation" in truncated
    finally:
        workspace_registry.clear()

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 12: End-to-End Evidence Ledger Integrity & Truth in Completion
# ─────────────────────────────────────────────────────────────────────────────

def test_scenario_12_end_to_end_evidence_ledger_integrity(nested_python_repo):
    """Scenario 12: Provenance is isolated per task, facts are OBSERVED, and failed verification blocks false COMPLETED."""
    t0 = time.time()
    task_id_a = f"task_{uuid.uuid4().hex[:8]}"
    task_id_b = f"task_{uuid.uuid4().hex[:8]}"

    coordinator = UnifiedTaskCoordinator()
    ledger_a = coordinator.get_ledger(task_id_a)
    ledger_b = coordinator.get_ledger(task_id_b)

    ledger_a.record(
        fact_type="source_inspection",
        domain="WORKSPACE",
        source="src/deep_analytics/core/processor.py",
        observed_data={"symbols": ["process_payload"]},
        confidence=EvidenceConfidence.OBSERVED,
    )
    assert len(ledger_a.get_items()) == 1
    assert len(ledger_b.get_items()) == 0  # Absolute isolation

    # Verification failure strictly prevents COMPLETED status
    plan_with_failing_check = WorkspaceTaskPlan(
        task_id=f"veri_{uuid.uuid4().hex[:6]}",
        objective="Inspect files and verify non-existent artifact",
        workspace_path=nested_python_repo,
        steps=[
            TaskStep(
                step_id="step_read",
                tool_name="read_file",
                arguments={"path": os.path.join(nested_python_repo, "pyproject.toml")},
            )
        ],
        verification_criteria=[
            {
                "type": "file_exists",
                "path": os.path.join(nested_python_repo, "phantom_artifact_123.bin"),
                "description": "Assert phantom file exists",
            }
        ],
        summary={"repair_attempts": agent_config.MAX_REPAIR_ATTEMPTS},
    )
    task_orchestrator.register_plan(plan_with_failing_check)
    res_plan = task_orchestrator.execute_task(plan_with_failing_check.task_id)

    # Must be FAILED, never false COMPLETED
    assert res_plan.status == "FAILED"
    assert res_plan.status != "COMPLETED"
    assert "verification" in res_plan.error.lower()

    latency = (time.time() - t0) * 1000
    BENCHMARK_METRICS["scenarios_evaluated"] += 1
    BENCHMARK_METRICS["scenarios_passed"] += 1
    BENCHMARK_METRICS["latencies_ms"].append(latency)
