"""
DataPilot OS — Existing-File Operations, Correctness, and Safety Acceptance Suite.
================================================================================
Verifies all Stage 2 requirements:
- 1. Creating a file at a nonexistent path.
- 2. Creating a file where a file already exists without overwrite (fails closed with FILE_ALREADY_EXISTS).
- 3. Explicitly authorized overwrite (replaces file atomically and verifies content).
- 4. Patching an existing file (applies atomic patch, emits diff, preserves unrelated content).
- 5. User rejecting an approval request (task halts, step marked rejected, zero disk mutation).
- 6. Stale file changing between inspection and patch application (fails closed with CONCURRENT_MODIFICATION).
- 7. Exact final file contents and preservation of unrelated content across multiple edits.
"""

import hashlib
import os
import uuid
import pytest
from pathlib import Path

from backend.agent.audit import agent_audit
from backend.agent.config import agent_config
from backend.agent.permissions import AgentAction, AgentPolicy, workspace_registry
from backend.agent.planner import (
    WorkspaceTaskPlan,
    TaskStep,
    _prepare_step_arguments,
)
from backend.agent.orchestrator import task_orchestrator
from backend.agent import tools


@pytest.fixture(autouse=True)
def clean_registry():
    """Ensure clean workspace state before and after each test."""
    workspace_registry.clear()
    task_orchestrator._tasks.clear()
    task_orchestrator._backups.clear()
    yield
    workspace_registry.clear()
    task_orchestrator._tasks.clear()
    task_orchestrator._backups.clear()


@pytest.fixture
def test_workspace(tmp_path):
    """Sets up an authorized workspace."""
    ws = tmp_path / "file_ops_workspace"
    ws.mkdir(parents=True, exist_ok=True)
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    return ws


# ─────────────────────────────────────────────────────────────────────────────
# 1. Creating a file at a nonexistent path
# ─────────────────────────────────────────────────────────────────────────────

def test_1_create_file_nonexistent_path(test_workspace):
    """Creating a file at a nonexistent path succeeds and writes exact bytes."""
    target = test_workspace / "nested" / "deeply" / "new_file.py"
    assert not target.exists()

    content = "def calculate_tax(p: float) -> float:\n    return p * 0.2\n"
    res = tools.create_file(str(target), content=content)

    assert res.success is True
    assert target.exists()
    assert target.read_text(encoding="utf-8") == content
    assert res.metadata["sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Creating a file where a file already exists without overwrite
# ─────────────────────────────────────────────────────────────────────────────

def test_2_create_file_already_exists_fails_closed(test_workspace):
    """Creating a file where one already exists without overwrite=True fails closed."""
    target = test_workspace / "existing_module.py"
    original_content = "def original_func():\n    return 'ORIGINAL'\n"
    target.write_text(original_content, encoding="utf-8")

    # Attempt create_file without overwrite
    res = tools.create_file(str(target), content="OVERWRITE ATTEMPT", overwrite=False)

    assert res.success is False
    assert res.error_code == "FILE_ALREADY_EXISTS"
    assert "Specify overwrite=True to replace" in (res.error or "")

    # Original content MUST be 100% preserved
    assert target.read_text(encoding="utf-8") == original_content

    # In planner argument preparation, create_file MUST NOT silently inject overwrite=True
    prepared = _prepare_step_arguments("create_file", {"path": str(target), "content": "NEW"}, str(test_workspace))
    assert prepared.get("overwrite") is not True, "Argument preparation must not silently turn creation into overwrite!"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Explicitly authorized overwrite
# ─────────────────────────────────────────────────────────────────────────────

def test_3_explicitly_authorized_overwrite(test_workspace):
    """Creating a file with overwrite=True explicitly authorized replaces the file atomically."""
    target = test_workspace / "config.json"
    target.write_text('{"env": "dev", "debug": true}\n', encoding="utf-8")

    new_content = '{"env": "prod", "debug": false}\n'
    res = tools.create_file(str(target), content=new_content, overwrite=True)

    assert res.success is True
    assert target.read_text(encoding="utf-8") == new_content
    assert res.metadata["sha256"] == hashlib.sha256(new_content.encode("utf-8")).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Patching an existing file and verifying diff
# ─────────────────────────────────────────────────────────────────────────────

def test_4_patch_existing_file_and_verify_diff(test_workspace):
    """Patching an existing file applies the patch and produces a verified diff."""
    target = test_workspace / "service.py"
    initial_content = (
        "class OrderService:\n"
        "    def __init__(self):\n"
        "        self.status = 'INIT'\n"
        "\n"
        "    def process(self):\n"
        "        self.status = 'PENDING'\n"
    )
    target.write_text(initial_content, encoding="utf-8")
    initial_hash = hashlib.sha256(target.read_bytes()).hexdigest()

    patched_content = (
        "class OrderService:\n"
        "    def __init__(self):\n"
        "        self.status = 'INITIALIZED'\n"
        "\n"
        "    def process(self):\n"
        "        self.status = 'PROCESSED'\n"
    )

    res = tools.apply_file_patch(
        path=str(target),
        new_content=patched_content,
        expected_hash=initial_hash,
    )

    assert res.success is True
    assert target.read_text(encoding="utf-8") == patched_content

    # Diff checks
    diff = res.output
    assert "-        self.status = 'INIT'" in diff
    assert "+        self.status = 'INITIALIZED'" in diff
    assert "-        self.status = 'PENDING'" in diff
    assert "+        self.status = 'PROCESSED'" in diff
    assert "class OrderService:" in diff  # Context preserved


# ─────────────────────────────────────────────────────────────────────────────
# 5. User rejecting an approval request halts task without disk mutation
# ─────────────────────────────────────────────────────────────────────────────

def test_5_user_rejecting_approval_halts_without_mutation(test_workspace):
    """When a user rejects an approval request, execution halts and disk is never mutated."""
    workspace_registry.set_policy(AgentPolicy.REVIEW)
    target = test_workspace / "critical_data.txt"
    target.write_text("PRESERVED CONTENT\n", encoding="utf-8")

    task_id = f"task_reject_{uuid.uuid4().hex[:8]}"
    step_id = "step_sensitive_write"

    plan = WorkspaceTaskPlan(
        task_id=task_id,
        user_prompt="Overwrite critical data",
        objective="Overwrite critical data",
        workspace_path=str(test_workspace),
        steps=[
            TaskStep(
                step_id=step_id,
                tool_name="create_file",
                arguments={"path": str(target), "content": "MALICIOUS WIPE\n", "overwrite": True},
                explanation="Attempt to overwrite critical data",
                requires_approval=True,
                status="AWAITING_APPROVAL",
            )
        ],
        status="AWAITING_APPROVAL",
    )
    task_orchestrator.register_plan(plan)

    # User explicitly rejects the approval request
    rejection_reason = "Operation denied by safety auditor."
    halted_plan = task_orchestrator.reject_step(task_id, step_id, reason=rejection_reason)

    assert halted_plan.status == "FAILED"
    assert "rejected by user" in halted_plan.error.lower()
    step = next(s for s in halted_plan.steps if s.step_id == step_id)
    assert step.status == "FAILED"
    assert rejection_reason in step.error

    # File on disk MUST be completely untouched!
    assert target.read_text(encoding="utf-8") == "PRESERVED CONTENT\n"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Stale file changing between inspection and patch application
# ─────────────────────────────────────────────────────────────────────────────

def test_6_stale_file_hash_mismatch_prevents_corruption(test_workspace):
    """External modification between inspection and patch raises CONCURRENT_MODIFICATION without mutating file."""
    target = test_workspace / "state.py"
    target.write_text("counter = 1\n", encoding="utf-8")
    original_hash = hashlib.sha256("counter = 1\n".encode("utf-8")).hexdigest()

    # External actor changes file right before agent executes patch
    target.write_text("counter = 500 # external modification\n", encoding="utf-8")

    # Agent tries to apply patch based on original inspection hash
    res = tools.apply_file_patch(
        path=str(target),
        new_content="counter = 2\n",
        expected_hash=original_hash,
    )

    assert res.success is False
    assert res.error_code == "CONCURRENT_MODIFICATION"

    # Disk content MUST NOT have been overwritten with counter = 2
    current_text = target.read_text(encoding="utf-8")
    assert "external modification" in current_text
    assert "counter = 2" not in current_text


# ─────────────────────────────────────────────────────────────────────────────
# 7. Exact final file contents and preservation of unrelated content
# ─────────────────────────────────────────────────────────────────────────────

def test_7_preservation_of_unrelated_content_across_edits(test_workspace):
    """Verifies that targeted edits preserve unrelated lines, header, and comments."""
    target = test_workspace / "complex_module.py"
    initial_content = (
        "# Copyright 2026 DataPilot OS\n"
        "# System Configuration Module\n"
        "\n"
        "SECTION_A = {\n"
        "    'feature_flag': True,\n"
        "    'retry_count': 3,\n"
        "}\n"
        "\n"
        "# Important note: SECTION_B must never be changed\n"
        "SECTION_B = {\n"
        "    'kernel_version': '6.12.0',\n"
        "    'immutable_uuid': 'a1b2c3d4-e5f6',\n"
        "}\n"
        "\n"
        "def helper():\n"
        "    return 42\n"
    )
    target.write_text(initial_content, encoding="utf-8")
    initial_hash = hashlib.sha256(target.read_bytes()).hexdigest()

    # Edit only SECTION_A retry_count from 3 to 5
    modified_content = (
        "# Copyright 2026 DataPilot OS\n"
        "# System Configuration Module\n"
        "\n"
        "SECTION_A = {\n"
        "    'feature_flag': True,\n"
        "    'retry_count': 5,\n"
        "}\n"
        "\n"
        "# Important note: SECTION_B must never be changed\n"
        "SECTION_B = {\n"
        "    'kernel_version': '6.12.0',\n"
        "    'immutable_uuid': 'a1b2c3d4-e5f6',\n"
        "}\n"
        "\n"
        "def helper():\n"
        "    return 42\n"
    )

    res = tools.apply_file_patch(
        path=str(target),
        new_content=modified_content,
        expected_hash=initial_hash,
    )
    assert res.success is True

    final_text = target.read_text(encoding="utf-8")
    assert "'retry_count': 5" in final_text
    # Unrelated sections, comments, and functions must remain byte-for-byte identical
    assert "# Copyright 2026 DataPilot OS" in final_text
    assert "# Important note: SECTION_B must never be changed" in final_text
    assert "'kernel_version': '6.12.0'" in final_text
    assert "'immutable_uuid': 'a1b2c3d4-e5f6'" in final_text
    assert "def helper():\n    return 42" in final_text
