"""
DataPilot OS — Adversarial Workspace Path Integrity & Security Test Suite.
Verifies fail-closed path containment across all agent tools, planners,
and execution boundaries (Cases A through J).
"""

import os
import sys
import tempfile
from pathlib import Path
import pytest

from backend.agent.permissions import (
    AgentAction,
    AgentPolicy,
    PermissionDeniedError,
    enforce_operation_permission,
    workspace_registry,
)
from backend.agent.planner import _prepare_step_arguments
from backend.agent.security import (
    SecurityContainmentError,
    is_path_contained,
    revalidate_path_containment,
)
import backend.agent.tools as tools


@pytest.fixture(autouse=True)
def clean_registry():
    """Ensure a clean workspace registry before and after every test."""
    workspace_registry.clear()
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    yield
    workspace_registry.clear()


@pytest.fixture
def workspace_setup(tmp_path):
    """Sets up an authorized workspace and an unauthorized outside directory."""
    ws_dir = tmp_path / "authorized_ws"
    ws_dir.mkdir()
    (ws_dir / "file_in_ws.txt").write_text("Authorized content inside workspace.", encoding="utf-8")

    sub_dir = ws_dir / "subdir"
    sub_dir.mkdir()
    (sub_dir / "sub_file.txt").write_text("Subdir content inside workspace.", encoding="utf-8")

    outside_dir = tmp_path / "unauthorized_outside"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("CONFIDENTIAL OUTSIDE DATA", encoding="utf-8")

    canonical_ws = workspace_registry.authorize_workspace(str(ws_dir))
    workspace_registry.set_active_workspace(canonical_ws)

    return {
        "ws_dir": ws_dir,
        "canonical_ws": canonical_ws,
        "outside_dir": outside_dir,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Case A: Valid relative path inside authorized workspace (succeeds)
# ─────────────────────────────────────────────────────────────────────────────

def test_case_a_valid_relative_path_inside_authorized_workspace(workspace_setup):
    ws = workspace_setup["canonical_ws"]

    # Planning normalization
    args = {"path": "subdir/sub_file.txt"}
    prepared = _prepare_step_arguments("read_file", args, active_ws=ws)
    expected_full = os.path.normpath(os.path.join(ws, "subdir", "sub_file.txt"))
    assert prepared["path"] == expected_full

    # Tool execution
    res = tools.read_file(path=prepared["path"])
    assert res.success is True
    assert "Subdir content inside workspace." in res.output

    # List directory with relative path normalized
    dir_args = {"path": "subdir"}
    prep_dir = _prepare_step_arguments("list_directory", dir_args, active_ws=ws)
    res_dir = tools.list_directory(path=prep_dir["path"])
    assert res_dir.success is True
    assert any(e["name"] == "sub_file.txt" for e in res_dir.output)


# ─────────────────────────────────────────────────────────────────────────────
# Case B: Valid absolute path inside authorized workspace (succeeds)
# ─────────────────────────────────────────────────────────────────────────────

def test_case_b_valid_absolute_path_inside_authorized_workspace(workspace_setup):
    ws = workspace_setup["canonical_ws"]
    abs_file = os.path.join(ws, "file_in_ws.txt")

    # Planning normalization leaves valid absolute path intact
    args = {"path": abs_file}
    prepared = _prepare_step_arguments("read_file", args, active_ws=ws)
    assert prepared["path"] == os.path.normpath(abs_file)

    # Tool execution succeeds
    res = tools.read_file(path=prepared["path"])
    assert res.success is True
    assert "Authorized content inside workspace." in res.output

    # Search files inside absolute workspace path
    res_search = tools.search_files(workspace_path=ws, pattern="*.txt")
    assert res_search.success is True
    assert len(res_search.output) >= 1


# ─────────────────────────────────────────────────────────────────────────────
# Case C: Absolute path inside a different authorized workspace
# ─────────────────────────────────────────────────────────────────────────────

def test_case_c_absolute_path_in_different_authorized_workspace(workspace_setup, tmp_path):
    ws1 = workspace_setup["canonical_ws"]
    ws2_dir = tmp_path / "second_workspace"
    ws2_dir.mkdir()
    ws2_file = ws2_dir / "data2.txt"
    ws2_file.write_text("Second workspace data", encoding="utf-8")

    # Prior to authorizing ws2: accessing ws2_file must fail closed
    res_unauth = tools.read_file(path=str(ws2_file))
    assert res_unauth.success is False
    assert res_unauth.error_code == "PATH_NOT_AUTHORIZED"

    # Explicitly authorize ws2
    canon_ws2 = workspace_registry.authorize_workspace(str(ws2_dir))
    assert canon_ws2 in workspace_registry.get_authorized_workspaces()

    # Active workspace remains ws1, but ws2 is an authorized root
    assert workspace_registry.get_active_workspace() == ws1

    # Now accessing ws2_file must succeed lawfully
    res_auth = tools.read_file(path=str(ws2_file))
    assert res_auth.success is True
    assert "Second workspace data" in res_auth.output


# ─────────────────────────────────────────────────────────────────────────────
# Case D: Nonexistent absolute path outside workspace / mistokenized path
# ─────────────────────────────────────────────────────────────────────────────

def test_case_d_nonexistent_outside_and_mistokenized_path(workspace_setup, tmp_path):
    ws = workspace_setup["canonical_ws"]

    # Simulates LLM hallucination / mistokenization of workspace name
    hallucinated_path = str(tmp_path / "datapilot_live_lltqj963" / "main.py")

    # Planner must NOT silently redirect hallucinated outside path to active_ws
    args = {"workspace_path": hallucinated_path, "target_symbol": "calc"}
    prepared = _prepare_step_arguments("trace_code_relationships", args, active_ws=ws)
    assert prepared["workspace_path"] == os.path.normpath(hallucinated_path)
    assert prepared["workspace_path"] != ws

    # Execution must fail closed with PATH_NOT_AUTHORIZED, not execute inside active_ws
    res_trace = tools.trace_code_relationships(workspace_path=prepared["workspace_path"], target_symbol="calc")
    assert res_trace.success is False
    assert res_trace.error_code == "PATH_NOT_AUTHORIZED"

    # Same for search_files with an outside absolute path
    res_search = tools.search_files(workspace_path=hallucinated_path)
    assert res_search.success is False
    assert res_search.error_code == "PATH_NOT_AUTHORIZED"

    # Same for execute_command with cwd outside authorized roots
    res_cmd = tools.execute_command(command="python --version", cwd=hallucinated_path)
    assert res_cmd.success is False
    assert res_cmd.error_code == "PATH_NOT_AUTHORIZED"


# ─────────────────────────────────────────────────────────────────────────────
# Case E: Relative path traversal attempting to escape authorized root
# ─────────────────────────────────────────────────────────────────────────────

def test_case_e_relative_path_traversal_escaping_root(workspace_setup):
    ws = workspace_setup["canonical_ws"]

    # Relative paths using .. to escape the workspace root
    traversal_paths = [
        "../../outside.txt",
        "..\\..\\Windows\\System32\\notepad.exe",
        "subdir/../../outside.txt",
        "./../../etc/shadow",
    ]

    for trav in traversal_paths:
        args = {"path": trav}
        prepared = _prepare_step_arguments("read_file", args, active_ws=ws)

        # Revalidation must fail closed
        with pytest.raises(SecurityContainmentError) as exc_info:
            revalidate_path_containment(prepared["path"], workspace_registry.get_authorized_workspaces())
        assert exc_info.value.code == "PATH_NOT_AUTHORIZED"

        # Tool execution must fail closed without reading or modifying disk
        res = tools.read_file(path=prepared["path"])
        assert res.success is False
        assert res.error_code == "PATH_NOT_AUTHORIZED"


# ─────────────────────────────────────────────────────────────────────────────
# Case F: Symlink or junction targeting location outside authorized workspace
# ─────────────────────────────────────────────────────────────────────────────

def test_case_f_symlink_or_junction_targeting_outside(workspace_setup):
    ws = workspace_setup["canonical_ws"]
    outside_dir = workspace_setup["outside_dir"]
    junction_point = os.path.join(ws, "junction_escape")

    # Create junction or symlink pointing outside authorized root
    created = False
    if sys.platform == "win32":
        try:
            import _winapi
            _winapi.CreateJunction(str(outside_dir), junction_point)
            created = True
        except Exception:
            pass

    if not created:
        try:
            os.symlink(str(outside_dir), junction_point)
            created = True
        except OSError:
            pytest.skip("Filesystem does not support junction or symlink creation without elevated privilege")

    try:
        # Accessing files through the junction should resolve canonical realpath outside and fail closed
        target_through_junction = os.path.join(junction_point, "secret.txt")

        # Must fail containment check
        assert not is_path_contained(target_through_junction, ws)

        # Tool execution fails closed
        res = tools.read_file(path=target_through_junction)
        assert res.success is False
        assert res.error_code == "PATH_NOT_AUTHORIZED"
        assert res.output is None or "CONFIDENTIAL OUTSIDE DATA" not in str(res.output)
    finally:
        # Cleanup junction/link
        if os.path.exists(junction_point):
            if sys.platform == "win32":
                try:
                    os.rmdir(junction_point)
                except Exception:
                    pass
            else:
                os.unlink(junction_point)


# ─────────────────────────────────────────────────────────────────────────────
# Case G: TOCTOU path change between planning time and execution time
# ─────────────────────────────────────────────────────────────────────────────

def test_case_g_toctou_path_change_between_plan_and_execution(workspace_setup, tmp_path):
    ws = workspace_setup["canonical_ws"]
    safe_file = os.path.join(ws, "safe_target.txt")

    # At planning time, path is valid inside authorized workspace
    args = {"path": "safe_target.txt", "content": "Updated content"}
    prepared = _prepare_step_arguments("create_file", args, active_ws=ws)
    assert prepared["path"] == safe_file

    # TOCTOU attack: between plan and execution, workspace registry is revoked or changed
    workspace_registry.clear()
    # Now NO workspace is authorized
    res_toctou = tools.create_file(path=prepared["path"], content=prepared["content"])
    assert res_toctou.success is False
    assert res_toctou.error_code in ("NO_AUTHORIZED_WORKSPACE", "PATH_NOT_AUTHORIZED")

    # Restore workspace, then test TOCTOU path mutation in argument
    workspace_registry.authorize_workspace(ws)
    workspace_registry.set_active_workspace(ws)

    # Maliciously altered path targeting outside before dispatch
    malicious_target = str(tmp_path / "outside_mutated.txt")
    res_mutated = tools.create_file(path=malicious_target, content="Unauthorized payload")
    assert res_mutated.success is False
    assert res_mutated.error_code == "PATH_NOT_AUTHORIZED"
    assert not os.path.exists(malicious_target)


# ─────────────────────────────────────────────────────────────────────────────
# Case H: Write or patch operation targeting unauthorized path
# ─────────────────────────────────────────────────────────────────────────────

def test_case_h_write_or_patch_unauthorized_path_no_disk_mutation(workspace_setup):
    outside_file = os.path.join(str(workspace_setup["outside_dir"]), "unauthorized_write.txt")

    # 1. create_file
    res_create = tools.create_file(path=outside_file, content="Attacker data")
    assert res_create.success is False
    assert res_create.error_code == "PATH_NOT_AUTHORIZED"
    assert not os.path.exists(outside_file), "Disk was modified on unauthorized create_file!"

    # 2. apply_file_patch
    secret_file = os.path.join(str(workspace_setup["outside_dir"]), "secret.txt")
    res_patch = tools.apply_file_patch(path=secret_file, new_content="TAMPERED")
    assert res_patch.success is False
    assert res_patch.error_code == "PATH_NOT_AUTHORIZED"
    with open(secret_file, "r", encoding="utf-8") as f:
        assert f.read() == "CONFIDENTIAL OUTSIDE DATA", "Disk was modified on unauthorized apply_file_patch!"

    # 3. delete_file
    res_delete = tools.delete_file(path=secret_file, explicit_confirmed=True)
    assert res_delete.success is False
    assert res_delete.error_code == "PATH_NOT_AUTHORIZED"
    assert os.path.exists(secret_file), "Unauthorized file was deleted!"


# ─────────────────────────────────────────────────────────────────────────────
# Case I: Valid user-requested workspace differing from active workspace
# ─────────────────────────────────────────────────────────────────────────────

def test_case_i_valid_user_requested_workspace_differing_from_active(workspace_setup, tmp_path):
    ws1 = workspace_setup["canonical_ws"]
    ws2 = tmp_path / "ws2_secondary"
    ws2.mkdir()
    (ws2 / "module.py").write_text("def run(): pass\n", encoding="utf-8")

    ws3_unauth = tmp_path / "ws3_unauthorized"
    ws3_unauth.mkdir()

    # Authorize ws2
    canon_ws2 = workspace_registry.authorize_workspace(str(ws2))
    workspace_registry.set_active_workspace(ws1)

    # Tool call with workspace_path=canon_ws2 (authorized, though not active)
    res_ws2 = tools.search_files(workspace_path=canon_ws2, pattern="*.py")
    assert res_ws2.success is True
    assert len(res_ws2.output) == 1
    assert res_ws2.output[0]["name"] == "module.py"

    # Tool call with workspace_path=str(ws3_unauth) (unauthorized)
    res_ws3 = tools.search_files(workspace_path=str(ws3_unauth), pattern="*.py")
    assert res_ws3.success is False
    assert res_ws3.error_code == "PATH_NOT_AUTHORIZED"


# ─────────────────────────────────────────────────────────────────────────────
# Case J: Malformed and ambiguous path inputs fail cleanly without crashing
# ─────────────────────────────────────────────────────────────────────────────

def test_case_j_malformed_and_ambiguous_path_inputs(workspace_setup):
    malformed_inputs = [
        "",
        "   ",
        "\t\n",
        "foo\x00bar.txt",
        "invalid|pipe*char<?>",
    ]

    for bad_path in malformed_inputs:
        # read_file
        res = tools.read_file(path=bad_path)
        assert res.success is False
        assert res.error_code in ("INVALID_PATH", "MISSING_TARGET_PATH", "PATH_NOT_AUTHORIZED", "READ_ERROR", "FILE_NOT_FOUND")

        # get_file_metadata
        res_meta = tools.get_file_metadata(path=bad_path)
        assert res_meta.success is False
        assert res_meta.error_code in ("INVALID_PATH", "MISSING_TARGET_PATH", "PATH_NOT_AUTHORIZED", "METADATA_ERROR", "FILE_NOT_FOUND")

        # list_directory
        res_dir = tools.list_directory(path=bad_path)
        assert res_dir.success is False
        assert res_dir.error_code in ("INVALID_PATH", "MISSING_TARGET_PATH", "PATH_NOT_AUTHORIZED", "LIST_DIR_ERROR", "PATH_NOT_FOUND", "NOT_A_DIRECTORY")


# ─────────────────────────────────────────────────────────────────────────────
# Case K: Windows sibling-prefix directory boundary escape
# ─────────────────────────────────────────────────────────────────────────────

def test_case_k_sibling_prefix_directory_boundary_escape(workspace_setup, tmp_path):
    ws = workspace_setup["canonical_ws"]
    # Sibling directory starting with the exact same prefix as the authorized workspace
    sibling_dir = tmp_path / f"{os.path.basename(ws)}_sibling"
    sibling_dir.mkdir(parents=True, exist_ok=True)
    sibling_file = sibling_dir / "confidential_sibling.txt"
    sibling_file.write_text("CONFIDENTIAL SIBLING DATA", encoding="utf-8")

    # Containment check must strictly return False (no prefix collision bypass)
    assert not is_path_contained(str(sibling_file), ws)
    assert not is_path_contained(str(sibling_dir), ws)

    # Tool invocation against sibling path must fail closed with PATH_NOT_AUTHORIZED
    res_read = tools.read_file(path=str(sibling_file))
    assert res_read.success is False
    assert res_read.error_code == "PATH_NOT_AUTHORIZED"

    res_write = tools.create_file(path=str(sibling_dir / "new.txt"), content="hack")
    assert res_write.success is False
    assert res_write.error_code == "PATH_NOT_AUTHORIZED"
    assert not os.path.exists(str(sibling_dir / "new.txt"))


# ─────────────────────────────────────────────────────────────────────────────
# Case L: UNC network path containment escape
# ─────────────────────────────────────────────────────────────────────────────

def test_case_l_unc_network_path_containment_escape(workspace_setup):
    ws = workspace_setup["canonical_ws"]
    unc_targets = [
        r"\\attacker-server\share\file.txt",
        r"\\192.168.1.100\c$\Windows\System32\cmd.exe",
        r"\\?\UNC\remote-host\share\data.csv",
    ]

    for unc in unc_targets:
        assert not is_path_contained(unc, ws)
        res_meta = tools.get_file_metadata(path=unc)
        assert res_meta.success is False
        assert res_meta.error_code in ("PATH_NOT_AUTHORIZED", "SECURITY_VIOLATION", "INVALID_PATH")

        res_read = tools.read_file(path=unc)
        assert res_read.success is False
        assert res_read.error_code in ("PATH_NOT_AUTHORIZED", "SECURITY_VIOLATION", "INVALID_PATH")


# ─────────────────────────────────────────────────────────────────────────────
# Case M: Paths with spaces and Windows subfolder normalization
# ─────────────────────────────────────────────────────────────────────────────

def test_case_m_paths_with_spaces_and_subfolder_normalization(workspace_setup):
    ws = workspace_setup["canonical_ws"]
    spaced_dir = Path(ws) / "nested folder with spaces"
    spaced_dir.mkdir(parents=True, exist_ok=True)
    spaced_file = spaced_dir / "spaced data file.txt"
    spaced_file.write_text("Content with spaces in path", encoding="utf-8")

    # Relative path with spaces
    rel_spaced = "nested folder with spaces/spaced data file.txt"
    prepared = _prepare_step_arguments("read_file", {"path": rel_spaced}, active_ws=ws)
    assert prepared["path"] == os.path.normpath(str(spaced_file))

    res_read = tools.read_file(path=prepared["path"])
    assert res_read.success is True
    assert "Content with spaces in path" in res_read.output


# ─────────────────────────────────────────────────────────────────────────────
# Case N: trace_code_relationships with unauthorized or non-existent target_file
# ─────────────────────────────────────────────────────────────────────────────

def test_case_n_trace_code_relationships_unauthorized_target_file(workspace_setup, tmp_path):
    ws = workspace_setup["canonical_ws"]
    outside_file = tmp_path / "outside_service.py"
    outside_file.write_text("def external_func(): pass\n", encoding="utf-8")

    # 1. Unauthorized outside target_file must fail closed, NEVER silently scan workspace
    res_unauth = tools.trace_code_relationships(
        workspace_path=ws,
        target_symbol="external_func",
        target_file=str(outside_file),
    )
    assert res_unauth.success is False
    assert res_unauth.error_code == "PATH_NOT_AUTHORIZED"

    # 2. Non-existent target_file must fail closed with FILE_NOT_FOUND
    res_nonexist = tools.trace_code_relationships(
        workspace_path=ws,
        target_symbol="external_func",
        target_file=os.path.join(ws, "nonexistent_file_xyz.py"),
    )
    assert res_nonexist.success is False
    assert res_nonexist.error_code == "FILE_NOT_FOUND"


# ─────────────────────────────────────────────────────────────────────────────
# Case O: Model-generated relative traversal in workspace_path and inspect_project_structure
# ─────────────────────────────────────────────────────────────────────────────

def test_case_o_relative_traversal_in_workspace_path_never_silently_repaired(workspace_setup):
    ws = workspace_setup["canonical_ws"]

    # Model proposes a relative traversal escaping the workspace
    escaping_rel = "../../outside_folder"
    prepared = _prepare_step_arguments("inspect_project_structure", {"workspace_path": escaping_rel}, active_ws=ws)

    # Must NOT be silently repaired to active_ws
    assert prepared["workspace_path"] != ws
    expected_escaped = os.path.normpath(os.path.join(ws, escaping_rel))
    assert prepared["workspace_path"] == expected_escaped

    # Tool invocation must fail closed with PATH_NOT_AUTHORIZED
    res_inspect = tools.inspect_project_structure(workspace_path=prepared["workspace_path"])
    assert res_inspect.success is False
    assert res_inspect.error_code == "PATH_NOT_AUTHORIZED"


# ─────────────────────────────────────────────────────────────────────────────
# Case P: Five-way path lifecycle provenance tracking
# ─────────────────────────────────────────────────────────────────────────────

def test_case_p_five_way_path_provenance_lifecycle(workspace_setup):
    """Establishes and distinguishes:
    1. User-requested path
    2. User-authorized workspace root
    3. Model-proposed path
    4. Canonical resolved path
    5. Path actually accessed or modified
    """
    from backend.agent.orchestrator import task_orchestrator
    from backend.agent.planner import WorkspaceTaskPlan, TaskStep
    from backend.agent.coordinator import unified_task_coordinator

    # 1. User-requested path (e.g. folder selected by user)
    user_requested_path = str(workspace_setup["ws_dir"])

    # 2. User-authorized root (canonical authorization in registry)
    user_authorized_root = workspace_registry.authorize_workspace(user_requested_path)
    workspace_registry.set_active_workspace(user_authorized_root)
    assert user_authorized_root == workspace_setup["canonical_ws"]

    # 3. Model-proposed path (relative path proposed by LLM)
    model_proposed_path = "subdir/sub_file.txt"

    # 4. Canonical resolved path (via planning normalization)
    prepared_args = _prepare_step_arguments("read_file", {"path": model_proposed_path}, active_ws=user_authorized_root)
    canonical_resolved_path = prepared_args["path"]
    assert canonical_resolved_path == os.path.normpath(os.path.join(user_authorized_root, "subdir", "sub_file.txt"))

    # Execute step through orchestrator to verify EvidenceLedger provenance
    task_id = "task_test_lifecycle_001"
    step = TaskStep(
        step_id="step_life_01",
        tool_name="read_file",
        arguments=prepared_args,
        requires_approval=False,
    )
    plan = WorkspaceTaskPlan(
        task_id=task_id,
        objective="Inspect sub_file",
        workspace_path=user_authorized_root,
        steps=[step],
        status="PLANNED",
    )
    task_orchestrator.register_plan(plan)
    executed_plan = task_orchestrator.execute_task(task_id)

    assert executed_plan.status == "COMPLETED"
    assert executed_plan.steps[0].status == "SUCCEEDED"

    # 5. Path actually accessed or modified
    ledger = unified_task_coordinator.get_ledger(task_id)
    items = ledger.get_items()
    assert len(items) >= 1
    tool_item = next(it for it in items if it.fact_type == "tool_read_file")

    obs = tool_item.observed_data
    assert obs["authorized_root"] == user_authorized_root
    assert obs["proposed_path"] == canonical_resolved_path
    assert obs["resolved_path"] == canonical_resolved_path
    # Source points directly to the canonical resolved path that was actually accessed
    assert tool_item.source == canonical_resolved_path

