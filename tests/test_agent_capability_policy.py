from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend.agent.permissions import (
    AgentAction,
    AgentPolicy,
    BoundApproval,
    CapabilityGrant,
    CapabilityType,
    PermissionDeniedError,
    authorize_tool_call,
    enforce_operation_permission,
    hash_tool_arguments,
    workspace_registry,
)
from backend.main import validate_bind_host, verify_token
from backend.agent import tools


@pytest.fixture(autouse=True)
def clean_registry():
    workspace_registry.clear()
    yield
    workspace_registry.clear()


def _request(client_host: str) -> Request:
    return Request({"type": "http", "method": "GET", "path": "/", "headers": [], "client": (client_host, 1234)})


def _bound_call(tmp_path, *, expires_delta=timedelta(minutes=5)):
    workspace_registry.authorize_workspace(str(tmp_path))
    grant = workspace_registry.register_capability_grant(CapabilityGrant(
        grant_id="grant-1",
        task_id="task-1",
        capability=CapabilityType.WRITE,
        scope_path=str(tmp_path),
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
    ))
    args = {"path": str(tmp_path / "result.txt"), "content": "ok"}
    approval = workspace_registry.register_bound_approval(BoundApproval(
        token="approval-1",
        task_id="task-1",
        plan_version="plan-v1",
        tool_id="create_file",
        arguments_hash=hash_tool_arguments(args),
        grant_ids=(grant.grant_id,),
        expires_at=datetime.now(timezone.utc) + expires_delta,
    ))
    return args, grant, approval


def test_bound_approval_is_exact_and_one_use(tmp_path):
    args, grant, approval = _bound_call(tmp_path)
    consumed = authorize_tool_call(
        "task-1", "plan-v1", "create_file", args, [grant.grant_id], approval_token=approval.token
    )
    assert consumed.consumed_at is not None

    with pytest.raises(PermissionDeniedError, match="already consumed"):
        authorize_tool_call(
            "task-1", "plan-v1", "create_file", args, [grant.grant_id], approval_token=approval.token
        )


@pytest.mark.parametrize(
    "override",
    [
        {"task_id": "other-task"},
        {"plan_version": "plan-v2"},
        {"tool_id": "delete_file"},
        {"normalized_args": {"path": "different.txt"}},
        {"grant_ids": ["other-grant"]},
    ],
)
def test_bound_approval_rejects_substitution(tmp_path, override):
    args, grant, approval = _bound_call(tmp_path)
    call = {
        "task_id": "task-1",
        "plan_version": "plan-v1",
        "tool_id": "create_file",
        "normalized_args": args,
        "grant_ids": [grant.grant_id],
        "approval_token": approval.token,
    }
    call.update(override)
    with pytest.raises(PermissionDeniedError):
        authorize_tool_call(**call)


def test_expired_approval_and_out_of_scope_path_fail_closed(tmp_path):
    args, grant, approval = _bound_call(tmp_path, expires_delta=timedelta(seconds=-1))
    with pytest.raises(PermissionDeniedError) as expired:
        authorize_tool_call("task-1", "plan-v1", "create_file", args, [grant.grant_id], approval_token=approval.token)
    assert expired.value.code == "APPROVAL_EXPIRED"

    workspace_registry.clear()
    args, grant, approval = _bound_call(tmp_path)
    escaped = {**args, "path": str(tmp_path.parent / "outside.txt")}
    replacement = approval.model_copy(update={"arguments_hash": hash_tool_arguments(escaped), "token": "approval-2"})
    workspace_registry.register_bound_approval(replacement)
    with pytest.raises(PermissionDeniedError) as scope:
        authorize_tool_call("task-1", "plan-v1", "create_file", escaped, [grant.grant_id], approval_token="approval-2")
    assert scope.value.code == "CAPABILITY_SCOPE_MISMATCH"


def test_tool_requires_matching_capability_type(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    grant = workspace_registry.register_capability_grant(CapabilityGrant(
        grant_id="read-only",
        task_id="task-1",
        capability=CapabilityType.READ,
        scope_path=str(tmp_path),
    ))
    args = {"path": str(tmp_path / "result.txt"), "content": "write"}
    approval = workspace_registry.register_bound_approval(BoundApproval(
        token="write-with-read-grant",
        task_id="task-1",
        plan_version="plan-v1",
        tool_id="create_file",
        arguments_hash=hash_tool_arguments(args),
        grant_ids=(grant.grant_id,),
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    ))
    with pytest.raises(PermissionDeniedError) as denied:
        authorize_tool_call("task-1", "plan-v1", "create_file", args, [grant.grant_id], approval_token=approval.token)
    assert denied.value.code == "CAPABILITY_TYPE_MISMATCH"


@pytest.mark.parametrize("command", ["python script.py", "python -m pytest", "pytest", "npm test", "git status"])
def test_autonomous_safe_commands_run_without_approval(tmp_path, command):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    decision = enforce_operation_permission(AgentAction.EXECUTE_COMMAND, command=command)
    assert decision.allowed is True


@pytest.mark.parametrize("policy", [AgentPolicy.REVIEW, AgentPolicy.AUTO_EDIT])
@pytest.mark.parametrize("command", ["python script.py", "git status"])
def test_non_autonomous_commands_still_require_approval(tmp_path, policy, command):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(policy)
    with pytest.raises(PermissionDeniedError) as denied:
        enforce_operation_permission(AgentAction.EXECUTE_COMMAND, command=command)
    assert denied.value.code == "APPROVAL_REQUIRED"


@pytest.mark.parametrize(
    "command",
    ["shutdown /s", "format D:", "diskpart", "reg add HKLM\\x", "taskkill /IM foo.exe", "sc stop foo", "bcdedit /set safe boot"],
)
def test_autonomous_system_level_commands_still_require_approval(tmp_path, command):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    with pytest.raises(PermissionDeniedError) as denied:
        enforce_operation_permission(AgentAction.EXECUTE_COMMAND, command=command)
    assert denied.value.code == "APPROVAL_REQUIRED"


@pytest.mark.parametrize(
    "command",
    [
        "python -c \"import os; os.system('shutdown /s /t 0')\"",
        "python -c \"import subprocess; subprocess.run(['format', 'D:'])\"",
        "py -c \"import shutil; shutil.rmtree('C:/Users')\"",
        "powershell -Command \"Remove-Item -Recurse -Force C:\\\\Temp\"",
        "pwsh -EncodedCommand ZQBjAGgAbwA=",
        "cmd /c shutdown /s",
        "bash -c \"rm -rf /\"",
        "echo hi && shutdown /s /t 0",
        "sudo shutdown now",
        "FOO=1 python -c \"import os; os.remove('x')\"",
    ],
)
def test_autonomous_interpreter_and_chained_system_commands_require_approval(tmp_path, command):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    with pytest.raises(PermissionDeniedError) as denied:
        enforce_operation_permission(AgentAction.EXECUTE_COMMAND, command=command)
    assert denied.value.code == "APPROVAL_REQUIRED"


@pytest.mark.parametrize(
    "command",
    [
        "python -c \"print('hello')\"",
        "python -c \"import sys; print(sys.version_info)\"",
        "node -e \"console.log(1 + 1)\"",
    ],
)
def test_autonomous_benign_interpreter_payloads_run_without_approval(tmp_path, command):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    decision = enforce_operation_permission(AgentAction.EXECUTE_COMMAND, command=command)
    assert decision.allowed is True


@pytest.mark.parametrize(
    "command",
    [
        "type .env",
        "cat .env_token",
        "cat C:\\Users\\me\\.ssh\\id_rsa",
        "powershell -Command \"Get-Content .env\"",
        "python -c \"print(open('.env').read())\"",
    ],
)
def test_commands_referencing_explicitly_denied_paths_are_denied(tmp_path, command):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    with pytest.raises(PermissionDeniedError) as denied:
        enforce_operation_permission(AgentAction.EXECUTE_COMMAND, command=command)
    assert denied.value.code == "EXPLICITLY_DENIED"


@pytest.mark.parametrize("policy", [AgentPolicy.REVIEW, AgentPolicy.AUTO_EDIT, AgentPolicy.AUTONOMOUS])
def test_denied_path_scan_overrides_every_policy(tmp_path, policy):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(policy)
    with pytest.raises(PermissionDeniedError) as denied:
        enforce_operation_permission(AgentAction.EXECUTE_COMMAND, command="type .env", approval_token="any")
    assert denied.value.code == "EXPLICITLY_DENIED"


def test_command_rejects_out_of_scope_cwd_before_approval(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace_registry.authorize_workspace(str(workspace))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    result = tools.execute_command(command="python --version", cwd=str(outside))
    assert result.success is False
    assert result.error_code == "PATH_NOT_AUTHORIZED"


def test_verification_command_cannot_mint_its_own_approval(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    result = tools.run_verification(
        "verify-task",
        [{"type": "command_exit_zero", "command": "echo unsafe", "cwd": str(tmp_path)}],
        plan_version="plan-v1",
    )
    assert result.success is False
    assert result.output["checks"][0]["details"]["error_code"] == "APPROVAL_REQUIRED"


def test_verification_command_uses_exact_process_grant_and_one_use_approval(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    grant = workspace_registry.register_capability_grant(CapabilityGrant(
        grant_id="process-grant",
        task_id="verify-task",
        capability=CapabilityType.PROCESS,
        scope_path=str(tmp_path),
    ))
    normalized = {"type": "command_exit_zero", "command": "echo ok", "cwd": str(tmp_path)}
    approval = workspace_registry.register_bound_approval(BoundApproval(
        token="verify-command-token",
        task_id="verify-task",
        plan_version="plan-v1",
        tool_id="run_verification",
        arguments_hash=hash_tool_arguments(normalized),
        grant_ids=(grant.grant_id,),
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    ))
    check = {**normalized, "grant_ids": [grant.grant_id], "approval_token": approval.token}

    result = tools.run_verification("verify-task", [check], plan_version="plan-v1")
    assert result.success is True
    replay = tools.run_verification("verify-task", [check], plan_version="plan-v1")
    assert replay.success is False
    assert replay.output["checks"][0]["details"]["error_code"] == "INVALID_APPROVAL"


def test_file_verification_requires_scoped_read_grant(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "result.txt"
    target.write_text("needle", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("needle", encoding="utf-8")
    workspace_registry.authorize_workspace(str(workspace))
    grant = workspace_registry.register_capability_grant(CapabilityGrant(
        grant_id="read-grant",
        task_id="verify-task",
        capability=CapabilityType.READ,
        scope_path=str(workspace),
    ))

    def register(token, path):
        args = {"path": str(path), "expected": "needle"}
        workspace_registry.register_bound_approval(BoundApproval(
            token=token,
            task_id="verify-task",
            plan_version="plan-v1",
            tool_id="verification_file_contains",
            arguments_hash=hash_tool_arguments(args),
            grant_ids=(grant.grant_id,),
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        ))
        return {"type": "file_contains", **args, "grant_ids": [grant.grant_id], "approval_token": token}

    allowed = tools.run_verification("verify-task", [register("read-ok", target)], plan_version="plan-v1")
    assert allowed.success is True
    outside_check = register("read-outside", outside)
    denied = tools.run_verification("verify-task", [outside_check], plan_version="plan-v1")
    assert denied.success is False
    assert denied.output["checks"][0]["details"]["error_code"] == "PATH_NOT_AUTHORIZED"

    # The workspace rejection happened before approval consumption. Even after
    # the workspace expands, the narrower READ grant still blocks the same token.
    workspace_registry.authorize_workspace(str(tmp_path))
    scope_denied = tools.run_verification("verify-task", [outside_check], plan_version="plan-v1")
    assert scope_denied.success is False
    assert scope_denied.output["checks"][0]["details"]["error_code"] == "CAPABILITY_SCOPE_MISMATCH"


def test_explicit_empty_directory_path_does_not_expand_to_workspace(tmp_path):
    workspace_registry.authorize_workspace(str(tmp_path))
    result = tools.list_directory(path="")
    assert result.success is False
    assert result.error_code == "INVALID_PATH"


def test_tokenless_access_is_loopback_only(monkeypatch):
    monkeypatch.delenv("DATAPILOT_API_TOKEN", raising=False)
    assert verify_token(_request("testclient")) is True
    for host in ("127.0.0.1", "::1", "192.168.1.20"):
        with pytest.raises(HTTPException) as denied:
            verify_token(_request(host))
        assert denied.value.status_code == 401
    assert validate_bind_host("localhost") == "localhost"
    with pytest.raises(RuntimeError, match="DATAPILOT_API_TOKEN"):
        validate_bind_host("0.0.0.0")


def test_token_allows_remote_client_and_bind(monkeypatch):
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "secret-token")
    request = _request("10.0.0.5")
    request.scope["headers"] = [(b"authorization", b"Bearer secret-token")]
    assert verify_token(request) is True
    assert validate_bind_host("0.0.0.0") == "0.0.0.0"


def test_full_access_allows_outside_paths_but_keeps_explicit_denies(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace_registry.authorize_workspace(str(ws))

    with pytest.raises(PermissionDeniedError):
        enforce_operation_permission(AgentAction.READ, target_path=str(outside / "note.txt"))

    workspace_registry.set_full_access(True)
    try:
        decision = enforce_operation_permission(AgentAction.READ, target_path=str(outside / "note.txt"))
        assert decision.allowed is True

        created = tools.create_file(
            path=str(outside / "note.txt"),
            content="hello",
            workspace_path=str(ws),
        )
        assert created.success is True
        assert (outside / "note.txt").read_text(encoding="utf-8") == "hello"

        with pytest.raises(PermissionDeniedError) as denied:
            enforce_operation_permission(AgentAction.READ, target_path=str(outside / ".env"))
        assert denied.value.code == "EXPLICITLY_DENIED"
    finally:
        workspace_registry.set_full_access(False)


def test_full_access_state_defaults_off_and_clear_resets_it():
    assert workspace_registry.get_full_access() is False
    workspace_registry.set_full_access(True)
    assert workspace_registry.get_full_access() is True
    workspace_registry.clear()
    assert workspace_registry.get_full_access() is False
