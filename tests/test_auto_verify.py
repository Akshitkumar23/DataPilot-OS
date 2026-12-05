"""Adversarial tests for automatic post-edit test verification."""

from __future__ import annotations

import json
import types

import pytest

from backend.agent import auto_verify
from backend.agent import tools as agent_tools
from backend.agent.copilot_tools import CopilotToolCatalog, CopilotToolContext
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.core.dataset_registry import dataset_registry


@pytest.fixture(autouse=True)
def clean_state():
    workspace_registry.clear()
    dataset_registry.clear()
    yield
    workspace_registry.clear()
    dataset_registry.clear()


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ── Runner detection ─────────────────────────────────────────────────────────


def test_no_test_infrastructure_means_no_verification(tmp_path):
    _write(tmp_path / "app.py", "print('hi')\n")
    assert auto_verify.detect_test_command(str(tmp_path), [str(tmp_path / "app.py")]) is None
    assert auto_verify.run_auto_verification(str(tmp_path), [str(tmp_path / "app.py")]) is None


def test_pytest_detected_from_tests_directory(tmp_path):
    _write(tmp_path / "tests" / "test_ok.py", "def test_ok():\n    assert True\n")
    detected = auto_verify.detect_test_command(str(tmp_path), [str(tmp_path / "x.py")])
    assert detected is not None
    assert detected["runner"] == "pytest"


def test_pytest_detected_from_pyproject(tmp_path):
    _write(tmp_path / "pyproject.toml", "[tool.pytest.ini_options]\n")
    detected = auto_verify.detect_test_command(str(tmp_path), [str(tmp_path / "x.py")])
    assert detected is not None
    assert detected["runner"] == "pytest"


def test_npm_test_script_detected_for_js_changes(tmp_path):
    _write(tmp_path / "package.json", json.dumps({"scripts": {"test": "vitest run"}}))
    detected = auto_verify.detect_test_command(str(tmp_path), [str(tmp_path / "src" / "a.ts")])
    assert detected is not None
    assert detected["runner"] == "npm"
    assert detected["command"] == "npm test --silent"


def test_npm_watch_script_is_never_auto_run(tmp_path):
    _write(tmp_path / "package.json", json.dumps({"scripts": {"test": "vitest --watch"}}))
    assert auto_verify.detect_test_command(str(tmp_path), [str(tmp_path / "a.js")]) is None


def test_malformed_package_json_fails_closed(tmp_path):
    _write(tmp_path / "package.json", "{not json")
    assert auto_verify.detect_test_command(str(tmp_path), [str(tmp_path / "a.js")]) is None


def test_js_change_does_not_run_python_suite(tmp_path):
    _write(tmp_path / "tests" / "test_ok.py", "def test_ok():\n    assert True\n")
    assert auto_verify.detect_test_command(str(tmp_path), [str(tmp_path / "a.ts")]) is None


def test_disabled_by_environment(tmp_path, monkeypatch):
    _write(tmp_path / "pytest.ini", "[pytest]\n")
    monkeypatch.setenv("DATAPILOT_AUTO_VERIFY", "0")
    assert auto_verify.run_auto_verification(str(tmp_path), [str(tmp_path / "a.py")]) is None


# ── Targeted test mapping ────────────────────────────────────────────────────


def test_edited_module_targets_matching_test_file(tmp_path):
    _write(tmp_path / "tests" / "test_alpha.py", "def test_a():\n    assert True\n")
    _write(tmp_path / "tests" / "test_beta.py", "def test_b():\n    assert True\n")
    targets = auto_verify._targeted_test_files(str(tmp_path), [str(tmp_path / "backend" / "alpha.py")])
    assert targets == ["tests/test_alpha.py"]


def test_edited_test_file_targets_itself(tmp_path):
    _write(tmp_path / "tests" / "test_gamma.py", "def test_g():\n    assert True\n")
    targets = auto_verify._targeted_test_files(str(tmp_path), [str(tmp_path / "tests" / "test_gamma.py")])
    assert targets == ["tests/test_gamma.py"]


def test_command_is_restricted_to_matched_tests(tmp_path, monkeypatch):
    _write(tmp_path / "tests" / "test_alpha.py", "def test_a():\n    assert True\n")
    _write(tmp_path / "tests" / "test_beta.py", "def test_b():\n    assert True\n")
    _write(tmp_path / "pytest.ini", "[pytest]\n")
    captured = {}

    def fake_execute(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(success=True, exit_code=0, output={"exit_code": 0, "output": "1 passed"})

    monkeypatch.setattr(agent_tools, "execute_command", fake_execute)
    workspace_registry.authorize_workspace(str(tmp_path))
    result = auto_verify.run_auto_verification(str(tmp_path), [str(tmp_path / "alpha.py")])

    assert result["passed"] is True
    assert "test_alpha.py" in captured["command"]
    assert "test_beta.py" not in captured["command"]
    assert captured["approval_token"].startswith("autoverify_")


def test_executor_exception_is_reported_not_raised(tmp_path, monkeypatch):
    _write(tmp_path / "pytest.ini", "[pytest]\n")

    def boom(**kwargs):
        raise RuntimeError("runner exploded")

    monkeypatch.setattr(agent_tools, "execute_command", boom)
    workspace_registry.authorize_workspace(str(tmp_path))
    result = auto_verify.run_auto_verification(str(tmp_path), [str(tmp_path / "a.py")])
    assert result["passed"] is False
    assert "runner exploded" in result["error"]


# ── Real subprocess verification ────────────────────────────────────────────


def test_real_passing_suite_is_reported_passed(tmp_path):
    _write(tmp_path / "pytest.ini", "[pytest]\n")
    _write(tmp_path / "tests" / "test_ok.py", "def test_ok():\n    assert 1 + 1 == 2\n")
    workspace_registry.authorize_workspace(str(tmp_path))

    result = auto_verify.run_auto_verification(str(tmp_path), [str(tmp_path / "module.py")])
    assert result is not None
    assert result["runner"] == "pytest"
    assert result["passed"] is True, result
    assert result["exit_code"] == 0
    assert result["duration_ms"] >= 0


def test_real_failing_suite_is_reported_as_data(tmp_path):
    _write(tmp_path / "pytest.ini", "[pytest]\n")
    _write(tmp_path / "tests" / "test_bad.py", "def test_bad():\n    assert 1 == 2\n")
    workspace_registry.authorize_workspace(str(tmp_path))

    result = auto_verify.run_auto_verification(str(tmp_path), [str(tmp_path / "module.py")])
    assert result is not None
    assert result["passed"] is False
    assert result["exit_code"] not in (0, None)
    assert result["summary"]


# ── Catalog integration ─────────────────────────────────────────────────────


def test_successful_patch_attaches_verification(tmp_path):
    _write(tmp_path / "pytest.ini", "[pytest]\n")
    _write(tmp_path / "tests" / "test_ok.py", "def test_ok():\n    assert True\n")
    _write(tmp_path / "module.py", "value = 1\n")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    catalog = CopilotToolCatalog()
    ctx = CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="verify-run")
    res = catalog.execute(
        "apply_file_patch",
        {"path": str(tmp_path / "module.py"), "new_content": "value = 2\n"},
        ctx,
    )
    assert res["ok"] is True, res
    observation = res["observation"]
    assert "verification" in observation, res
    assert observation["verification"]["passed"] is True
    assert observation["verification"]["runner"] == "pytest"


def test_command_tool_never_triggers_auto_verification(tmp_path):
    _write(tmp_path / "pytest.ini", "[pytest]\n")
    _write(tmp_path / "tests" / "test_ok.py", "def test_ok():\n    assert True\n")
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)

    catalog = CopilotToolCatalog()
    ctx = CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="cmd-run")
    res = catalog.execute("execute_command", {"command": "echo hello"}, ctx)
    assert res["ok"] is True, res
    assert "verification" not in res["observation"]
