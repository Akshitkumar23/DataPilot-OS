from pathlib import Path


def test_process_launch_is_centralized_in_windows_sandbox():
    root = Path(__file__).parents[1] / "backend" / "agent"
    offenders = []
    # MCP servers are separately configured extension processes, not Copilot
    # workspace commands; they remain behind their own allowlisted config gate.
    exceptions = {"windows_sandbox.py", "windows_native.py"}
    for path in root.glob("*.py"):
        if path.name in exceptions:
            continue
        text = path.read_text(encoding="utf-8")
        if "subprocess.Popen(" in text:
            offenders.append(path.name)
    assert offenders == []


def test_background_manager_requires_explicit_reduced_isolation(tmp_path, monkeypatch):
    from backend.agent import background_tasks

    monkeypatch.setattr(background_tasks.BackgroundTaskManager, "_resolve_workspace", lambda *_: (str(tmp_path), None, None))
    monkeypatch.setattr(background_tasks.BackgroundTaskManager, "_prepare_executable", lambda *_: ([__import__("sys").executable, "-V"], None, None))
    result = background_tasks.BackgroundTaskManager().start("python -V")
    assert result["ok"] is False
    assert result["error_code"] == "REDUCED_ISOLATION_APPROVAL_REQUIRED"
