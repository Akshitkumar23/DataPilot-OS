from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_stdio_mcp_and_desktop_have_no_direct_popen():
    for relative in ("backend/agent/mcp_bridge.py", "backend/desktop/broker.py"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "subprocess.Popen(" not in text


def test_owned_helper_paths_use_windows_native_boundary():
    expected = {
        "backend/agent/subagent_runner.py": "run_trusted_helper",
        "backend/licensing/node_license.py": "run_trusted_helper",
    }
    for relative, marker in expected.items():
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "subprocess.run(" not in text
        assert marker in text


def test_legacy_generated_code_paths_are_explicitly_disabled():
    backend = (ROOT / "backend/execution/sandbox.py").read_text(encoding="utf-8")
    modules = (ROOT / "modules/execution_engine.py").read_text(encoding="utf-8")
    assert "self.production_enabled = False" in backend
    assert "if not self.production_enabled" in backend
    assert "OS_ISOLATION_REQUIRED" in modules


def test_ollama_does_not_spawn_unbrokered_daemon():
    text = (ROOT / "backend/intelligence/ollama_service.py").read_text(encoding="utf-8")
    assert "subprocess.Popen(" not in text

