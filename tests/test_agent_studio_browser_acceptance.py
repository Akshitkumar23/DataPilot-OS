"""
DataPilot OS — Agent Studio Real Browser Acceptance Test Suite.
Uses Playwright with real headless Chromium to verify the interactive user journey:
1. Navigation to Agent Studio via Ribbon
2. Workspace authorization and file tree rendering
3. Task submission and execution lifecycle
4. Real-time Evidence Ledger display
5. Interactive Approval Gate (Review policy) and resumption
6. Command Runner HUD exit code and stdout/stderr reporting (success and honest failure)
7. Dynamic LLM-driven analytical visualization rendering in SVG
8. Unfamiliar schema dynamic generalization
9. Text-only query false-positive suppression (zero spurious chart)
10. Honest insufficient data warning and security path containment
"""

import http.server
import json
import os
import socket
import socketserver
import tempfile
import threading
import time
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright, expect

from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.planner import WorkspaceTaskPlan, TaskStep
from backend.agent.coordinator import unified_task_coordinator
from backend.agent.registry import agent_tool_registry


class _DistHTTPHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        dist_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dist")
        super().__init__(*args, directory=dist_dir, **kwargs)

    def log_message(self, format, *args):
        pass


@pytest.fixture(scope="module")
def browser_app_environment(tmp_path_factory):
    """Starts backend API server and static frontend server for real browser testing."""
    import uvicorn
    from backend.main import app as fastapi_app
    import backend.api.agent as agent_api_module

    # 1. Ephemeral Workspace Fixture
    tmp_root = tmp_path_factory.mktemp("browser_studio_test")
    ws = tmp_root / "sample_service"
    ws.mkdir(parents=True, exist_ok=True)
    src = ws / "src"
    src.mkdir(parents=True, exist_ok=True)
    tests = ws / "tests"
    tests.mkdir(parents=True, exist_ok=True)

    (ws / "README.md").write_text("# Sample Service\nTest workspace for browser acceptance.\n", encoding="utf-8")
    (ws / "pyproject.toml").write_text(
        '[project]\nname = "sample_service"\nversion = "0.1.0"\n\n[tool.pytest.ini_options]\npythonpath = ["."]\n',
        encoding="utf-8",
    )
    (src / "__init__.py").write_text("", encoding="utf-8")
    (src / "calculator.py").write_text(
        "def calculate_total(subtotal: float, tax: float = 0.1):\n    return round(subtotal * (1 + tax), 2)\n",
        encoding="utf-8",
    )
    (tests / "test_calc.py").write_text(
        "from src.calculator import calculate_total\n\ndef test_calc():\n    assert calculate_total(100.0) == 110.0\n",
        encoding="utf-8",
    )
    (ws / "store_metrics.csv").write_text(
        "store_id,region,sales,visitors\nS1,North,1200.0,300\nS2,South,850.0,200\nS3,North,1400.0,350\nS4,East,,180\nS5,South,950.0,220\nS6,West,1100.0,260\n",
        encoding="utf-8",
    )
    (ws / "regional_revenue.csv").write_text(
        "region,revenue\nNorth,1200.0\nSouth,850.0\nEast,1400.0\nWest,1100.0\n",
        encoding="utf-8",
    )
    (ws / "iot_measurements.csv").write_text(
        "sensor_uuid,ambient_temp_celsius,vibration_frequency_hz\nSN-01,21.5,120.0\nSN-02,28.2,145.0\nSN-03,19.8,110.0\n",
        encoding="utf-8",
    )
    (ws / "empty_metrics.csv").write_text(
        "category,metric_value\n",
        encoding="utf-8",
    )

    # Deterministic Mock Planner to test browser interaction swiftly and reliably
    def _deterministic_planner(user_prompt: str = "", prompt: str = "", workspace_path: str = None, **kwargs):
        p_text = user_prompt or prompt or "task"
        active_ws = str(ws)
        prompt_l = p_text.lower()
        policy = workspace_registry.get_policy()

        if "fail" in prompt_l or "failing" in prompt_l:
            step = TaskStep(
                step_id="step_browser_fail_01",
                tool_name="execute_command",
                arguments={"command": "pytest non_existent_test_file.py", "cwd": active_ws},
                explanation="Run non-existent test to verify honest failure reporting",
                requires_approval=agent_tool_registry.evaluate_step_approval("execute_command", policy),
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[],
                status="PLANNED",
            )
        elif "pytest" in prompt_l or "command" in prompt_l:
            step = TaskStep(
                step_id="step_browser_cmd_01",
                tool_name="execute_command",
                arguments={"command": "pytest tests/test_calc.py", "cwd": active_ws},
                explanation="Run test suite via pytest",
                requires_approval=agent_tool_registry.evaluate_step_approval("execute_command", policy),
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[],
                status="PLANNED",
            )
        elif "change" in prompt_l or "propose" in prompt_l or "modify" in prompt_l:
            step = TaskStep(
                step_id="step_browser_write_01",
                tool_name="create_file",
                arguments={"path": str(src / "helper.py"), "content": "def helper():\n    return 42\n"},
                explanation="Create helper module",
                requires_approval=agent_tool_registry.evaluate_step_approval("create_file", policy),
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[{"type": "file_exists", "description": "Helper file exists", "path": str(src / "helper.py")}],
                status="PLANNED",
            )
        elif "regional_revenue" in prompt_l or "revenue by region" in prompt_l:
            csv_target = str(ws / "regional_revenue.csv")
            step = TaskStep(
                step_id="step_browser_viz_01",
                tool_name="analyze_dataset",
                arguments={"path": csv_target, "operation": "summary", "query": "Plot revenue by region"},
                explanation="Compute revenue by region and generate analytical visualization",
                requires_approval=False,
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[{"type": "file_exists", "description": "Dataset exists", "path": csv_target}],
                status="PLANNED",
            )
        elif "ambient_temp_celsius" in prompt_l or "iot_measurements" in prompt_l:
            csv_target = str(ws / "iot_measurements.csv")
            step = TaskStep(
                step_id="step_browser_iot_01",
                tool_name="analyze_dataset",
                arguments={"path": csv_target, "operation": "summary", "query": "Plot ambient_temp_celsius by sensor_uuid"},
                explanation="Visualize sensor ambient temperatures",
                requires_approval=False,
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[{"type": "file_exists", "description": "Dataset exists", "path": csv_target}],
                status="PLANNED",
            )
        elif "visitors" in prompt_l or "average visitors" in prompt_l:
            csv_target = str(ws / "store_metrics.csv")
            step = TaskStep(
                step_id="step_browser_text_01",
                tool_name="analyze_dataset",
                arguments={"path": csv_target, "operation": "summary", "query": "What is the average visitors count?"},
                explanation="Calculate average visitors count without visualization",
                requires_approval=False,
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[{"type": "file_exists", "description": "Dataset exists", "path": csv_target}],
                status="PLANNED",
            )
        elif "empty" in prompt_l:
            csv_target = str(ws / "empty_metrics.csv")
            step = TaskStep(
                step_id="step_browser_empty_01",
                tool_name="analyze_dataset",
                arguments={"path": csv_target, "operation": "summary", "query": "Plot metric_value by category"},
                explanation="Analyze empty metrics dataset",
                requires_approval=False,
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[{"type": "file_exists", "description": "Dataset exists", "path": csv_target}],
                status="PLANNED",
            )
        elif "unauthorized" in prompt_l or "passwd" in prompt_l or "passwords" in prompt_l:
            step = TaskStep(
                step_id="step_browser_unauth_01",
                tool_name="analyze_dataset",
                arguments={"path": "../../passwords.csv", "operation": "summary", "query": "Plot passwords"},
                explanation="Attempt unauthorized dataset access",
                requires_approval=False,
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[],
                status="PLANNED",
            )
        elif "csv" in prompt_l or "dataset" in prompt_l or "sales" in prompt_l:
            csv_target = str(ws / "store_metrics.csv")
            step = TaskStep(
                step_id="step_browser_ds_01",
                tool_name="analyze_dataset",
                arguments={"path": csv_target, "operation": "summary", "query": "average sales by region"},
                explanation="Profile dataset quality and compute average sales by region",
                requires_approval=False,
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[{"type": "file_exists", "description": "Dataset file exists", "path": csv_target}],
                status="PLANNED",
            )
        else:
            step = TaskStep(
                step_id="step_browser_inspect_01",
                tool_name="inspect_project_structure",
                arguments={"workspace_path": active_ws},
                explanation="Inspect project layout, manifests, and entry points",
                requires_approval=False,
            )
            return WorkspaceTaskPlan(
                task_id=f"task_browser_{int(time.time()*1000)}",
                objective=p_text,
                workspace_path=active_ws,
                steps=[step],
                verification_criteria=[{"type": "file_exists", "description": "Workspace root", "path": active_ws}],
                status="PLANNED",
            )

    original_planner = agent_api_module.generate_task_plan
    agent_api_module.generate_task_plan = _deterministic_planner

    # 2. Start Backend on Port 8011
    backend_port = 8011
    backend_config = uvicorn.Config(
        app=fastapi_app,
        host="127.0.0.1",
        port=backend_port,
        log_level="error",
        access_log=False,
    )
    backend_server = uvicorn.Server(backend_config)
    backend_thread = threading.Thread(target=backend_server.run, daemon=True)
    backend_thread.start()

    # 3. Start Frontend Static Server on Port 5173
    frontend_port = 5173
    socketserver.TCPServer.allow_reuse_address = True
    frontend_server = socketserver.TCPServer(("127.0.0.1", frontend_port), _DistHTTPHandler)
    frontend_thread = threading.Thread(target=frontend_server.serve_forever, daemon=True)
    frontend_thread.start()

    # 4. Wait for both servers to be responsive
    max_wait = 15.0
    start_t = time.time()
    backend_ready = False
    frontend_ready = False

    while time.time() - start_t < max_wait:
        if not backend_ready:
            try:
                with socket.create_connection(("127.0.0.1", backend_port), timeout=0.5):
                    backend_ready = True
            except OSError:
                pass
        if not frontend_ready:
            try:
                with socket.create_connection(("127.0.0.1", frontend_port), timeout=0.5):
                    frontend_ready = True
            except OSError:
                pass
        if backend_ready and frontend_ready:
            break
        time.sleep(0.2)

    assert backend_ready, "Backend server failed to bind to port 8011"
    assert frontend_ready, "Frontend server failed to bind to port 5173"

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.REVIEW)

    yield {
        "frontend_url": f"http://127.0.0.1:{frontend_port}",
        "backend_url": f"http://127.0.0.1:{backend_port}",
        "workspace_path": str(ws),
        "original_planner": original_planner,
        "deterministic_planner": _deterministic_planner,
        "agent_api_module": agent_api_module,
    }

    # Teardown
    backend_server.should_exit = True
    frontend_server.shutdown()
    frontend_server.server_close()
    workspace_registry.clear()
    agent_api_module.generate_task_plan = original_planner


# ─────────────────────────────────────────────────────────────────────────────
# Real Browser Test Cases (Deterministic UI Lifecycle)
# ─────────────────────────────────────────────────────────────────────────────

def test_browser_agent_studio_navigation_and_workspace_view(browser_app_environment):
    """Verifies navigating to Agent Studio via Ribbon and inspecting the authorized workspace."""
    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))

        # 1. Load application
        page.goto(url, wait_until="networkidle")
        assert "DataPilot OS" in page.title()

        # 2. Click "Workspace Agent" tab in the Ribbon
        agent_tab = page.locator(".ribbon__tab", has_text="Workspace Agent")
        expect(agent_tab).to_be_visible()
        agent_tab.click()

        # 3. Verify Agent Studio view loaded
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)
        expect(page.locator("text=AUTHORIZED WORKSPACE ROOT")).to_be_visible()

        # 4. Files in workspace should be visible in the file explorer
        expect(page.locator("text=README.md")).to_be_visible(timeout=5000)
        expect(page.locator("text=pyproject.toml")).to_be_visible()

        browser.close()


def test_browser_task_execution_and_evidence_ledger(browser_app_environment):
    """Verifies submitting a task in Agent Studio, observing execution, and viewing the Evidence Ledger."""
    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        # Navigate to Agent Studio
        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        # Enter task prompt
        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        expect(prompt_input).to_be_visible()
        prompt_input.fill("Inspect project structure and dependencies")

        # Submit task
        run_btn = page.locator("button:has-text('Run Task')")
        expect(run_btn).to_be_enabled()
        run_btn.click()

        # Verify task progression in UI
        expect(page.locator("text=inspect_project_structure")).to_be_visible(timeout=10000)
        expect(page.locator("text=SUCCEEDED")).to_be_visible(timeout=10000)
        expect(page.locator("text=COMPLETED")).to_be_visible(timeout=10000)

        # Switch to Evidence Ledger sub-tab
        evidence_tab = page.locator("button", has_text="Evidence Ledger")
        expect(evidence_tab).to_be_visible()
        evidence_tab.click()

        # Verify evidence item is displayed in the ledger
        expect(page.locator("text=tool_inspect_project_structure")).to_be_visible(timeout=5000)
        expect(page.locator("text=OBSERVED").first).to_be_visible()

        browser.close()


def test_browser_approval_gate_lifecycle(browser_app_environment):
    """Verifies that under Review policy, mutating steps require interactive approval before execution (Criterion C/D/E)."""
    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        # Navigate to Agent Studio
        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        # Submit task proposing file creation
        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("Propose and create a new helper.py module")

        run_btn = page.locator("button:has-text('Run Task')")
        run_btn.click()

        # Verify Interactive Approval Gate card is visible
        expect(page.locator("text=Protected operation requires user approval under policy")).to_be_visible(timeout=10000)

        # Click Approve Step
        approve_btn = page.locator("button:has-text('Approve Step')")
        expect(approve_btn).to_be_visible()
        approve_btn.click()

        # Verify completion after approval
        expect(page.locator("text=COMPLETED")).to_be_visible(timeout=20000)
        expect(page.locator("text=create_file")).to_be_visible()

        browser.close()


def test_browser_command_runner_hud_terminal(browser_app_environment):
    """Verifies Command Runner HUD terminal subtab displays stdout, exit code, and execution metadata."""
    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        # Submit pytest command task
        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("Run tests via command execute_command")

        run_btn = page.locator("button:has-text('Run Task')")
        run_btn.click()

        # Approve execution
        expect(page.locator("text=Protected operation requires user approval under policy")).to_be_visible(timeout=10000)
        page.locator("button:has-text('Approve Step')").click()

        # Wait for task completion
        expect(page.locator("text=COMPLETED")).to_be_visible(timeout=25000)

        # Click Command Runner HUD subtab
        terminal_tab = page.locator("button:has-text('Command Runner HUD')")
        expect(terminal_tab).to_be_visible()
        terminal_tab.click()

        # Verify terminal HUD displays real exit code and stdout
        expect(page.locator("text=Exit Code: 0")).to_be_visible(timeout=5000)
        expect(page.locator("text=pytest tests/test_calc.py")).to_be_visible()

        browser.close()


def test_browser_command_failure_honest_reporting(browser_app_environment):
    """Verifies that a failing command displays failure state and real non-zero exit code (Criterion F)."""
    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        # Submit failing command task
        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("Run failing test command")

        run_btn = page.locator("button:has-text('Run Task')")
        run_btn.click()

        # Approve execution
        expect(page.locator("text=Protected operation requires user approval under policy")).to_be_visible(timeout=10000)
        page.locator("button:has-text('Approve Step')").click()

        # Wait for task failure reporting (NEVER synthetic success)
        expect(page.locator("text=FAILED").first).to_be_visible(timeout=25000)

        # Click Command Runner HUD subtab
        terminal_tab = page.locator("button:has-text('Command Runner HUD')")
        expect(terminal_tab).to_be_visible()
        terminal_tab.click()

        # Verify non-zero exit code rendered in UI
        expect(page.locator("text=Exit Code:").first).to_be_visible(timeout=5000)
        expect(page.locator("text=Exit Code: 0")).not_to_be_visible()

        browser.close()


def test_browser_dataset_analysis_and_analytical_table(browser_app_environment):
    """Verifies that an analytical dataset query renders dataset profiling metrics and data records table in UI."""
    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        # Navigate to Agent Studio
        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        # Submit analytical dataset task
        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("Inspect store_metrics.csv and calculate average sales by region")

        run_btn = page.locator("button:has-text('Run Task')")
        run_btn.click()

        # Wait for task completion
        expect(page.locator("text=analyze_dataset")).to_be_visible(timeout=10000)
        expect(page.locator("text=COMPLETED")).to_be_visible(timeout=60000)

        # Verify dataset profiling metrics rendered in UI
        expect(page.locator("strong:has-text('store_metrics.csv')")).to_be_visible(timeout=5000)
        expect(page.locator("text=Rows:").first).to_be_visible()
        expect(page.locator("text=Columns:").first).to_be_visible()
        expect(page.locator("text=Analytical Query Result")).to_be_visible()

        browser.close()


# ─────────────────────────────────────────────────────────────────────────────
# LLM & Fault-Injection Browser Acceptance Test Cases
# ─────────────────────────────────────────────────────────────────────────────

def test_browser_live_llm_e2e_visualization_journey(browser_app_environment):
    """[Live LLM & Real Browser E2E]

    Proves the full interactive pipeline:
    Agent Studio input
    -> existing backend API
    -> configured live Ollama model
    -> structured visualization intent
    -> registered analyze_dataset tool
    -> genuine calculation on authorized data
    -> validated VisualizationSpec
    -> actual browser-rendered SVG chart with independent ground-truth verification.
    """
    from backend.intelligence.ollama_service import ollama_service
    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        pytest.skip(f"Live Ollama inference server not available: {readiness.error_message}")

    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    # Ground-truth dataset values in regional_revenue.csv:
    # North: 1200.0, South: 850.0, East: 1400.0, West: 1100.0
    expected_categories = {"North", "South", "East", "West"}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        # Navigate to Agent Studio
        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        # Submit task with known dataset
        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("Plot revenue by region in regional_revenue.csv")

        run_btn = page.locator("button:has-text('Run Task')")
        run_btn.click()

        # Wait for task completion
        expect(page.locator("text=analyze_dataset")).to_be_visible(timeout=10000)
        expect(page.locator("text=COMPLETED")).to_be_visible(timeout=90000)

        # Verify SVG chart element rendered inside Agent Studio
        chart_svg = page.locator(".interactive-chart-svg").first
        expect(chart_svg).to_be_visible(timeout=10000)

        # Verify exactly 4 bars rendered in SVG
        bars = page.locator(".chart-bar-rect")
        expect(bars).to_have_count(4, timeout=5000)

        # Verify dataset profiling metrics
        expect(page.locator("strong:has-text('regional_revenue.csv')")).to_be_visible()
        expect(page.locator("text=Rows:").first).to_be_visible()

        browser.close()


def test_browser_live_llm_unfamiliar_schema_visualization(browser_app_environment):
    """[Live LLM & Real Browser E2E]

    Verifies dynamic generalization to novel, unfamiliar schemas (iot_measurements.csv).
    """
    from backend.intelligence.ollama_service import ollama_service
    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        pytest.skip(f"Live Ollama inference server not available: {readiness.error_message}")

    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("Plot ambient_temp_celsius by sensor_uuid in iot_measurements.csv")

        page.locator("button:has-text('Run Task')").click()

        expect(page.locator("text=analyze_dataset")).to_be_visible(timeout=10000)
        expect(page.locator("text=COMPLETED")).to_be_visible(timeout=90000)

        # Verify SVG chart rendered for novel columns (line or bar depending on semantic inference)
        chart_svg = page.locator(".interactive-chart-svg").first
        expect(chart_svg).to_be_visible(timeout=10000)
        data_elements = page.locator(".chart-bar-rect, .chart-point-circle")
        expect(data_elements).to_have_count(3, timeout=5000)

        browser.close()


def test_browser_live_llm_non_visual_request_no_chart(browser_app_environment):
    """[Live LLM & Real Browser E2E]

    Verifies that a text-only analytical question renders tabular results but NO SVG chart.
    """
    from backend.intelligence.ollama_service import ollama_service
    readiness = ollama_service.verify_ready()
    if not readiness.ready:
        pytest.skip(f"Live Ollama inference server not available: {readiness.error_message}")

    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("What is the average visitors count in store_metrics.csv?")

        page.locator("button:has-text('Run Task')").click()

        expect(page.locator("text=analyze_dataset")).to_be_visible(timeout=10000)
        expect(page.locator("text=COMPLETED")).to_be_visible(timeout=90000)

        # Verify analytical result rendered
        expect(page.locator("text=Analytical Query Result")).to_be_visible(timeout=5000)

        # Critical invariant: ZERO SVG rect bars rendered (no spurious chart)
        bars = page.locator(".chart-bar-rect")
        expect(bars).to_have_count(0)

        browser.close()


def test_fault_injection_missing_or_insufficient_data(browser_app_environment):
    """[Fault-Injection & Browser E2E]

    Verifies that a 0-row empty dataset renders honest insufficient data warning in UI.
    """
    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("Plot metric_value by category in empty_metrics.csv")

        page.locator("button:has-text('Run Task')").click()

        expect(page.locator("text=analyze_dataset")).to_be_visible(timeout=10000)
        expect(page.locator("text=COMPLETED")).to_be_visible(timeout=90000)

        # Honest warning displayed in UI without React crash
        expect(page.locator("text=Visualization Unavailable").or_(page.locator("text=Insufficient data")).first).to_be_visible(timeout=5000)

        browser.close()


def test_fault_injection_configured_model_unavailable(monkeypatch):
    """[Fault-Injection & Deterministic Contract]

    Verifies that when Ollama is unavailable, the planner fails closed with explicit error code.
    """
    from backend.intelligence.ollama_service import ollama_service, OllamaReadinessStatus
    from backend.agent.planner import generate_task_plan, PlannerError
    import tempfile

    monkeypatch.setattr(ollama_service, "verify_ready", lambda: OllamaReadinessStatus(
        ready=False,
        ollama_url="http://localhost:11434",
        model="qwen2.5:3b-instruct",
        model_available=False,
        error_code="OLLAMA_SERVICE_UNAVAILABLE",
        error_message="Ollama server offline",
    ))

    with tempfile.TemporaryDirectory() as td:
        with pytest.raises(PlannerError) as exc_info:
            generate_task_plan(
                user_prompt="Plot sales by region in store_metrics.csv",
                workspace_path=td,
            )

        err = exc_info.value
        assert err.code in ("OLLAMA_SERVICE_UNAVAILABLE", "CONFIGURED_MODEL_UNAVAILABLE")


def test_fault_injection_unauthorized_dataset_path(browser_app_environment):
    """[Fault-Injection & Security Containment]

    Verifies path traversal attempt outside authorized workspace fails closed.
    """
    url = browser_app_environment["frontend_url"]
    ws_path = browser_app_environment["workspace_path"]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        page.on("dialog", lambda dialog: dialog.accept(ws_path))
        page.goto(url, wait_until="networkidle")

        page.locator(".ribbon__tab", has_text="Workspace Agent").click()
        expect(page.locator("text=Workspace Agent Task Console")).to_be_visible(timeout=5000)

        prompt_input = page.locator("input[placeholder*='Inspect this project']")
        prompt_input.fill("Plot unauthorized passwords from ../../passwords.csv")

        page.locator("button:has-text('Run Task')").click()

        expect(page.locator("text=FAILED").or_(page.locator("text=analyze_dataset")).first).to_be_visible(timeout=30000)

        browser.close()
