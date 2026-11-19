"""Real-browser acceptance for the Home Copilot Plan/Act selector."""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
import threading
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright


REPO_ROOT = Path(__file__).resolve().parents[1]


class _DistHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(REPO_ROOT / "dist"), **kwargs)

    def log_message(self, _format, *_args):
        return


@pytest.fixture(scope="module")
def copilot_frontend_url() -> str:
    build = subprocess.run(
        ["npm.cmd", "run", "build"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert build.returncode == 0, f"Frontend build failed:\n{build.stdout}\n{build.stderr}"

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _DistHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_home_copilot_selector_controls_real_chat_request_payload(copilot_frontend_url: str) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        captured_payloads: list[dict] = []

        def fulfill_chat(route) -> None:
            payload = json.loads(route.request.post_data or "{}")
            captured_payloads.append(payload)
            if payload.get("mode") == "plan":
                response = {
                    "request_id": "browser-plan",
                    "status": "NEEDS_REVIEW",
                    "decision": "plan",
                    "phase": "PLAN_VALIDATION",
                    "response": "Plan prepared. Approval is required before execution.",
                    "plan": {
                        "mode": "plan",
                        "plan_id": "plan-browser-123",
                        "plan_version": 7,
                        "status": "needs_review",
                        "steps": [
                            {
                                "step_number": 1,
                                "step_name": "Clean missing net_value",
                                "description": "Apply the approved missing-value treatment.",
                                "action_type": "clean_data",
                                "parameters": {"column": "net_value", "method": "median"},
                                "side_effect_level": "modifies_data",
                                "expected_artifacts": ["dataset"],
                            }
                        ],
                        "approvals": [{"step_number": 1, "status": "required"}],
                        "artifacts": ["dataset"],
                    },
                    "result": {"response": "Plan prepared. Approval is required before execution."},
                }
            else:
                response = {
                    "request_id": "browser-act",
                    "status": "SUCCEEDED",
                    "decision": "execute",
                    "phase": "SUCCEEDED",
                    "result": {"response": "Approved plan executed."},
                }
            route.fulfill(status=200, content_type="application/json", body=json.dumps(response))

        page.route("**/api/chat", fulfill_chat)
        page.goto(copilot_frontend_url, wait_until="domcontentloaded")

        plan_button = page.get_by_role("button", name="plan", exact=True)
        act_button = page.get_by_role("button", name="act", exact=True)
        expect(plan_button).to_be_visible(timeout=10_000)
        expect(act_button).to_be_visible()
        expect(plan_button).to_have_attribute("aria-pressed", "true")
        expect(act_button).to_have_attribute("aria-pressed", "false")

        prompt = page.locator("input[placeholder^='Type any question']")
        prompt.fill("Plan a quality audit")
        with page.expect_request("**/api/chat") as planned_request:
            prompt.press("Enter")
        assert planned_request.value.post_data_json["mode"] == "plan"

        assistant_header = page.get_by_text("DataPilot DS Brain", exact=True).last
        assistant_message = assistant_header.locator("xpath=../..")
        expect(assistant_message.get_by_text("Plan review", exact=True)).to_be_visible(timeout=10_000)
        expect(assistant_message.get_by_text("NEEDS REVIEW", exact=False)).to_be_visible()
        expect(assistant_message.get_by_text("Clean missing net_value", exact=False)).to_be_visible()
        expect(assistant_message.get_by_text("Approval required for 1 step", exact=False)).to_be_visible()
        assert page.get_by_text("Phase: Workflow Complete", exact=True).count() == 0

        run_button = assistant_message.get_by_role("button", name="Run approved plan in Act mode")
        expect(run_button).to_be_visible()
        expect(run_button).to_be_enabled()
        with page.expect_request("**/api/chat") as acted_request:
            run_button.click()
        act_payload = acted_request.value.post_data_json
        assert act_payload["mode"] == "act"
        assert act_payload["plan_id"] == "plan-browser-123"
        assert act_payload["plan_version"] == 7
        assert act_payload["approval"] is True
        assert captured_payloads[-1] == act_payload

        browser.close()
