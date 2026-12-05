"""
Adversarial verification suite for DataPilot Copilot's enhanced capabilities:
- run_python (exact math/finance/stats/read-only DataFrame computation + strict AST sandbox)
- get_system_info (laptop OS/RAM/disk/CPU/folders without needing workspace)
- read_document (.pdf via PyMuPDF/pypdf, .xlsx sheets/rows, .parquet + containment check)
- create_directory (Plan-mode gating + Act-mode creation + traversal blocking)
- Tool selection & /api/chat unified routing for calculation/system queries
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.agent.copilot_tools import (
    CopilotToolCatalog,
    CopilotToolContext,
    select_copilot_tools,
)
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.main import app


def test_run_python_exact_calc_df_isolation_and_sandbox():
    catalog = CopilotToolCatalog()
    orig_df = pd.DataFrame({"revenue": [100.0, 150.0, 250.0], "cost": [40.0, 60.0, 100.0]})
    ctx = CopilotToolContext(mode="plan", df=orig_df.copy(deep=True))

    # 1. Complex math/finance calculation runs even in Plan mode (read_only)
    res_calc = catalog.execute(
        "run_python",
        {
            "code": (
                "import math\n"
                "principal = 10000\n"
                "rate = 0.08\n"
                "years = 5\n"
                "future_val = round(principal * math.pow(1 + rate, years), 2)\n"
                "profit_margin = round(((df['revenue'] - df['cost']).sum() / df['revenue'].sum()) * 100, 2)\n"
                "df['mutated'] = 999\n"
                "print('ok')\n"
                "{'future_val': future_val, 'profit_margin_pct': profit_margin}"
            )
        },
        ctx,
    )
    assert res_calc["ok"] is True
    assert res_calc["observation"]["result"]["future_val"] == 14693.28
    assert res_calc["observation"]["result"]["profit_margin_pct"] == 60.0
    assert "ok" in res_calc["observation"]["stdout"]
    # Caller DataFrame must remain untouched
    assert "mutated" not in ctx.df.columns
    assert list(ctx.df.columns) == ["revenue", "cost"]

    # 2. Hostile code injections fail closed
    for unsafe_code in (
        "import os\nos.listdir('.')",
        "from subprocess import Popen\nPopen(['whoami'])",
        "open('C:/Windows/System32/drivers/etc/hosts').read()",
        "''.__class__.__mro__",
        "__import__('os').system('echo pwn')",
    ):
        bad = catalog.execute("run_python", {"code": unsafe_code}, ctx)
        assert bad["ok"] is False
        assert bad["error_code"] == "UNSAFE_PYTHON_CODE"

    # 3. Syntax error surfaces cleanly for self-repair
    syn = catalog.execute("run_python", {"code": "def broken(:\n  pass"}, ctx)
    assert syn["ok"] is False
    assert syn["error_code"] == "PYTHON_SYNTAX_ERROR"


def test_get_system_info_without_workspace():
    catalog = CopilotToolCatalog()
    ctx = CopilotToolContext(mode="plan")
    res = catalog.execute("get_system_info", {"include_folders": True}, ctx)
    assert res["ok"] is True
    obs = res["observation"]
    assert obs["os"]
    assert isinstance(obs["cpu_count"], int) and obs["cpu_count"] >= 1
    assert isinstance(obs["disks"], list) and len(obs["disks"]) >= 1
    assert isinstance(obs["folders"], dict) and "desktop" in obs["folders"]
    if obs["memory"]:
        assert obs["memory"]["total_gb"] > 0


def test_read_document_xlsx_pdf_parquet_and_containment(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"%PDF-1.4\n")

    # Excel workbook
    xlsx_path = ws / "sales_q4.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        pd.DataFrame({"region": ["North", "South"], "sales": [120, 340]}).to_excel(
            writer, sheet_name="Summary", index=False
        )
        pd.DataFrame({"sku": ["A1", "B2"], "qty": [5, 9]}).to_excel(
            writer, sheet_name="Items", index=False
        )

    # Parquet file
    pq_path = ws / "metrics.parquet"
    pd.DataFrame({"metric": ["dau", "wau"], "val": [1000, 4500]}).to_parquet(pq_path, index=False)

    # PDF file via PyMuPDF (fitz)
    import fitz

    pdf_path = ws / "brief.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "DataPilot Q4 Revenue Summary: Total ARR 2.4M USD.")
    doc.save(str(pdf_path))
    doc.close()

    orig_policy = workspace_registry.get_policy()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)
    catalog = CopilotToolCatalog()
    ctx = CopilotToolContext(mode="plan", workspace_root=str(ws))

    try:
        res_xlsx = catalog.execute("read_document", {"path": "sales_q4.xlsx", "sheet_name": "Items"}, ctx)
        assert res_xlsx["ok"] is True
        obs_xlsx = res_xlsx["observation"]
        assert obs_xlsx["format"] == "xlsx"
        sheet_names = obs_xlsx.get("sheet_names") or (
            list(obs_xlsx["sheets"].keys()) if isinstance(obs_xlsx.get("sheets"), dict) else obs_xlsx.get("sheets")
        )
        assert sheet_names == ["Summary", "Items"]
        assert obs_xlsx["active_sheet"] == "Items"
        assert obs_xlsx["sample_rows"][0]["sku"] == "A1"

        res_pq = catalog.execute("read_document", {"path": "metrics.parquet"}, ctx)
        assert res_pq["ok"] is True
        assert res_pq["observation"]["format"] == "parquet"
        assert res_pq["observation"]["row_count"] == 2

        res_pdf = catalog.execute("read_document", {"path": "brief.pdf"}, ctx)
        assert res_pdf["ok"] is True
        assert res_pdf["observation"]["format"] == "pdf"
        assert res_pdf["observation"]["total_pages"] == 1
        assert "DataPilot Q4 Revenue Summary" in res_pdf["observation"]["pages"][0]["text"]

        # Out-of-workspace traversal must fail closed
        res_esc = catalog.execute("read_document", {"path": "../outside.pdf"}, ctx)
        assert res_esc["ok"] is False
        assert res_esc["error_code"] == "PATH_NOT_AUTHORIZED"
    finally:
        workspace_registry.revoke_workspace(str(ws))
        workspace_registry.set_policy(orig_policy)


def test_create_directory_plan_gate_and_act_execution(tmp_path: Path):
    ws = tmp_path / "ws_dirs"
    ws.mkdir()
    orig_policy = workspace_registry.get_policy()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTONOMOUS)
    catalog = CopilotToolCatalog()

    try:
        ctx_plan = CopilotToolContext(mode="plan", workspace_root=str(ws))
        gated = catalog.execute("create_directory", {"path": "reports/q4"}, ctx_plan)
        assert gated["ok"] is False
        assert gated["gated_in_plan"] is True

        ctx_act = CopilotToolContext(mode="act", workspace_root=str(ws))
        created = catalog.execute("create_directory", {"path": "reports/q4"}, ctx_act)
        assert created["ok"] is True
        assert (ws / "reports" / "q4").is_dir()
    finally:
        workspace_registry.clear()
        workspace_registry.set_policy(orig_policy)


def test_tool_selection_and_unified_chat_routing():
    calc_tools = select_copilot_tools(
        "calculate compound interest 15% over 4 years",
        has_dataset=False,
        has_workspace=False,
    )
    assert "run_python" in {t.name for t in calc_tools}

    sys_tools = select_copilot_tools(
        "check my laptop RAM and disk storage",
        has_dataset=False,
        has_workspace=False,
    )
    assert "get_system_info" in {t.name for t in sys_tools}

    client = TestClient(app)
    with patch("backend.agent.copilot_agent.copilot_react_agent.run") as mock_run:
        mock_run.return_value = {
            "status": "SUCCEEDED",
            "decision": "answer",
            "response": "Your laptop has 16.0 GB RAM.",
            "tool_calls": [{"tool": "get_system_info", "ok": True}],
            "artifacts": [],
        }
        res = client.post("/api/chat", json={"query": "check my laptop RAM", "mode": "act"})
        assert res.status_code == 200
        assert mock_run.called
