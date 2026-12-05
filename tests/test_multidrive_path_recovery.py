"""
Independent Wave 2 Adversarial QA & Integration Suite for Phase 31:
Multi-Drive Path Resolution, Context Grounding & PATH_NOT_FOUND Recovery.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

import backend.agent.tools as tools
from backend.agent.copilot_agent import (
    CopilotReActAgent,
    _build_passive_context_summary,
)
from backend.agent.copilot_tools import (
    CopilotToolContext,
    copilot_tool_catalog,
    select_copilot_tools,
)
from backend.agent.permissions import AgentPolicy, workspace_registry
from backend.agent.security import is_excluded_directory, is_path_contained
from backend.core.execution_trace import configure_root_logging, trace_scope
from backend.intelligence.ollama_service import OllamaRequest, ollama_service


@pytest.fixture(autouse=True)
def _restore_workspace_registry():
    """Snapshot and restore every mutable workspace_registry field before/after each test."""
    snap_auth = list(workspace_registry._authorized_workspaces)
    snap_active = workspace_registry._active_workspace
    snap_policy = workspace_registry.get_policy()
    snap_full = workspace_registry.get_full_access()
    snap_denies = list(workspace_registry._explicit_denies)
    snap_net = workspace_registry.get_network_enabled()

    workspace_registry.clear()
    try:
        yield
    finally:
        workspace_registry.clear()
        workspace_registry._explicit_denies = list(snap_denies)
        workspace_registry.set_network_enabled(snap_net)
        for root in snap_auth:
            try:
                workspace_registry.authorize_workspace(root)
            except Exception:
                pass
        if snap_full and snap_policy == AgentPolicy.AUTONOMOUS:
            workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)
        else:
            workspace_registry.set_policy(snap_policy)
            workspace_registry.set_expanded_filesystem_scope(False)
        if snap_active:
            try:
                workspace_registry.set_active_workspace(snap_active)
            except Exception:
                pass


def _stream_msg(content: str = "", tool_calls: List[Dict[str, Any]] | None = None):
    calls = tool_calls or []
    yield {
        "type": "message",
        "message": {"role": "assistant", "content": content, "tool_calls": calls},
        "content": content,
        "tool_calls": calls,
        "metrics": {"model_used": "qwen2.5:3b-instruct"},
    }


def _count_visible_entries(dir_path: Path) -> tuple[int, int, int]:
    """Count non-hidden, non-excluded entries matching list_directory semantics."""
    dirs = 0
    files = 0
    with os.scandir(dir_path) as it:
        for entry in it:
            if entry.name.startswith("."):
                continue
            if entry.is_dir() and is_excluded_directory(entry.name):
                continue
            if entry.is_dir():
                dirs += 1
            else:
                files += 1
    return dirs + files, dirs, files


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dynamic Multi-Drive & Colon-less Shorthand + Fail-Closed Security
# ─────────────────────────────────────────────────────────────────────────────


def test_colonless_drive_shorthand_full_access_vs_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws_dir = tmp_path / "ws_c"
    ws_dir.mkdir()
    workspace_registry.authorize_workspace(str(ws_dir))
    workspace_registry.set_active_workspace(str(ws_dir))

    # Host D:\ check (real Windows multi-drive)
    if Path("D:\\").is_dir():
        # Full Access OFF (REVIEW & AUTO_EDIT): must fail closed with PATH_NOT_AUTHORIZED
        for policy in (AgentPolicy.REVIEW, AgentPolicy.AUTO_EDIT):
            workspace_registry.set_access_state(policy, False)
            res_off = tools.list_directory("d\\projects", workspace_path=str(ws_dir))
            assert res_off.success is False
            assert res_off.error_code == "PATH_NOT_AUTHORIZED"

            # Non-existent path on non-C drive must ALSO return PATH_NOT_AUTHORIZED (never leak existence)
            res_probe = tools.list_directory("d\\definitely_missing_secret_xyz", workspace_path=str(ws_dir))
            assert res_probe.success is False
            assert res_probe.error_code == "PATH_NOT_AUTHORIZED"

        # Full Access ON: D:\ is dynamically enumerated and d\projects resolves cleanly
        workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)
        auth_roots = workspace_registry.get_authorized_workspaces()
        assert any(os.path.splitdrive(r)[0].upper() == "D:" for r in auth_roots)

        res_root = tools.list_directory("d\\", workspace_path=str(ws_dir))
        assert res_root.success is True
        assert res_root.path == "D:\\"

        if Path("D:\\projects").is_dir():
            res_on = tools.list_directory("d\\projects", workspace_path=str(ws_dir))
            assert res_on.success is True
            assert res_on.path.lower() == "d:\\projects"
            total, dirs, files = _count_visible_entries(Path(res_on.path))
            assert res_on.metadata["total_count"] == total
            assert res_on.metadata["dir_count"] == dirs
            assert res_on.metadata["file_count"] == files

    # Portable dynamic non-C drive simulation (patched authorized root Z:\ -> simulated root_z on tmp_path)
    sim_z_projects = tmp_path / "sim_z" / "projects"
    sim_z_projects.mkdir(parents=True)
    (sim_z_projects / "sub_one").mkdir()
    (sim_z_projects / "readme.md").write_text("z-drive", encoding="utf-8")

    # Without Z: authorized, z\projects resolves against workspace (or fails authorization if mounted)
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)
    resolved_unauth, _ = tools._resolve_workspace_scoped_path("z\\projects", workspace_path=str(ws_dir))
    if not Path("Z:\\").is_dir():
        assert resolved_unauth == os.path.normpath(os.path.join(str(ws_dir.resolve()), "z\\projects"))

    # With Z:\projects dynamically authorized in authorized_roots, colon-less shorthand resolves to Z:\projects
    orig_get_auth = workspace_registry.get_authorized_workspaces
    monkeypatch.setattr(
        workspace_registry,
        "get_authorized_workspaces",
        lambda: orig_get_auth() + ["Z:\\projects"],
    )
    resolved_z, _ = tools._resolve_workspace_scoped_path("z\\projects", workspace_path=str(ws_dir))
    assert resolved_z == "Z:\\projects"

    # Multi-root containment via real tmp_path roots: Full Access OFF keeps scoped containment; ON widens
    root_b = tmp_path / "other_root"
    root_b.mkdir()
    (root_b / "item.txt").write_text("root_b", encoding="utf-8")
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)
    workspace_registry.authorize_workspace(str(root_b))
    res_scoped_off = tools.list_directory(str(root_b), workspace_path=str(ws_dir))
    assert res_scoped_off.success is False
    assert res_scoped_off.error_code == "PATH_NOT_AUTHORIZED"

    workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)
    res_scoped_on = tools.list_directory(str(root_b), workspace_path=str(ws_dir))
    assert res_scoped_on.success is True
    assert [e["name"] for e in res_scoped_on.output] == ["item.txt"]


def test_workspace_relative_d_projects_prefers_workspace_when_present(tmp_path: Path):
    ws_dir = tmp_path / "ws_with_rel_d"
    rel_projects = ws_dir / "d" / "projects"
    (rel_projects / "inner_ws_folder").mkdir(parents=True)
    (rel_projects / "local_ws_only.txt").write_text("workspace relative wins", encoding="utf-8")

    workspace_registry.authorize_workspace(str(ws_dir))
    workspace_registry.set_active_workspace(str(ws_dir))
    workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)

    res = tools.list_directory("d\\projects", workspace_path=str(ws_dir))
    assert res.success is True
    assert os.path.normcase(res.path) == os.path.normcase(str(rel_projects.resolve()))
    names = {entry["name"] for entry in res.output}
    assert names == {"inner_ws_folder", "local_ws_only.txt"}


def test_explicit_deny_blocks_expanded_drives_and_suggestions(tmp_path: Path):
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_a.mkdir()
    (root_b / "secret").mkdir(parents=True)
    (root_b / "secret" / "vault.txt").write_text("top-secret", encoding="utf-8")
    (root_b / ".env").write_text("API_KEY=sk-1234567890abcdef1234567890", encoding="utf-8")
    (root_b / "public_folder").mkdir()

    workspace_registry.add_explicit_deny("secret")
    workspace_registry.authorize_workspace(str(root_a))
    workspace_registry.authorize_workspace(str(root_b))
    workspace_registry.set_active_workspace(str(root_a))
    workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)

    # Direct access to denied paths inside authorized/expanded roots must fail closed
    env_res = tools.read_file(str(root_b / ".env"), workspace_path=str(root_a))
    assert env_res.success is False
    assert env_res.error_code == "EXPLICITLY_DENIED"

    sec_dir_res = tools.list_directory(str(root_b / "secret"), workspace_path=str(root_a))
    assert sec_dir_res.success is False
    assert sec_dir_res.error_code == "EXPLICITLY_DENIED"

    sec_file_res = tools.read_file(str(root_b / "secret" / "vault.txt"), workspace_path=str(root_a))
    assert sec_file_res.success is False
    assert sec_file_res.error_code == "EXPLICITLY_DENIED"

    if Path("D:\\").is_dir():
        d_env_res = tools.read_file("d\\.env", workspace_path=str(root_a))
        assert d_env_res.success is False
        assert d_env_res.error_code == "EXPLICITLY_DENIED"

        d_sec_res = tools.list_directory("d\\secret", workspace_path=str(root_a))
        assert d_sec_res.success is False
        assert d_sec_res.error_code == "EXPLICITLY_DENIED"

    # _suggest_authorized_paths must NEVER leak denied files or directories
    _, env_sug = tools._suggest_authorized_paths(str(root_a / "missing" / ".env"), expect_dir=False)
    assert env_sug == []

    _, sec_sug = tools._suggest_authorized_paths(str(root_a / "missing" / "secret"), expect_dir=True)
    assert sec_sug == []

    _, vault_sug = tools._suggest_authorized_paths(str(root_a / "missing" / "vault.txt"), expect_dir=False)
    assert not any("secret" in p.lower() or "vault.txt" in p.lower() for p in vault_sug)

    # Non-denied sibling in root_b IS suggested cleanly
    _, pub_sug = tools._suggest_authorized_paths(str(root_a / "missing" / "public_folder"), expect_dir=True)
    assert any(os.path.normcase(p) == os.path.normcase(str((root_b / "public_folder").resolve())) for p in pub_sug)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Drive Extraction, Scoping, Grounded Answers, Tool Selection & Routing
# ─────────────────────────────────────────────────────────────────────────────


def test_drive_target_extraction_and_wrong_drive_scoping_and_grounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ws_c = tmp_path / "Users" / "Mr"
    ws_c.mkdir(parents=True)
    workspace_registry.authorize_workspace(str(ws_c))
    workspace_registry.set_active_workspace(str(ws_c))
    workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)

    # Context summary reflects Full Access & authorized roots
    ctx_summary = _build_passive_context_summary(None, None, None, str(ws_c), "act")
    assert "Full Access Scope: ON" in ctx_summary
    assert "Authorized Roots / Mounted Drives:" in ctx_summary

    # Sample directory inside workspace to prove verbatim LLM tool-arg passthrough & untouched final answer
    sample_dir = ws_c / "sample_projects"
    (sample_dir / "folder_a").mkdir(parents=True)
    (sample_dir / "folder_b").mkdir()
    (sample_dir / "file_1.py").write_text("print(1)", encoding="utf-8")

    expected_prose = "Custom LLM summary: found folder_a, folder_b, and file_1.py (2 folders, 1 file)."
    observed_tool_payloads: List[Dict[str, Any]] = []

    def _verbatim_passthrough_model(request: OllamaRequest):
        tool_msgs = [m for m in (request.messages or []) if m.get("role") == "tool"]
        if tool_msgs:
            observed_tool_payloads.append(json.loads(tool_msgs[-1]["content"]))
            yield from _stream_msg(expected_prose, [])
            return
        yield from _stream_msg(
            "",
            [{
                "id": "call_verbatim_1",
                "type": "function",
                "function": {
                    "name": "list_directory",
                    "arguments": {"path": str(sample_dir)},
                },
            }],
        )

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _verbatim_passthrough_model)
    events = list(CopilotReActAgent(max_turns=3).run_stream(
        query="mere d\\projects ma kitne folder hai",
        model="qwen2.5:7b-instruct",
        ctx=CopilotToolContext(mode="act", workspace_root=str(ws_c), task_id="verbatim-passthrough"),
    ))
    tool_call_ev = next(e for e in events if e.get("type") == "tool_call")
    # LLM path argument passes through verbatim without regex rewriting to d:\projects
    assert tool_call_ev["arguments"]["path"] == str(sample_dir)
    assert len(observed_tool_payloads) == 1
    assert observed_tool_payloads[0]["dir_count"] == 2
    assert observed_tool_payloads[0]["file_count"] == 1
    final_ev = next(e for e in events if e.get("type") == "final")
    assert final_ev["status"] == "SUCCEEDED"
    # Grounded final answer is returned untouched without _grounded_directory_answer replacement
    assert final_ev["answer"] == expected_prose
    assert "Items: 3 (Folders: 2, Files: 1)" not in final_ev["answer"]

    # If real D:\projects exists on host, verify LLM shorthand "d\projects" passes verbatim and resolves at tools layer
    if Path("D:\\projects").is_dir():
        real_total, real_dirs, real_files = _count_visible_entries(Path("D:\\projects"))
        host_prose: List[str] = []

        def _host_d_drive_model(request: OllamaRequest):
            tool_msgs = [m for m in (request.messages or []) if m.get("role") == "tool"]
            if tool_msgs:
                obs = json.loads(tool_msgs[-1]["content"])
                msg = (
                    f"D:\\projects contains {obs['dir_count']} folders and "
                    f"{obs['file_count']} files ({obs['total_count']} entries)."
                )
                host_prose.append(msg)
                yield from _stream_msg(msg, [])
                return
            yield from _stream_msg(
                "",
                [{
                    "id": "call_host_d",
                    "type": "function",
                    "function": {
                        "name": "list_directory",
                        "arguments": {"path": "d\\projects"},
                    },
                }],
            )

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _host_d_drive_model)
        d_events = list(CopilotReActAgent(max_turns=3).run_stream(
            query="mere d\\projects ma kitne folder hai",
            model="qwen2.5:7b-instruct",
            ctx=CopilotToolContext(mode="act", workspace_root=str(ws_c), task_id="host-d-verbatim"),
        ))
        d_tool_call = next(e for e in d_events if e.get("type") == "tool_call")
        assert d_tool_call["arguments"]["path"] == "d\\projects"
        d_tool_res = next(e for e in d_events if e.get("type") == "tool_result")
        assert d_tool_res["ok"] is True
        assert d_tool_res["observation"]["path"].lower() == "d:\\projects"
        assert d_tool_res["observation"]["dir_count"] == real_dirs
        assert d_tool_res["observation"]["file_count"] == real_files
        assert d_tool_res["observation"]["total_count"] == real_total
        d_final = next(e for e in d_events if e.get("type") == "final")
        assert d_final["status"] == "SUCCEEDED"
        assert d_final["answer"] == host_prose[0]


def test_standard_folder_hints_tool_selection_and_conversational_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    desktop_child = tmp_path / "Desktop" / "DropPrint"
    docs_child = tmp_path / "Documents" / "QuarterlyReports"
    desktop_child.mkdir(parents=True)
    docs_child.mkdir(parents=True)

    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.AUTO_EDIT, False)

    # Standard-folder resolution via filesystem tool & PATH_NOT_FOUND discovery
    direct_res = tools.list_directory(str(Path("Desktop", "DropPrint")), workspace_path=str(tmp_path))
    assert direct_res.success is True
    assert os.path.normcase(direct_res.path) == os.path.normcase(str(desktop_child.resolve()))

    bare_res = tools.list_directory("QuarterlyReports", workspace_path=str(tmp_path))
    assert bare_res.success is False
    assert bare_res.error_code == "PATH_NOT_FOUND"
    assert str(docs_child.resolve()) in bare_res.metadata.get("suggested_paths", [])

    # select_copilot_tools with max_tools=8 & active dataset MUST keep list_directory for colon-less shorthand
    selected = select_copilot_tools(
        query="d\\projects check kr",
        has_dataset=True,
        has_workspace=True,
        max_tools=8,
    )
    assert len(selected) <= 8
    assert "list_directory" in {spec.name for spec in selected}

    # Uncapped tool selection (include_all=True) & list_active_specs unconditionally include list_directory
    all_selected = select_copilot_tools(
        query="hii kya haal hai",
        has_dataset=True,
        has_workspace=True,
        include_all=True,
    )
    assert "list_directory" in {spec.name for spec in all_selected}

    active_specs = copilot_tool_catalog.list_active_specs(has_dataset=True, has_workspace=True)
    assert "list_directory" in {spec.name for spec in active_specs}

    ollama_tools = copilot_tool_catalog.get_ollama_tools(
        has_dataset=True,
        has_workspace=True,
        include_all=True,
    )
    assert "list_directory" in {
        t.get("function", {}).get("name") for t in ollama_tools if isinstance(t, dict)
    }

    # Conversational query runs through the standard ReAct loop with tools available and returns reply untouched
    seen_tool_names: List[str] = []
    conversational_reply = "Hii! Sab badhiya hai, batao kis folder ya dataset pe kaam karein?"

    def _converse_model(request: OllamaRequest):
        seen_tool_names.extend(
            str(t.get("function", {}).get("name") or "")
            for t in (request.tools or [])
            if isinstance(t, dict)
        )
        yield from _stream_msg(conversational_reply, [])

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _converse_model)
    conv_events = list(CopilotReActAgent(max_turns=2).run_stream(
        query="hii kya haal hai",
        model="qwen2.5:7b-instruct",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="converse-no-gate"),
    ))
    assert "list_directory" in seen_tool_names
    conv_final = next(e for e in conv_events if e.get("type") == "final")
    assert conv_final["status"] == "SUCCEEDED"
    assert conv_final["decision"] == "converse"
    assert conv_final["tool_calls"] == []
    assert conv_final["answer"] == conversational_reply


# ─────────────────────────────────────────────────────────────────────────────
# 3. Turn-2 PATH_NOT_FOUND Recovery & Honest Non-Existent Failure
# ─────────────────────────────────────────────────────────────────────────────


def test_turn2_path_not_found_recovery_real_suggestions_and_literal_wrong_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    root_a.mkdir()
    target_folder = root_b / "target_folder"
    (target_folder / "nested_sub").mkdir(parents=True)
    (target_folder / "alpha.txt").write_text("recovered content", encoding="utf-8")

    workspace_registry.authorize_workspace(str(root_a))
    workspace_registry.authorize_workspace(str(root_b))
    workspace_registry.set_active_workspace(str(root_a))
    workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)

    # Part A: Genuine cross-root _suggest_authorized_paths discovery (unmocked tools layer)
    # Turn 1 calls list_directory("wrong_dir/target_folder") -> PATH_NOT_FOUND + real suggested_paths=[root_b/target_folder]
    # Turn 2 tries prose [] -> path_recovery_nudge fires -> Turn 3 calls list_directory on suggested path -> SUCCEEDED
    calls_seen_a: List[str] = []
    answer_a_parts: List[str] = []

    def _recovery_stream_a(request: OllamaRequest):
        msgs = request.messages or []
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        sys_nudges = [
            m.get("content", "")
            for m in msgs
            if m.get("role") == "system" and "Path lookup failed" in str(m.get("content", ""))
        ]
        if not tool_msgs:
            calls_seen_a.append("turn1")
            yield from _stream_msg(
                "",
                [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": {"path": "wrong_dir/target_folder"}},
                }],
            )
            return
        if len(tool_msgs) == 1 and not sys_nudges:
            calls_seen_a.append("turn2_prose")
            yield from _stream_msg("Could not find wrong_dir/target_folder.", [])
            return
        if len(tool_msgs) == 1 and sys_nudges:
            calls_seen_a.append("turn3_retry")
            match = re.search(r"Suggested matching paths:\s*`([^`]+)`", sys_nudges[-1])
            assert match is not None, f"Expected suggested path in nudge: {sys_nudges[-1]}"
            yield from _stream_msg(
                "",
                [{
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": {"path": match.group(1)}},
                }],
            )
            return
        calls_seen_a.append("turn4_final")
        obs = json.loads(tool_msgs[-1]["content"])
        entry_names = sorted(
            f"{e['name']}/" if e.get("is_dir") else str(e.get("name"))
            for e in (obs.get("output") or [])
            if isinstance(e, dict)
        )
        prose = (
            f"Recovered `{obs['path']}` ({obs['dir_count']} folder, {obs['file_count']} file): "
            + ", ".join(entry_names)
        )
        answer_a_parts.append(prose)
        yield from _stream_msg(prose, [])

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _recovery_stream_a)
    with caplog.at_level(logging.INFO):
        with trace_scope("test-recovery-a"):
            events_a = list(CopilotReActAgent(max_turns=5).run_stream(
                query="target_folder ke andar kya hai",
                ctx=CopilotToolContext(mode="act", workspace_root=str(root_a), task_id="test-recovery-a"),
            ))

    assert calls_seen_a == ["turn1", "turn2_prose", "turn3_retry", "turn4_final"]
    tool_calls_a = [e for e in events_a if e.get("type") == "tool_call"]
    assert tool_calls_a[0]["arguments"]["path"] == "wrong_dir/target_folder"
    tool_results_a = [e for e in events_a if e.get("type") == "tool_result"]
    assert len(tool_results_a) == 2
    assert tool_results_a[0]["ok"] is False
    assert tool_results_a[0]["observation"]["error_code"] == "PATH_NOT_FOUND"
    assert str(target_folder.resolve()) in tool_results_a[0]["observation"]["suggested_paths"]
    assert tool_results_a[1]["ok"] is True
    assert tool_results_a[1]["observation"]["dir_count"] == 1
    assert tool_results_a[1]["observation"]["file_count"] == 1
    final_a = next(e for e in events_a if e.get("type") == "final")
    assert final_a["status"] == "SUCCEEDED"
    assert final_a["answer"] == answer_a_parts[0]
    assert "alpha.txt" in final_a["answer"]
    assert "nested_sub/" in final_a["answer"]
    assert any("reason=path_recovery_nudge" in rec.message for rec in caplog.records)

    # Part B: Literal list_directory({"path": "wrong_dir"}) -> PATH_NOT_FOUND with suggested_paths=[target_folder]
    # Verifies agent recovery even when initial folder name itself differed from suggested target_folder
    monkeypatch.setattr(
        tools,
        "_suggest_authorized_paths",
        lambda missing_path, max_suggestions=5, expect_dir=None: (
            workspace_registry.get_authorized_workspaces(),
            [str(target_folder.resolve())],
        ),
    )
    answer_b_parts: List[str] = []

    def _recovery_stream_b(request: OllamaRequest):
        msgs = request.messages or []
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        sys_nudges = [
            m.get("content", "")
            for m in msgs
            if m.get("role") == "system" and "Path lookup failed" in str(m.get("content", ""))
        ]
        if not tool_msgs:
            yield from _stream_msg(
                "",
                [{
                    "id": "call_b1",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": {"path": "wrong_dir"}},
                }],
            )
            return
        if len(tool_msgs) == 1 and not sys_nudges:
            yield from _stream_msg("Folder wrong_dir was not found.", [])
            return
        if len(tool_msgs) == 1 and sys_nudges:
            match = re.search(r"Suggested matching paths:\s*`([^`]+)`", sys_nudges[-1])
            assert match is not None
            yield from _stream_msg(
                "",
                [{
                    "id": "call_b3",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": {"path": match.group(1)}},
                }],
            )
            return
        obs = json.loads(tool_msgs[-1]["content"])
        prose = (
            f"Verified `{obs['path']}`: {obs['dir_count']} folder and {obs['file_count']} file "
            "(alpha.txt, nested_sub/)."
        )
        answer_b_parts.append(prose)
        yield from _stream_msg(prose, [])

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _recovery_stream_b)
    events_b = list(CopilotReActAgent(max_turns=5).run_stream(
        query="wrong_dir check kr",
        ctx=CopilotToolContext(mode="act", workspace_root=str(root_a), task_id="test-recovery-b"),
    ))
    tool_calls_b = [e for e in events_b if e.get("type") == "tool_call"]
    assert tool_calls_b[0]["arguments"]["path"] == "wrong_dir"
    final_b = next(e for e in events_b if e.get("type") == "final")
    assert final_b["status"] == "SUCCEEDED"
    assert final_b["answer"] == answer_b_parts[0]
    assert "alpha.txt" in final_b["answer"]


def test_nonexistent_path_with_zero_suggestions_fails_honestly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))
    workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)

    missing_target = "D:\\definitely_missing_xyz_98765" if Path("D:\\").is_dir() else str(tmp_path / "definitely_missing_xyz_98765")

    # Verify _suggest_authorized_paths finds nothing for definitely_missing_xyz_98765
    _, suggestions = tools._suggest_authorized_paths(missing_target, expect_dir=True)
    assert suggestions == []

    def _honest_fail_stream(request: OllamaRequest):
        tool_msgs = [m for m in (request.messages or []) if m.get("role") == "tool"]
        if not tool_msgs:
            yield from _stream_msg(
                "",
                [{
                    "id": "call_missing",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": {"path": missing_target}},
                }],
            )
            return
        yield from _stream_msg(f"Directory `{missing_target}` does not exist.", [])

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _honest_fail_stream)
    events = list(CopilotReActAgent(max_turns=4).run_stream(
        query=f"{missing_target} me kya hai",
        ctx=CopilotToolContext(mode="act", workspace_root=str(tmp_path), task_id="missing-honest-fail"),
    ))
    tool_res = next(e for e in events if e.get("type") == "tool_result")
    assert tool_res["ok"] is False
    assert tool_res["observation"]["error_code"] == "PATH_NOT_FOUND"
    assert not tool_res["observation"].get("suggested_paths")

    final_ev = next(e for e in events if e.get("type") == "final")
    assert final_ev["status"] == "FAILED"
    assert final_ev["error_code"] == "PATH_NOT_FOUND"


def test_adversarial_drive_parsing_and_http_chat_stream_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fastapi.testclient import TestClient
    from backend.main import app

    workspace_registry.authorize_workspace(str(tmp_path))
    workspace_registry.set_active_workspace(str(tmp_path))

    # 1. Traversal / denied paths fail closed at tools layer
    workspace_registry.add_explicit_deny("secret")
    workspace_registry.set_access_state(AgentPolicy.REVIEW, False)
    traversal_off = tools.list_directory("d\\projects\\..\\secret", workspace_path=str(tmp_path))
    assert traversal_off.success is False
    assert traversal_off.error_code in {"EXPLICITLY_DENIED", "PATH_NOT_AUTHORIZED"}

    workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)
    traversal_on = tools.list_directory("d\\projects\\..\\secret", workspace_path=str(tmp_path))
    assert traversal_on.success is False
    assert traversal_on.error_code == "EXPLICITLY_DENIED"

    # 2. Spaced folder name on D:\ ("D:\projects\Excel Automation") resolves cleanly when present
    if Path("D:\\projects\\Excel Automation").is_dir():
        workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)
        res_spaced = tools.list_directory("d\\projects\\Excel Automation", workspace_path=str(tmp_path))
        assert res_spaced.success is True
        assert res_spaced.path.lower() == "d:\\projects\\excel automation"
        res_doc = tools.read_file("d\\projects\\AGENTS.md", workspace_path=str(tmp_path))
        if Path("D:\\projects\\AGENTS.md").is_file():
            assert res_doc.success is True
            assert len(res_doc.output) > 0

    # 3. Full HTTP FastAPI /api/chat/stream -> CopilotReActAgent -> tools.list_directory integration
    ws_dir = tmp_path / "http_ws"
    (ws_dir / "demo_sub").mkdir(parents=True)
    (ws_dir / "demo.txt").write_text("ok", encoding="utf-8")
    data_dir = tmp_path / "datapilot_data"
    data_dir.mkdir()
    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DATAPILOT_API_TOKEN", "p31-http-secret")

    target_arg = "d\\projects" if Path("D:\\projects").is_dir() else str(ws_dir)
    real_total, real_dirs, real_files = _count_visible_entries(
        Path("D:\\projects") if Path("D:\\projects").is_dir() else ws_dir
    )
    streamed_answers: List[str] = []

    def _http_drive_stream(request: OllamaRequest):
        tool_msgs = [m for m in (request.messages or []) if m.get("role") == "tool"]
        if tool_msgs:
            obs = json.loads(tool_msgs[-1]["content"])
            prose = (
                f"Listed {obs['path']}: {obs['dir_count']} folders, "
                f"{obs['file_count']} files ({obs['total_count']} items)."
            )
            streamed_answers.append(prose)
            yield {"type": "token", "text": prose}
            yield from _stream_msg(prose, [])
            return
        yield from _stream_msg(
            "",
            [{
                "id": "call_http_1",
                "type": "function",
                "function": {"name": "list_directory", "arguments": {"path": target_arg}},
            }],
        )

    monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _http_drive_stream)
    headers = {"Authorization": "Bearer p31-http-secret"}
    with TestClient(app) as client:
        workspace_registry.set_access_state(AgentPolicy.AUTONOMOUS, True)
        workspace_registry.authorize_workspace(str(ws_dir))
        workspace_registry.set_active_workspace(str(ws_dir))
        resp = client.post(
            "/api/chat/stream",
            json={"query": "mere d\\projects ma kitne folder hai", "mode": "act", "model": "qwen2.5:7b-instruct"},
            headers=headers,
        )
        assert resp.status_code == 200
        assert f"{real_dirs} folders, {real_files} files ({real_total} items)" in resp.text
        assert "run_completed" in resp.text

        sse_payloads = [
            json.loads(line[6:])
            for line in resp.text.splitlines()
            if line.startswith("data: ")
        ]
        tool_started = next(
            ev for ev in sse_payloads if ev.get("event_type") == "tool_call_started"
        )
        assert tool_started["payload"]["arguments"]["path"] == target_arg
        run_completed = next(
            ev for ev in sse_payloads if ev.get("event_type") == "run_completed"
        )
        assert run_completed["payload"]["response"] == streamed_answers[0]
        final_sse = next(
            ev for ev in sse_payloads if ev.get("type") == "final"
        )
        assert final_sse["status"] == "SUCCEEDED"
        assert final_sse["answer"] == streamed_answers[0]


def test_filtered_directory_listing_preserves_grounded_subset_and_blocks_hallucinations(tmp_path: Path, monkeypatch):
    from backend.agent.copilot_tools import compact_observation_json

    ws = tmp_path / "ws"
    dl = ws / "Downloads"
    dl.mkdir(parents=True)
    (dl / "Akshit_resume.pdf").write_bytes(b"%PDF-1.4")
    (dl / "notes.txt").write_text("hello", encoding="utf-8")
    (dl / "budget.xlsx").write_bytes(b"PK\x03\x04")
    (dl / "photo.png").write_bytes(b"\x89PNG")

    monkeypatch.setenv("DATAPILOT_DATA_DIR", str(tmp_path / "dp_data"))
    prev_ws = workspace_registry.get_active_workspace()
    prev_policy = workspace_registry.get_policy()
    prev_full = workspace_registry.get_expanded_filesystem_scope()
    workspace_registry.authorize_workspace(str(ws))
    workspace_registry.set_active_workspace(str(ws))
    workspace_registry.set_policy(AgentPolicy.AUTO_EDIT)

    try:
        # 1. Valid filtered subset response (mentions real Akshit_resume.pdf only) is returned untouched
        filtered_prose = "Downloads mein resume file ye hai:\n- `Akshit_resume.pdf`"

        def _filtered_model(request: OllamaRequest):
            if any(m.get("role") == "tool" for m in (request.messages or [])):
                yield from _stream_msg(filtered_prose, [])
                return
            yield from _stream_msg(
                "",
                [{
                    "id": "call_list_dl_1",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": {"path": str(dl)}},
                }],
            )

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _filtered_model)
        events = list(CopilotReActAgent(max_turns=3).run_stream(
            query="mere pas resume hai downloads ma unko yha list kr",
            model="qwen2.5:7b-instruct",
            ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="filtered-subset-ok"),
        ))
        tc_1 = next(e for e in events if e.get("type") == "tool_call")
        assert tc_1["arguments"]["path"] == str(dl)
        final_ok = next(e for e in events if e.get("type") == "final")
        assert final_ok["status"] == "SUCCEEDED"
        assert final_ok["answer"] == filtered_prose
        assert "Akshit_resume.pdf" in final_ok["answer"]
        assert "budget.xlsx" not in final_ok["answer"]
        assert "photo.png" not in final_ok["answer"]

        # 2. Grounded observation reaches LLM intact and LLM final answer passes through without _grounded_directory_answer replacement
        delivered_obs: List[Dict[str, Any]] = []
        custom_grounded_prose = (
            "Checked Downloads: 4 files present (Akshit_resume.pdf, notes.txt, budget.xlsx, photo.png); "
            "only Akshit_resume.pdf is a resume."
        )

        def _grounded_model(request: OllamaRequest):
            tool_msgs = [m for m in (request.messages or []) if m.get("role") == "tool"]
            if tool_msgs:
                delivered_obs.append(json.loads(tool_msgs[-1]["content"]))
                yield from _stream_msg(custom_grounded_prose, [])
                return
            yield from _stream_msg(
                "",
                [{
                    "id": "call_list_dl_2",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": {"path": str(dl)}},
                }],
            )

        monkeypatch.setattr(ollama_service, "chat_with_tools_stream", _grounded_model)
        events_2 = list(CopilotReActAgent(max_turns=3).run_stream(
            query="mere pas resume hai downloads ma unko yha list kr",
            model="qwen2.5:7b-instruct",
            ctx=CopilotToolContext(mode="act", workspace_root=str(ws), task_id="grounded-untouched"),
        ))
        assert len(delivered_obs) == 1
        assert delivered_obs[0]["total_count"] == 4
        assert {e["name"] for e in delivered_obs[0]["output"]} == {
            "Akshit_resume.pdf",
            "notes.txt",
            "budget.xlsx",
            "photo.png",
        }
        final_2 = next(e for e in events_2 if e.get("type") == "final")
        assert final_2["status"] == "SUCCEEDED"
        assert final_2["answer"] == custom_grounded_prose
        assert "Items: 4 (Folders: 0, Files: 4)" not in final_2["answer"]

        # 3. Large directory observation (60 files with long metadata) must keep filenames in compact_observation_json
        from backend.agent.copilot_tools import compact_observation_json

        large_output = [
            {
                "name": f"document_file_number_{i:02d}_extra_padding_name.pdf" if i < 58 else ("Akshit_resume.pdf" if i == 58 else "resume (1).pdf"),
                "path": f"C:\\Users\\Mr\\Downloads\\document_file_number_{i:02d}_extra_padding_name.pdf",
                "is_dir": False,
                "size": 1024 * (i + 1),
                "mtime": "2026-12-04T10:00:00",
            }
            for i in range(60)
        ]
        compacted = compact_observation_json({
            "ok": True,
            "tool": "list_directory",
            "path": "C:\\Users\\Mr\\Downloads",
            "output": large_output,
            "total_count": 60,
            "dir_count": 0,
            "file_count": 60,
        })
        assert "Akshit_resume.pdf" in compacted
        assert "resume (1).pdf" in compacted
    finally:
        workspace_registry.set_access_state(prev_policy, prev_full)
        if prev_ws:
            workspace_registry.set_active_workspace(prev_ws)


