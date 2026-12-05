"""
DataPilot OS — Privacy-Safe Web Tools, Network Policy SSRF/PII Guard,
& MCP Server CRUD API Verification Suite.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from backend.agent.copilot_tools import (
    COPILOT_TOOL_CATALOG,
    CopilotToolCatalog,
    CopilotToolContext,
    build_ollama_tool_schemas,
    is_mutating_tool_call,
    validate_and_execute_copilot_tool,
)
from backend.agent.mcp_bridge import mcp_bridge
from backend.agent.network_policy import NetworkPolicyManager, network_policy_manager
from backend.agent.permissions import workspace_registry
from backend.main import app


class _MockHTTPResponse:
    """Minimal context-managed response emulating urllib.request.urlopen."""

    def __init__(
        self,
        body: bytes,
        *,
        url: str = "https://docs.python.org/3/",
        content_type: str = "text/html; charset=utf-8",
    ) -> None:
        self._body = body
        self._url = url
        self.headers = _MockHeaders(content_type)

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            return self._body
        return self._body[:n]

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "_MockHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return False


class _MockHeaders:
    def __init__(self, content_type: str) -> None:
        self._ct = content_type

    def get(self, key: str, default: Any = None) -> Any:
        if key.lower() == "content-type":
            return self._ct
        return default

    def get_content_charset(self) -> str:
        if "charset=" in self._ct.lower():
            return self._ct.lower().split("charset=", 1)[1].split(";", 1)[0].strip()
        return "utf-8"


def _write_stdio_mcp_server(script_path: Path) -> None:
    """Write a real local JSON-RPC 2.0 stdio MCP server for CRUD + /test tests."""
    code = '''import json
import sys


def write_msg(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\\n")
    sys.stdout.flush()


for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    if req_id is None:
        continue

    if method == "initialize":
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "crud-test-mcp", "version": "1.0.0"},
            },
        })
    elif method == "tools/list":
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "echo",
                        "description": "Echo text back",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"message": {"type": "string"}},
                            "required": ["message"],
                        },
                    },
                    {
                        "name": "ping",
                        "description": "Health ping tool",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        })
    else:
        write_msg({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        })
'''
    script_path.write_text(code, encoding="utf-8")


@pytest.fixture
def isolated_privacy_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate network_policy_manager and mcp_bridge singletons onto tmp_path."""
    policy_file = tmp_path / "network_policy.json"
    mcp_cfg = tmp_path / "mcp_servers.json"
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir(parents=True, exist_ok=True)

    orig_policy_override = network_policy_manager._policy_file_override
    with network_policy_manager._lock:
        orig_audit = list(network_policy_manager._audit_log)
        network_policy_manager._policy_file_override = policy_file
        network_policy_manager._audit_log.clear()

    orig_cfg_override = mcp_bridge._config_path_override
    orig_root_override = mcp_bridge._project_root_override
    orig_extra_roots = list(mcp_bridge._extra_allowed_roots)
    mcp_bridge.close_all()
    mcp_bridge._config_path_override = mcp_cfg
    mcp_bridge._project_root_override = ws_dir
    mcp_bridge._extra_allowed_roots = [ws_dir]

    workspace_registry.clear()
    workspace_registry.authorize_workspace(str(ws_dir))
    monkeypatch.setenv("DATAPILOT_NETWORK_POLICY_FILE", str(policy_file))
    monkeypatch.setenv("DATAPILOT_MCP_CONFIG", str(mcp_cfg))

    try:
        yield {
            "tmp_path": tmp_path,
            "policy_file": policy_file,
            "mcp_cfg": mcp_cfg,
            "ws_dir": ws_dir,
        }
    finally:
        mcp_bridge.close_all()
        mcp_bridge._config_path_override = orig_cfg_override
        mcp_bridge._project_root_override = orig_root_override
        mcp_bridge._extra_allowed_roots = orig_extra_roots
        workspace_registry.clear()
        with network_policy_manager._lock:
            network_policy_manager._policy_file_override = orig_policy_override
            network_policy_manager._audit_log.clear()
            network_policy_manager._audit_log.extend(orig_audit)


# ---------------------------------------------------------------------------
# 1. Catalog Registration, Schemas, & Default Air-Gapped Fail-Closed State
# ---------------------------------------------------------------------------

def test_web_tools_catalog_schemas_and_default_airgap_blocked(
    isolated_privacy_env: Dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    assert "web_search" in COPILOT_TOOL_CATALOG
    assert "fetch_web_page" in COPILOT_TOOL_CATALOG
    assert is_mutating_tool_call("web_search", {"query": "duckdb"}) is False
    assert is_mutating_tool_call("fetch_web_page", {"url": "https://docs.python.org/3/"}) is False

    schemas = build_ollama_tool_schemas(
        [COPILOT_TOOL_CATALOG["web_search"], COPILOT_TOOL_CATALOG["fetch_web_page"]]
    )
    assert [s["function"]["name"] for s in schemas] == ["web_search", "fetch_web_page"]
    assert "query" in schemas[0]["function"]["parameters"]["properties"]
    assert "url" in schemas[1]["function"]["parameters"]["properties"]

    # Default policy must be 100% air-gapped
    policy = network_policy_manager.get_policy()
    assert policy["air_gap_mode"] is True
    assert policy["allow_web_search"] is False
    assert policy["allow_network_mcp"] is False
    assert policy["pii_redact_outbound"] is True

    # Ensure zero network calls occur while air-gapped
    def _forbid_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("urllib.request.urlopen must NOT be called in air-gapped mode")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)

    obs_search, _ = validate_and_execute_copilot_tool(
        "web_search", {"query": "pandas groupby"}, {"act_approved": True}
    )
    assert obs_search["ok"] is False
    assert obs_search["error_code"] == "AIRGAP_BLOCKED"
    assert "Privacy Shield" in obs_search["error"]

    obs_fetch, _ = validate_and_execute_copilot_tool(
        "fetch_web_page", {"url": "https://docs.python.org/3/"}, {"act_approved": True}
    )
    assert obs_fetch["ok"] is False
    assert obs_fetch["error_code"] == "AIRGAP_BLOCKED"

    # Also verify via CopilotToolCatalog in plan mode (read-only tool still hits AIRGAP_BLOCKED)
    cat_res = CopilotToolCatalog().execute(
        "web_search",
        {"query": "duckdb sql"},
        CopilotToolContext(mode="plan"),
    )
    assert cat_res["ok"] is False
    assert cat_res["error_code"] == "AIRGAP_BLOCKED"

    # Schema validation rejections on bad args
    bad_max, _ = validate_and_execute_copilot_tool(
        "web_search", {"query": "test", "max_results": 50}, {}
    )
    assert bad_max["ok"] is False
    assert bad_max["error_code"] == "SCHEMA_VALIDATION_ERROR"

    bad_chars, _ = validate_and_execute_copilot_tool(
        "fetch_web_page", {"url": "https://docs.python.org", "max_chars": 20}, {}
    )
    assert bad_chars["ok"] is False
    assert bad_chars["error_code"] == "SCHEMA_VALIDATION_ERROR"

    empty_q, _ = validate_and_execute_copilot_tool("web_search", {"query": "   "}, {})
    assert empty_q["ok"] is False
    assert empty_q["error_code"] == "SCHEMA_VALIDATION_ERROR"


# ---------------------------------------------------------------------------
# 2. SSRF Protection & Redirect Guard (with allow_web_search=True)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "blocked_url",
    [
        "https://127.0.0.1/admin",
        "https://localhost:8011/api/datasets",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/internal",
        "https://192.168.1.1/router",
        "https://172.16.0.4/metrics",
        "https://[::1]/secret",
        "https://2130706433/",  # decimal 127.0.0.1
        "https://0x7f000001/",  # hex 127.0.0.1
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://internal.local/status",
        "https://user:pass@docs.python.org/",
        "file:///etc/passwd",
        "http://example.com",
    ],
)
def test_fetch_web_page_ssrf_and_scheme_protection(
    isolated_privacy_env: Dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    blocked_url: str,
):
    network_policy_manager.update_policy({"allow_web_search": True})

    def _forbid_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Blocked URL '{blocked_url}' must never reach urlopen")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_urlopen)

    obs, _ = validate_and_execute_copilot_tool("fetch_web_page", {"url": blocked_url}, {})
    assert obs["ok"] is False
    assert obs["error_code"] in {"SSRF_BLOCKED", "NETWORK_POLICY_BLOCKED"}


def test_fetch_web_page_blocks_redirect_to_loopback(
    isolated_privacy_env: Dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    network_policy_manager.update_policy({"allow_web_search": True})

    def _redirecting_urlopen(req: Any, timeout: int = 12) -> _MockHTTPResponse:
        # Simulates a remote URL redirecting to an internal loopback target
        return _MockHTTPResponse(
            b"<html><body>SECRET_INTERNAL_PAYLOAD</body></html>",
            url="http://127.0.0.1:8011/api/datasets",
        )

    monkeypatch.setattr(urllib.request, "urlopen", _redirecting_urlopen)
    obs, _ = validate_and_execute_copilot_tool(
        "fetch_web_page", {"url": "https://docs.python.org/redirect"}, {}
    )
    assert obs["ok"] is False
    assert obs["error_code"] == "SSRF_BLOCKED"
    assert "SECRET_INTERNAL_PAYLOAD" not in json.dumps(obs)


# ---------------------------------------------------------------------------
# 3. Outbound PII & Secret Redaction
# ---------------------------------------------------------------------------

def test_web_search_redacts_pii_and_secrets_before_urlopen(
    isolated_privacy_env: Dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    network_policy_manager.update_policy({"allow_web_search": True, "pii_redact_outbound": True})

    captured_urls: List[str] = []
    ddg_html = (
        "<html><body>"
        "<div class='result'>"
        "<a class='result__a' href='https://docs.python.org/3/'>Python Docs</a>"
        "<a class='result__snippet'>Official Python documentation.</a>"
        "</div>"
        "</body></html>"
    ).encode("utf-8")

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 12) -> _MockHTTPResponse:
        captured_urls.append(req.full_url)
        return _MockHTTPResponse(ddg_html, url=req.full_url)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    raw_secret = "sk-secret1234567890abcdef"
    raw_email = "alice@example.com"
    obs, _ = validate_and_execute_copilot_tool(
        "web_search",
        {"query": f"analyze dataset with {raw_secret} contact {raw_email}"},
        {},
    )
    assert obs["ok"] is True
    assert obs["pii_redacted"] is True
    assert raw_secret not in obs["query_sent"]
    assert raw_email not in obs["query_sent"]

    assert len(captured_urls) == 1
    decoded_sent_url = urllib.parse.unquote(captured_urls[0])
    assert decoded_sent_url.startswith("https://html.duckduckgo.com/html/?")
    assert raw_secret not in decoded_sent_url
    assert raw_email not in decoded_sent_url

    # Verify audit log also contains zero secrets or raw email PII
    audit_entries = network_policy_manager.get_audit_log()
    assert len(audit_entries) >= 1
    serialized_audit = json.dumps(audit_entries)
    assert raw_secret not in serialized_audit
    assert raw_email not in serialized_audit
    assert audit_entries[-1]["redacted_flag"] is True


# ---------------------------------------------------------------------------
# 4. Domain Allowlist Enforcement
# ---------------------------------------------------------------------------

def test_domain_allowlist_enforcement(
    isolated_privacy_env: Dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    network_policy_manager.update_policy(
        {"allow_web_search": True, "allowed_domains": ["docs.python.org"]}
    )

    called_urls: List[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 12) -> _MockHTTPResponse:
        called_urls.append(req.full_url)
        return _MockHTTPResponse(
            b"<html><body><h1>Python 3.12</h1><p>Allowed docs content.</p></body></html>",
            url=req.full_url,
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    blocked_obs, _ = validate_and_execute_copilot_tool(
        "fetch_web_page", {"url": "https://evil.com/exfiltrate"}, {}
    )
    assert blocked_obs["ok"] is False
    assert blocked_obs["error_code"] == "NETWORK_POLICY_BLOCKED"
    assert "allowed_domains" in blocked_obs["error"]
    assert called_urls == []

    # Lookalike domain must also fail closed
    lookalike_obs, _ = validate_and_execute_copilot_tool(
        "fetch_web_page", {"url": "https://docs.python.org.evil.com/phish"}, {}
    )
    assert lookalike_obs["ok"] is False
    assert called_urls == []

    allowed_obs, _ = validate_and_execute_copilot_tool(
        "fetch_web_page", {"url": "https://docs.python.org/3/library/json.html"}, {}
    )
    assert allowed_obs["ok"] is True
    assert "Allowed docs content." in allowed_obs["content"]
    assert called_urls == ["https://docs.python.org/3/library/json.html"]


# ---------------------------------------------------------------------------
# 5. HTML Parsing, Truncation, Network Errors & Audit Recording
# ---------------------------------------------------------------------------

def test_web_search_and_fetch_page_html_parsing_truncation_and_audit(
    isolated_privacy_env: Dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    network_policy_manager.update_policy({"allow_web_search": True})

    ddg_html = (
        "<html><head><script>console.log('ignored')</script></head><body>"
        "<div class='result'>"
        "<a class='result__a' href='//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2Flibrary%2Fhtml.parser.html&amp;rut=1'><b>html.parser</b> &mdash; Python Docs</a>"
        "<a class='result__snippet'>Simple <em>HTML</em> &amp; XHTML parser.</a>"
        "</div>"
        "<div class='result'>"
        "<a class='result__a' href='https://pandas.pydata.org/docs/'>Pandas Docs</a>"
        "<div class='result__snippet'>Data analysis toolkit.</div>"
        "</div>"
        "<div class='result'>"
        "<a class='result__a' href='https://duckdb.org/docs/'>DuckDB Docs</a>"
        "<div class='result__snippet'>In-process SQL OLAP.</div>"
        "</div>"
        "</body></html>"
    ).encode("utf-8")

    page_html = (
        "<html><head><title>Guide</title>"
        "<style>body { color: #000; }</style>"
        "<script>window.__secret = 'ignored';</script></head>"
        "<body><h1>DataPilot &amp; Privacy</h1>"
        "<p>First paragraph line.</p>"
        "<p>" + ("Word " * 120) + "</p>"
        "</body></html>"
    ).encode("utf-8")

    def _router_urlopen(req: urllib.request.Request, timeout: int = 12) -> _MockHTTPResponse:
        assert timeout == 12
        if "duckduckgo.com" in req.full_url:
            return _MockHTTPResponse(ddg_html, url=req.full_url)
        if "oversized" in req.full_url:
            huge_body = b"<html><body><p>" + (b"A" * 260_000) + b"</p></body></html>"
            return _MockHTTPResponse(huge_body, url=req.full_url)
        if "broken" in req.full_url:
            raise urllib.error.URLError("Connection refused")
        return _MockHTTPResponse(page_html, url=req.full_url)

    monkeypatch.setattr(urllib.request, "urlopen", _router_urlopen)

    # web_search honors max_results and unwraps uddg redirect URLs
    search_obs, _ = validate_and_execute_copilot_tool(
        "web_search", {"query": "python html parser", "max_results": 2}, {}
    )
    assert search_obs["ok"] is True
    assert search_obs["query_sent"] == "python html parser"
    assert search_obs["pii_redacted"] is False
    assert len(search_obs["results"]) == 2
    assert search_obs["results"][0] == {
        "title": "html.parser \u2014 Python Docs",
        "url": "https://docs.python.org/3/library/html.parser.html",
        "snippet": "Simple HTML & XHTML parser.",
    }
    assert search_obs["results"][1]["url"] == "https://pandas.pydata.org/docs/"

    # fetch_web_page strips script/style and truncates to max_chars
    fetch_obs, _ = validate_and_execute_copilot_tool(
        "fetch_web_page",
        {"url": "https://docs.python.org/3/library/html.parser.html", "max_chars": 250},
        {},
    )
    assert fetch_obs["ok"] is True
    assert fetch_obs["url"] == "https://docs.python.org/3/library/html.parser.html"
    assert fetch_obs["truncated"] is True
    assert len(fetch_obs["content"]) == 250
    assert "DataPilot & Privacy" in fetch_obs["content"]
    assert "First paragraph line." in fetch_obs["content"]
    assert "color: #000" not in fetch_obs["content"]
    assert "window.__secret" not in fetch_obs["content"]

    # fetch_web_page enforces 250_000-byte raw cap
    huge_obs, _ = validate_and_execute_copilot_tool(
        "fetch_web_page",
        {"url": "https://docs.python.org/oversized", "max_chars": 12000},
        {},
    )
    assert huge_obs["ok"] is True
    assert huge_obs["truncated"] is True

    # Network error returns clean failure + audit record
    err_obs, _ = validate_and_execute_copilot_tool(
        "fetch_web_page", {"url": "https://docs.python.org/broken"}, {}
    )
    assert err_obs["ok"] is False
    assert err_obs["error_code"] == "WEB_FETCH_ERROR"

    audit = network_policy_manager.get_audit_log()
    kinds = [e["kind"] for e in audit]
    statuses = [e["status"] for e in audit]
    assert "web_search" in kinds
    assert "fetch_web_page" in kinds
    assert "allowed" in statuses
    assert "error" in statuses


# ---------------------------------------------------------------------------
# 6. FastAPI /api/copilot/network-policy, /network-audit, & MCP CRUD + /test
# ---------------------------------------------------------------------------

def test_network_policy_audit_and_mcp_crud_api_endpoints(
    isolated_privacy_env: Dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    token = "privacy-crud-test-token"
    monkeypatch.setenv("DATAPILOT_API_TOKEN", token)
    headers = {"Authorization": f"Bearer {token}"}

    ws_dir = isolated_privacy_env["ws_dir"]
    mcp_script = ws_dir / "crud_mcp_server.py"
    _write_stdio_mcp_server(mcp_script)

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 12) -> _MockHTTPResponse:
        return _MockHTTPResponse(
            b"<html><body><a class='result__a' href='https://docs.python.org/3/'>Python</a>"
            b"<a class='result__snippet'>Python docs</a></body></html>",
            url=req.full_url,
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    with TestClient(app) as client:
        # Auth enforcement
        assert client.get("/api/copilot/network-policy").status_code == 401
        assert client.get("/api/copilot/network-audit").status_code == 401

        # GET /api/copilot/network-policy defaults
        get_pol = client.get("/api/copilot/network-policy", headers=headers)
        assert get_pol.status_code == 200
        pol_data = get_pol.json()
        assert pol_data["air_gap_mode"] is True
        assert pol_data["allow_web_search"] is False
        assert pol_data["allow_network_mcp"] is False
        assert pol_data["allowed_domains"] == []
        assert pol_data["pii_redact_outbound"] is True

        # POST /api/copilot/network-policy update & persistence
        upd_pol = client.post(
            "/api/copilot/network-policy",
            json={
                "allow_web_search": True,
                "allow_network_mcp": False,
                "allowed_domains": ["html.duckduckgo.com", "docs.python.org"],
                "pii_redact_outbound": True,
            },
            headers=headers,
        )
        assert upd_pol.status_code == 200
        upd_data = upd_pol.json()
        assert upd_data["allow_web_search"] is True
        assert upd_data["air_gap_mode"] is False
        assert upd_data["allowed_domains"] == ["html.duckduckgo.com", "docs.python.org"]
        assert isolated_privacy_env["policy_file"].is_file()

        # Invalid domain pattern rejected cleanly with 400
        bad_pol = client.post(
            "/api/copilot/network-policy",
            json={"allowed_domains": ["https://evil.com/path"]},
            headers=headers,
        )
        assert bad_pol.status_code == 400

        # Trigger web_search -> verify GET /api/copilot/network-audit
        ws_res, _ = validate_and_execute_copilot_tool(
            "web_search", {"query": "test sk-secret1234567890abcdef"}, {}
        )
        assert ws_res["ok"] is True

        audit_res = client.get("/api/copilot/network-audit", headers=headers)
        assert audit_res.status_code == 200
        audit_data = audit_res.json()
        assert isinstance(audit_data["entries"], list)
        assert len(audit_data["entries"]) >= 1
        assert audit_data["entries"][-1]["kind"] == "web_search"
        assert audit_data["entries"][-1]["status"] == "allowed"
        assert "sk-secret1234567890abcdef" not in json.dumps(audit_data["entries"])

        # POST /api/copilot/mcp/servers (nested config shape) -> real stdio server
        add_res = client.post(
            "/api/copilot/mcp/servers",
            json={
                "name": "crud_local_mcp",
                "config": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": [str(mcp_script)],
                    "cwd": str(ws_dir),
                },
            },
            headers=headers,
        )
        assert add_res.status_code == 200
        add_json = add_res.json()
        assert add_json["ok"] is True
        assert add_json["name"] == "crud_local_mcp"
        assert add_json["transport"] == "stdio"

        # POST /api/copilot/mcp/servers (flat config shape) -> remote server blocked by air-gap
        add_remote = client.post(
            "/api/copilot/mcp/servers",
            json={
                "name": "crud_remote_mcp",
                "transport": "http",
                "url": "https://docs.python.org/mcp",
            },
            headers=headers,
        )
        assert add_remote.status_code == 200
        assert add_remote.json()["allowed"] is False
        assert add_remote.json()["blocked_reason"] == "AIRGAP_BLOCKED"

        # Verify listed in GET /api/copilot/mcp/servers
        list_res = client.get("/api/copilot/mcp/servers", headers=headers)
        assert list_res.status_code == 200
        srv_map = {s["name"]: s for s in list_res.json()["servers"]}
        assert "crud_local_mcp" in srv_map
        assert "crud_remote_mcp" in srv_map

        # Local stdio is registered but cannot launch without a separately
        # hash-bound reduced-isolation grant when AppContainer is unavailable.
        test_res = client.post("/api/copilot/mcp/servers/crud_local_mcp/test", headers=headers)
        assert test_res.status_code == 200
        test_json = test_res.json()
        assert test_json["ok"] is False
        assert test_json["server"] == "crud_local_mcp"
        assert test_json["tool_count"] == 0
        assert test_json["error_code"] == "MCP_ISOLATION_UNAVAILABLE"

        # Test air-gapped remote server returns ok=False + AIRGAP_BLOCKED
        test_remote = client.post("/api/copilot/mcp/servers/crud_remote_mcp/test", headers=headers)
        assert test_remote.status_code == 200
        assert test_remote.json()["ok"] is False
        assert test_remote.json()["error_code"] == "AIRGAP_BLOCKED"

        # Hostile CRUD edge cases
        assert (
            client.post(
                "/api/copilot/mcp/servers",
                json={"name": "../escape", "config": {"transport": "stdio", "command": "python"}},
                headers=headers,
            ).status_code
            == 400
        )
        assert (
            client.post("/api/copilot/mcp/servers/nonexistent_srv/test", headers=headers).status_code
            == 404
        )
        assert (
            client.delete("/api/copilot/mcp/servers/nonexistent_srv", headers=headers).status_code
            == 404
        )

        # DELETE /api/copilot/mcp/servers/{name}
        del_res = client.delete("/api/copilot/mcp/servers/crud_local_mcp", headers=headers)
        assert del_res.status_code == 200
        assert del_res.json()["ok"] is True
        assert del_res.json()["removed"] is True

        # Verify removed from listing & idempotent 404 on second delete
        list_after = client.get("/api/copilot/mcp/servers", headers=headers).json()["servers"]
        assert "crud_local_mcp" not in {s["name"] for s in list_after}
        assert (
            client.delete("/api/copilot/mcp/servers/crud_local_mcp", headers=headers).status_code
            == 404
        )
