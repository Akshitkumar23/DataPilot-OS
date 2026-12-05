"""
DataPilot OS — Copilot Extensions API Router.
Exposes REST endpoints for skills discovery/loading, plugin toggling,
MCP bridge inspection, and background task management under `/api/copilot`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from backend.agent.background_tasks import background_task_manager
from backend.agent.mcp_bridge import MCPBridgeError, mcp_bridge
from backend.agent.network_policy import network_policy_manager
from backend.agent.plugin_manager import plugin_manager
from backend.agent.skills_loader import skill_registry

router = APIRouter(prefix="/api/copilot", tags=["copilot-extensions"])


class PluginToggleRequest(BaseModel):
    enabled: bool = Field(..., description="Whether the plugin should be enabled or disabled")


class NetworkPolicyUpdateRequest(BaseModel):
    air_gap_mode: Optional[bool] = Field(default=None, description="Enable/disable strict air-gap mode")
    allow_web_search: Optional[bool] = Field(default=None, description="Allow PII-redacted outbound web search & fetch")
    allow_network_mcp: Optional[bool] = Field(default=None, description="Allow remote HTTP/SSE MCP servers")
    allow_cloud_llm: Optional[bool] = Field(default=None, description="Allow PII-redacted outbound cloud/remote LLM endpoints")
    allowed_domains: Optional[List[str]] = Field(default=None, description="Optional domain allowlist for outbound requests")
    pii_redact_outbound: Optional[bool] = Field(default=None, description="Redact PII and secrets from outbound requests")


class MCPServerCreateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = Field(..., min_length=1, description="Unique MCP server name")
    config: Optional[Dict[str, Any]] = Field(default=None, description="MCP server configuration object")


def _mcp_bridge_http_error(exc: MCPBridgeError) -> HTTPException:
    if exc.code == "UNKNOWN_SERVER":
        status_code = 404
    elif exc.code in {
        "AIRGAP_BLOCKED", "SERVER_DISABLED", "PATH_NOT_AUTHORIZED", "NO_AUTHORIZED_WORKSPACE",
        "NETWORK_POLICY_BLOCKED", "MCP_ISOLATION_UNAVAILABLE", "MCP_ISOLATION_APPROVAL_REQUIRED",
    }:
        status_code = 403
    else:
        status_code = 400
    return HTTPException(
        status_code=status_code,
        detail={"code": exc.code, "message": exc.message, "server": exc.server_name},
    )


@router.get("/skills")
def list_skills():
    """List metadata for all discovered built-in, plugin, and workspace skills."""
    skills = skill_registry.list_skills()
    return {"skills": skills, "count": len(skills)}


@router.get("/skills/{name}")
def get_skill(name: str):
    """Load full SKILL.md instructions and metadata for a specific skill."""
    skill = skill_registry.load_skill(name)
    if skill is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "SKILL_NOT_FOUND", "message": f"Skill '{name}' not found."},
        )
    return skill


@router.get("/plugins")
def list_plugins():
    """List all discovered plugins along with their current enabled state."""
    plugins = plugin_manager.list_plugins()
    return {"plugins": plugins, "count": len(plugins)}


@router.post("/plugins/{plugin_id}/toggle")
def toggle_plugin(plugin_id: str, req: PluginToggleRequest):
    """Enable or disable a local plugin and persist the updated toggle state."""
    result = plugin_manager.toggle_plugin(plugin_id, req.enabled)
    if not result.get("ok"):
        status_code = 404 if result.get("error_code") == "PLUGIN_NOT_FOUND" else 400
        raise HTTPException(status_code=status_code, detail=result)
    return result


@router.get("/mcp/servers")
def list_mcp_servers():
    """List configured MCP servers and their air-gap/connection status."""
    servers = mcp_bridge.list_servers()
    return {"servers": servers, "count": len(servers)}


@router.get("/mcp/tools")
def list_mcp_tools(server: Optional[str] = Query(default=None, description="Optional MCP server filter")):
    """List available MCP tools across configured, enabled, and allowed servers."""
    try:
        tools = mcp_bridge.list_tools(server_name=server)
    except MCPBridgeError as exc:
        raise _mcp_bridge_http_error(exc)
    return {"tools": tools, "count": len(tools)}


@router.post("/mcp/servers")
def add_mcp_server(req: MCPServerCreateRequest):
    """Register or update an MCP server configuration in `.datapilot/mcp_servers.json`."""
    config: Dict[str, Any] = dict(req.config) if isinstance(req.config, dict) else {}
    if req.model_extra:
        for k, v in req.model_extra.items():
            config.setdefault(k, v)
    try:
        return mcp_bridge.add_server(req.name, config)
    except MCPBridgeError as exc:
        raise _mcp_bridge_http_error(exc)


@router.delete("/mcp/servers/{name}")
def remove_mcp_server(name: str):
    """Remove a configured MCP server from `.datapilot/mcp_servers.json` and close its session."""
    try:
        removed = mcp_bridge.remove_server(name)
    except MCPBridgeError as exc:
        raise _mcp_bridge_http_error(exc)
    if not removed:
        raise HTTPException(
            status_code=404,
            detail={"code": "UNKNOWN_SERVER", "message": f"MCP server '{name}' not found.", "server": name},
        )
    return {"ok": True, "name": name.strip(), "removed": True}


@router.post("/mcp/servers/{name}/test")
def test_mcp_server(name: str):
    """Test connectivity and tool discovery for a configured MCP server."""
    res = mcp_bridge.test_server(name)
    if not res.get("ok"):
        err_code = res.get("error_code")
        if err_code == "UNKNOWN_SERVER":
            raise HTTPException(
                status_code=404,
                detail={"code": "UNKNOWN_SERVER", "message": res.get("error") or f"MCP server '{name}' not found.", "server": name},
            )
        if err_code == "INVALID_SERVER_NAME":
            raise HTTPException(
                status_code=400,
                detail={"code": "INVALID_SERVER_NAME", "message": res.get("error") or "Invalid server name.", "server": name},
            )
    return res


@router.get("/network-policy")
def get_network_policy():
    """Return the active Copilot network privacy & air-gap policy."""
    return network_policy_manager.get_policy()


@router.post("/network-policy")
def update_network_policy(req: NetworkPolicyUpdateRequest):
    """Update and persist Copilot network privacy & air-gap policy toggles/allowlists."""
    updates = req.model_dump(exclude_none=True)
    try:
        return network_policy_manager.update_policy(updates)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "INVALID_NETWORK_POLICY", "message": str(exc)},
        )


@router.get("/network-audit")
def get_network_audit(limit: int = Query(default=50, ge=1, le=200)):
    """Return recent PII-free outbound network audit entries."""
    entries = network_policy_manager.get_audit_log(limit=limit)
    return {"entries": entries, "count": len(entries)}


@router.get("/tasks")
def list_background_tasks():
    """List all tracked workspace background tasks and their current lifecycle status."""
    tasks = background_task_manager.list_tasks()
    return {"tasks": tasks, "count": len(tasks)}


@router.post("/tasks/{task_id}/stop")
def stop_background_task(task_id: str):
    """Stop a running workspace background task cleanly."""
    result = background_task_manager.stop(task_id)
    if not result.get("ok"):
        status_code = 404 if result.get("error_code") == "TASK_NOT_FOUND" else 400
        raise HTTPException(status_code=status_code, detail=result)
    return result
