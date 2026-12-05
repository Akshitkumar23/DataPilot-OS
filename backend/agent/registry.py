"""
DataPilot OS — Agent Tool & Capability Registry.
Provides dynamic capability registration, schema discovery, tool dispatching,
and declarative policy-based approval evaluation for the Local Workspace Agent.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set

from backend.agent.permissions import AgentPolicy
from backend.agent.execution_context import (
    ApprovalOutcome,
    ToolExecutionContext,
    classify_tool_approval,
)
from backend.agent.tools import ToolResult

logger = logging.getLogger(__name__)


class ToolCategory(str, Enum):
    READ_ONLY = "READ_ONLY"
    WORKSPACE_WRITE = "WORKSPACE_WRITE"
    DESTRUCTIVE = "DESTRUCTIVE"
    EXECUTE_COMMAND = "EXECUTE_COMMAND"
    VERIFICATION = "VERIFICATION"


@dataclass
class AgentTool:
    name: str
    description: str
    signature: str
    category: ToolCategory
    handler: Callable[..., ToolResult]
    parameters_schema: Dict[str, Any] = field(default_factory=dict)
    prompt_note: Optional[str] = None

    def requires_approval(self, policy: AgentPolicy) -> bool:
        """Evaluates whether this tool requires explicit human approval under the given policy."""
        if policy == AgentPolicy.REVIEW:
            return True
        elif policy == AgentPolicy.AUTO_EDIT:
            return self.category in (
                ToolCategory.DESTRUCTIVE,
                ToolCategory.EXECUTE_COMMAND,
            )
        elif policy == AgentPolicy.AUTONOMOUS:
            return self.category == ToolCategory.DESTRUCTIVE
        return True


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, AgentTool] = {}

    def register(self, tool: AgentTool) -> None:
        """Registers a tool in the capability registry."""
        self._tools[tool.name] = tool
        logger.debug(f"Registered agent tool: {tool.name} (category: {tool.category})")

    def unregister(self, name: str) -> bool:
        """Unregisters a tool (primarily for dynamic test fixtures)."""
        if name in self._tools:
            del self._tools[name]
            return True
        return False

    def get(self, name: str) -> Optional[AgentTool]:
        return self._tools.get(name)

    def is_valid_tool(self, name: str) -> bool:
        return name in self._tools

    def get_valid_tool_names(self) -> Set[str]:
        return set(self._tools.keys())

    def list_tools(self) -> List[AgentTool]:
        return list(self._tools.values())

    def format_system_prompt_tools(self) -> str:
        """Generates the formatted tool specification list for the planner's system prompt."""
        lines = []
        for tool in self._tools.values():
            entry = f"- {tool.signature}"
            if tool.prompt_note:
                entry += f"  # {tool.prompt_note}"
            lines.append(entry)
        return "\n".join(lines)

    def evaluate_step_approval(self, tool_name: str, policy: AgentPolicy) -> bool:
        """Determines if a proposed tool call requires approval under the given policy."""
        tool = self._tools.get(tool_name)
        if not tool:
            return True  # Fail-closed for unknown tools
        return tool.requires_approval(policy)

    def dispatch(
        self,
        tool_name: str,
        args: Dict[str, Any],
        task_id: str,
        execution_context: Optional[ToolExecutionContext] = None,
    ) -> ToolResult:
        """Dispatches execution to the registered tool handler."""
        tool = self._tools.get(tool_name)
        if not tool:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                error=f"Unrecognized tool '{tool_name}'",
                error_code="UNKNOWN_TOOL",
            )

        if execution_context is None:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                error="A server-issued tool execution context is required.",
                error_code="EXECUTION_CONTEXT_REQUIRED",
            )

        kwargs = dict(args)
        if execution_context is not None:
            from backend.agent.permissions import workspace_registry

            if not isinstance(execution_context, ToolExecutionContext):
                return ToolResult(success=False, tool_name=tool_name, error="Invalid tool execution context.", error_code="INVALID_EXECUTION_CONTEXT")
            if not execution_context.is_internal_trusted:
                if execution_context.task_id != task_id:
                    return ToolResult(success=False, tool_name=tool_name, error="Execution context task binding mismatch.", error_code="EXECUTION_CONTEXT_MISMATCH")
                if (
                    execution_context.policy_version != workspace_registry.get_policy_version()
                    or execution_context.scope_version != workspace_registry.get_scope_version()
                    or execution_context.policy != workspace_registry.get_policy().value
                    or execution_context.expanded_scope != workspace_registry.get_expanded_filesystem_scope()
                ):
                    return ToolResult(success=False, tool_name=tool_name, error="Access policy or scope changed; request a fresh approval.", error_code="STALE_EXECUTION_CONTEXT")

                effect = "read_only" if tool.category in {ToolCategory.READ_ONLY, ToolCategory.VERIFICATION} else "mutating"
                decision = classify_tool_approval(
                    execution_context.policy,
                    tool_name,
                    kwargs,
                    effect,
                    destructive=tool.category == ToolCategory.DESTRUCTIVE,
                    expanded_scope=execution_context.expanded_scope,
                )
                if decision.outcome is ApprovalOutcome.DENY:
                    return ToolResult(success=False, tool_name=tool_name, error=decision.reason, error_code="TOOL_DENIED", metadata={"side_effect_level": decision.side_effect_level})
                if decision.requires_approval and not execution_context.approval_token:
                    return ToolResult(
                        success=False,
                        tool_name=tool_name,
                        error=decision.reason,
                        error_code="APPROVAL_REQUIRED",
                        metadata={
                            "status": "AWAITING_APPROVAL",
                            "side_effect_level": decision.side_effect_level,
                            "policy": execution_context.policy,
                            "policy_version": execution_context.policy_version,
                            "scope_version": execution_context.scope_version,
                        },
                    )
                if execution_context.approval_token:
                    kwargs.setdefault("approval_token", execution_context.approval_token)
        # Check if the tool handler expects task_id
        try:
            sig = inspect.signature(tool.handler)
            if "approval_token" not in sig.parameters:
                kwargs.pop("approval_token", None)
            if "task_id" in sig.parameters and "task_id" not in kwargs:
                kwargs["task_id"] = task_id
            if "run_id" in sig.parameters and "run_id" not in kwargs:
                kwargs["run_id"] = task_id
        except Exception:
            pass

        try:
            return tool.handler(**kwargs)
        except Exception as exc:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                error=f"Tool execution failed: {str(exc)}",
                error_code="TOOL_EXECUTION_EXCEPTION",
            )


# Global singleton registry
agent_tool_registry = ToolRegistry()


def register_tool(
    name: str,
    description: str,
    signature: str,
    category: ToolCategory,
    parameters_schema: Optional[Dict[str, Any]] = None,
    prompt_note: Optional[str] = None,
):
    """Decorator to register a tool into the global capability registry."""
    def decorator(fn: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
        tool = AgentTool(
            name=name,
            description=description,
            signature=signature,
            category=category,
            handler=fn,
            parameters_schema=parameters_schema or {},
            prompt_note=prompt_note,
        )
        agent_tool_registry.register(tool)
        return fn
    return decorator


def _initialize_default_tools():
    """Initializes and registers all standard DataPilot OS Local Workspace Agent tools."""
    from backend.agent import tools

    agent_tool_registry.register(
        AgentTool(
            name="list_directory",
            description="Lists files and folders within an authorized path with bounded traversal.",
            signature="list_directory(path: str, recursive: bool = False, max_depth: int = 2)",
            category=ToolCategory.READ_ONLY,
            handler=tools.list_directory,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="get_file_metadata",
            description="Retrieves metadata, size, line count, permissions, and SHA-256 for a file.",
            signature="get_file_metadata(path: str)",
            category=ToolCategory.READ_ONLY,
            handler=tools.get_file_metadata,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="read_file",
            description="Reads text content from an authorized file with optional line bounds.",
            signature="read_file(path: str, line_start: int = None, line_end: int = None)",
            category=ToolCategory.READ_ONLY,
            handler=tools.read_file,
            prompt_note="Use relative path (e.g. 'main.py', 'src/code.py').",
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="search_files",
            description="Searches for files matching a glob pattern within the workspace.",
            signature="search_files(pattern: str = '*')",
            category=ToolCategory.READ_ONLY,
            handler=tools.search_files,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="search_file_contents",
            description="Searches for text matches across files within the workspace.",
            signature="search_file_contents(query: str)",
            category=ToolCategory.READ_ONLY,
            handler=tools.search_file_contents,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="create_directory",
            description="Creates a new directory within the authorized workspace.",
            signature="create_directory(path: str)",
            category=ToolCategory.WORKSPACE_WRITE,
            handler=tools.create_directory,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="create_file",
            description="Creates a new file with the specified content.",
            signature="create_file(path: str, content: str, overwrite: bool = False)",
            category=ToolCategory.WORKSPACE_WRITE,
            handler=tools.create_file,
            prompt_note="Use relative path (e.g. 'notes.txt', 'src/new.py').",
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="apply_file_patch",
            description="Atomically updates an existing file with optimistic concurrency validation.",
            signature="apply_file_patch(path: str, new_content: str)",
            category=ToolCategory.WORKSPACE_WRITE,
            handler=tools.apply_file_patch,
            prompt_note="Use relative path (e.g. 'src/module.py'). expected_hash is optional and should be omitted unless an exact SHA-256 hex string is known.",
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="move_file",
            description="Moves or renames a file within the authorized workspace.",
            signature="move_file(source_path: str, target_path: str)",
            category=ToolCategory.WORKSPACE_WRITE,
            handler=tools.move_file,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="delete_file",
            description="Safely deletes an authorized file.",
            signature="delete_file(path: str, explicit_confirmed: bool = False)",
            category=ToolCategory.DESTRUCTIVE,
            handler=tools.delete_file,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="execute_command",
            description="Executes a command safely under the Windows subprocess runner with process tree termination.",
            signature="execute_command(command: str)",
            category=ToolCategory.EXECUTE_COMMAND,
            handler=tools.execute_command,
            prompt_note="Runs a command in the workspace. All outputs and exit codes are captured automatically.",
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="get_diff",
            description="Computes a unified diff between current file contents and proposed content.",
            signature="get_diff(path: str, new_content: str)",
            category=ToolCategory.READ_ONLY,
            handler=tools.get_diff,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="run_verification",
            description="Executes post-task verification checks against the workspace.",
            signature="run_verification(task_id: str, checks: list)",
            category=ToolCategory.VERIFICATION,
            handler=tools.run_verification,
            prompt_note="Internal runner; do not call as plan step. Define checks in verification_criteria.",
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="inspect_project_structure",
            description="Inspects an authorized workspace to identify project type, manifests, dependencies, and entry points.",
            signature="inspect_project_structure()",
            category=ToolCategory.READ_ONLY,
            handler=tools.inspect_project_structure,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="trace_code_relationships",
            description="Traces definitions, call sites, and imports for a function, class, or symbol across the workspace.",
            signature="trace_code_relationships(target_symbol: str, target_file: str = None)",
            category=ToolCategory.READ_ONLY,
            handler=tools.trace_code_relationships,
        )
    )

    agent_tool_registry.register(
        AgentTool(
            name="analyze_dataset",
            description="Loads an authorized tabular dataset (.csv, .tsv, .parquet, .xlsx) source-native to profile its quality, inspect columns, or run analytical queries through DataPilot's data engine.",
            signature="analyze_dataset(path: str, operation: str = 'profile', query: str = None)",
            category=ToolCategory.READ_ONLY,
            handler=tools.analyze_dataset,
        )
    )


# Automatically initialize default standard tools on module load
_initialize_default_tools()
