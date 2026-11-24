"""
AI Planning Agent Module for DataPilot OS.

This module provides the AIPlanningAgent class responsible for dynamically
generating and executing multi-step analytical plans for complex user queries.
It breaks down abstract requests into actionable analytical steps.
"""

import logging
from typing import Any, Dict, List, Optional

import pandas as pd

# Configure logging for the planning agent
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)


class AIPlanningAgent:
    """
    Agent responsible for constructing and executing multi-step analytical plans.

    This class interprets complex queries and formulates a structured execution
    plan involving various analytical operations.
    """

    def __init__(self) -> None:
        """Initialize the AI Planning Agent."""
        logger.info("Initializing AIPlanningAgent")

    def construct_multi_step_plan(
        self, query_raw: str, parsed_intent: Any, df: pd.DataFrame
    ) -> List[Dict[str, Any]]:
        """
        Construct a structured multi-step plan array for a complex query.

        Args:
            query_raw (str): The raw string query from the user.
            parsed_intent (Any): The parsed intent representation of the query.
            df (pd.DataFrame): The dataframe representing the context for the plan.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries, where each dictionary
                                  represents a step in the execution plan.

        Raises:
            ValueError: If inputs are invalid or insufficient to create a plan.
        """
        logger.info(f"Constructing multi-step plan for query: '{query_raw}'")

        if not isinstance(query_raw, str) or not query_raw.strip():
            logger.error("Invalid query provided.")
            raise ValueError("Query string cannot be empty.")

        if df is None or df.empty:
            logger.warning("Dataframe is empty or None. The plan might be limited.")

        try:
            from modules.capability_registry import capability_registry

            if not isinstance(parsed_intent, dict):
                raise ValueError("Structured planner output is required.")
            commands = parsed_intent.get("commands")
            if not isinstance(commands, list):
                semantic_steps = parsed_intent.get("execution_plan")
                if isinstance(semantic_steps, list) and semantic_steps:
                    commands = [
                        {"tool": step.get("tool"), "arguments": step.get("arguments") or {}}
                        for step in semantic_steps
                        if isinstance(step, dict)
                    ]
                else:
                    commands = [parsed_intent]
            if not 1 <= len(commands) <= 8:
                raise ValueError("A plan must contain between 1 and 8 commands.")

            plan: List[Dict[str, Any]] = []
            for index, command in enumerate(commands, start=1):
                if not isinstance(command, dict):
                    raise ValueError(f"Plan command {index} must be an object.")
                tool_name = command.get("tool") or command.get("tool_name")
                spec = capability_registry.get_tool_spec(tool_name or "")
                if spec is None:
                    raise ValueError(f"Unsupported planner tool: {tool_name or '<missing>'}.")
                artifacts = [getattr(item, "value", str(item)) for item in spec.supported_artifacts]
                plan.append({
                    "step_number": index,
                    "step_name": spec.name,
                    "description": spec.description,
                    "action_type": spec.name,
                    "parameters": command.get("arguments") or {},
                    "requires_dataset": spec.requires_dataset,
                    "side_effect_level": spec.side_effect_level,
                    "expected_artifacts": artifacts,
                })

            logger.info(f"Successfully constructed {len(plan)} step plan.")
            return plan

        except Exception as e:
            logger.error(f"Error constructing plan: {e}")
            raise

    def plan_query(
        self,
        query_raw: str,
        df: Optional[pd.DataFrame] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Use the canonical LLM planner and live ToolSpecs without executing a tool."""
        from backend.investigation.campaign_planner import InvestigationCampaignPlanner

        if df is not None and not df.empty and InvestigationCampaignPlanner.is_investigation_query(query_raw):
            try:
                commands = InvestigationCampaignPlanner.decompose_investigation(
                    query_raw=query_raw, df=df, context=context
                )
                steps = self.construct_multi_step_plan(query_raw, {"commands": commands}, df)
                return {
                    "intent_type": "investigation",
                    "commands": commands,
                    "execution_plan": steps,
                    "is_investigation": True,
                }
            except Exception as exc:
                logger.exception("Autonomous investigation plan construction failed")
                return {
                    "error_code": "INTENT_PLAN_INVALID",
                    "error_message": str(exc),
                    "intent_type": "investigation",
                }

        from backend.intelligence.ollama_service import ollama_service
        from modules.semantic_planner import SemanticPlanner

        readiness = ollama_service.verify_ready()
        if not readiness.ready:
            return {
                "error_code": readiness.error_code or "INTENT_PLANNER_UNAVAILABLE",
                "error_message": readiness.error_message or "Ollama Intent Planner is unavailable.",
            }

        intent = SemanticPlanner.extract_semantic_intent(
            query_raw=query_raw,
            df=df,
            conversation_history=conversation_history,
            context=context,
        )
        if not isinstance(intent, dict) or not intent:
            return {
                "error_code": "INTENT_PLAN_INVALID",
                "error_message": "The LLM planner did not return a valid structured plan.",
            }
        is_clarification = bool(intent.get("is_ambiguous") or intent.get("tool") == "clarification_needed")
        if intent.get("error_code") and not is_clarification:
            return intent

        try:
            if is_clarification:
                reason = (
                    intent.get("clarification")
                    or intent.get("ambiguity_reason")
                    or intent.get("error_message")
                    or "User input is required before execution."
                )
                review_command = {
                    "tool": "clarification_needed",
                    "arguments": {"reason": reason},
                }
                return {
                    **intent,
                    "needs_review": True,
                    "commands": [review_command],
                    "execution_plan": self.construct_multi_step_plan(query_raw, review_command, df),
                }
            steps = self.construct_multi_step_plan(query_raw, intent, df)
            commands = [
                {"tool": step["action_type"], "arguments": step["parameters"]}
                for step in steps
            ]
            return {**intent, "commands": commands, "execution_plan": steps}
        except Exception as exc:
            logger.exception("Plan construction failed closed")
            return {**intent, "error_code": "INTENT_PLAN_INVALID", "error_message": str(exc)}

    def execute_plan_step(self, step_dict: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
        """
        Execute an individual plan step.

        This method acts as an interface to the Capability Registry to execute
        the specified action.

        Args:
            step_dict (Dict[str, Any]): Dictionary defining the step to execute.
            df (pd.DataFrame): The dataframe context for the execution.

        Returns:
            Dict[str, Any]: The output of the step execution, including generated
                            code (if applicable) and text insights.

        Raises:
            KeyError: If the step dictionary is missing required keys.
            Exception: For execution failures.
        """
        logger.info(f"Executing step {step_dict.get('step_number', 'Unknown')}: {step_dict.get('step_name', 'Unnamed')}")

        try:
            if 'action_type' not in step_dict:
                raise KeyError("step_dict must contain an 'action_type' key.")

            raise RuntimeError(
                "PlanningAgent is plan-only. Execute validated steps through QueryOrchestrator."
            )

        except KeyError as ke:
             logger.error(f"Invalid step definition: {ke}")
             raise
        except Exception as e:
            logger.error(f"Failed to execute step: {e}")
            return {
                "step": step_dict.get("step_number"),
                "status": "error",
                "error_message": str(e)
            }


# Global Singleton Instance
planning_agent = AIPlanningAgent()
