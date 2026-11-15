"""
DataPilot OS — Intent Engine.
Converts natural language user queries into structured analytical intents
using ModelGateway schema-constrained structured output.

STRICT ZERO SILENT FALLBACK RULE:
If model generation fails, times out, or the provider is offline, return INTENT_INCOMPLETE error.
NO keyword matching fallback. NO template regex guessing. NO hallucinated mock intents.

Different phrasings of the same analytical request produce deterministic, schema-validated intents.
"""
from typing import List, Dict, Any, Optional, Tuple, Union
from pydantic import BaseModel, Field
import logging

from backend.core.error_states import ErrorState, DataPilotError
from backend.intelligence.model_gateway import model_gateway, ModelRequest, ProviderType

logger = logging.getLogger(__name__)


class IntentSchema(BaseModel):
    objective: str = ""                       # What the user wants to achieve
    analysis_type: str = "analytics"          # e.g. 'time_series', 'comparison', 'correlation', 'distribution'
    metrics: List[str] = Field(default_factory=list)  # Column names or computed metrics to measure
    dimensions: List[str] = Field(default_factory=list)  # Grouping dimensions (product, region, customer_type)
    time_dimension: Optional[str] = None      # Date/time column if temporal analysis
    operations: List[str] = Field(default_factory=list)  # e.g. ['trend_analysis', 'group_comparison', 'ranking']
    visualizations: List[str] = Field(default_factory=list)  # e.g. ['line_chart', 'bar_chart', 'heatmap']
    filters: List[Dict[str, Any]] = Field(default_factory=list)  # e.g. [{"column": "region", "operator": "==", "value": "North"}]
    requires_clarification: bool = False
    clarification_questions: List[str] = Field(default_factory=list)
    intent_complete: bool = True
    ambiguities: List[str] = Field(default_factory=list)  # Detected ambiguities
    assumptions: List[str] = Field(default_factory=list)  # Assumptions made (shown to user)
    confidence: str = "high"            # 'high', 'medium', 'low'


class IntentEngine:
    def _build_dataset_context_prompt(self, dataset_context: dict) -> str:
        """Formats dataset context for the LLM prompt."""
        prompt_parts = ["Dataset Context:"]
        
        columns = dataset_context.get("columns", [])
        if columns:
            prompt_parts.append("Columns:")
            for col in columns:
                if isinstance(col, str):
                    name = col
                    dtype = "Unknown"
                    semantic = ""
                    sample = []
                elif isinstance(col, dict):
                    name = col.get("name", "Unknown")
                    dtype = col.get("type", "Unknown")
                    semantic = col.get("semantic_type", "")
                    sample = col.get("sample_values", [])
                else:
                    name = str(col)
                    dtype = "Unknown"
                    semantic = ""
                    sample = []
                
                col_str = f" - {name} ({dtype})"
                if semantic:
                    col_str += f" | Semantic: {semantic}"
                if sample:
                    col_str += f" | Samples: {sample[:3]}"
                prompt_parts.append(col_str)
        else:
            prompt_parts.append("No column information available.")
            
        return "\n".join(prompt_parts)

    def _validate_intent_against_dataset(self, intent: IntentSchema, dataset_context: dict) -> Tuple[bool, List[str]]:
        """Checks if mentioned columns/metrics actually exist in the dataset."""
        is_valid = True
        issues = []
        
        raw_columns = dataset_context.get("columns", [])
        available_columns = []
        for col in raw_columns:
            if isinstance(col, dict):
                col_name = col.get("name", "")
                if col_name:
                    available_columns.append(col_name)
            elif isinstance(col, str) and col:
                available_columns.append(col)

        available_columns_lower = {col.lower(): col for col in available_columns}
        
        # Check metrics
        validated_metrics = []
        for metric in intent.metrics:
            if metric.lower() in available_columns_lower:
                validated_metrics.append(available_columns_lower[metric.lower()])
            else:
                issues.append(f"Metric column '{metric}' not found in dataset.")
                is_valid = False
        if is_valid:
            intent.metrics = validated_metrics

        # Check dimensions
        validated_dimensions = []
        for dim in intent.dimensions:
            if dim.lower() in available_columns_lower:
                validated_dimensions.append(available_columns_lower[dim.lower()])
            else:
                issues.append(f"Dimension column '{dim}' not found in dataset.")
                is_valid = False
        if is_valid:
            intent.dimensions = validated_dimensions

        # Check time dimension
        if intent.time_dimension:
            if intent.time_dimension.lower() in available_columns_lower:
                intent.time_dimension = available_columns_lower[intent.time_dimension.lower()]
            else:
                issues.append(f"Time dimension column '{intent.time_dimension}' not found in dataset.")
                is_valid = False

        return is_valid, issues

    def analyze(
        self, 
        user_query: str, 
        dataset_context: dict, 
        conversation_history: Optional[List[Dict[str, Any]]] = None, 
        available_capabilities: Optional[List[str]] = None,
        timeout_sec: float = 60.0,
    ) -> Union[IntentSchema, DataPilotError]:
        """
        Converts natural language user query into structured analytical IntentSchema.
        Enforces Strict Zero Silent Fallback Rule: fails loudly with DataPilotError if model fails.
        """
        if not dataset_context or not isinstance(dataset_context, dict):
            return DataPilotError(
                code=ErrorState.DATASET_NOT_CONNECTED,
                message="No active dataset context provided.",
                stage="intent_engine",
                recoverable=True,
                required_action="Connect a dataset first."
            )
            
        context_str = self._build_dataset_context_prompt(dataset_context)
        
        system_prompt = (
            "You are the DataPilot OS Analytical Intent Engine.\n"
            "Your sole objective is to parse natural language user requests into a structured analytical plan "
            "conforming strictly to the provided JSON schema.\n"
            "STRICT RULES:\n"
            "1. Output MUST be valid JSON conforming strictly to the requested schema.\n"
            "2. Never compute mathematical operations or fabricate analysis results.\n"
            "3. Ground all metrics, dimensions, time_dimension, and filters in the provided dataset context columns.\n"
            "4. If requested columns or operations are ambiguous or missing from the dataset context, populate 'ambiguities' "
            "and set 'requires_clarification': true, 'intent_complete': false.\n"
            "5. Zero silent fallback: do not invent column names or default schemas."
        )

        prompt_parts = [
            context_str,
            f"\nUser Query: {user_query}"
        ]
        if conversation_history:
            history_lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in conversation_history[-5:]]
            prompt_parts.append("\nRecent Conversation:\n" + "\n".join(history_lines))
        if available_capabilities:
            prompt_parts.append(f"\nAvailable Capabilities: {', '.join(available_capabilities)}")

        prompt_str = "\n\n".join(prompt_parts)

        try:
            req = ModelRequest(
                prompt=prompt_str,
                system_prompt=system_prompt,
                response_schema=IntentSchema,
                temperature=0.0,
                timeout_sec=timeout_sec,
            )
            resp = model_gateway.generate_structured(req)
            
            if not resp.success:
                provider_name = resp.provider or (
                    model_gateway.config.active_provider.value
                    if hasattr(model_gateway.config.active_provider, "value")
                    else str(model_gateway.config.active_provider)
                )
                return DataPilotError(
                    code=ErrorState.INTENT_INCOMPLETE,
                    message=f"Model provider '{provider_name}' failed: {resp.error_message}",
                    stage="intent_engine",
                    recoverable=True,
                    required_action=f"Check model provider '{provider_name}' status or switch provider in settings"
                )
                
            intent = IntentSchema.model_validate(resp.parsed_json or {})
            
        except Exception as e:
            logger.error(f"Failed to generate intent via ModelGateway: {e}")
            return DataPilotError(
                code=ErrorState.INTENT_INCOMPLETE,
                message=f"Error processing intent: {str(e)}",
                stage="intent_engine",
                recoverable=True,
                required_action="Provide a clearer query or verify model connectivity"
            )

        is_valid, issues = self._validate_intent_against_dataset(intent, dataset_context)
        
        if not is_valid:
            intent.ambiguities.extend(issues)
            intent.requires_clarification = True
            intent.intent_complete = False

        return intent

    def is_equivalent(self, intent_a: IntentSchema, intent_b: IntentSchema) -> bool:
        """Returns True if two intents have the same analysis_type and overlapping operations."""
        if intent_a.analysis_type != intent_b.analysis_type:
            return False
            
        ops_a = set(intent_a.operations)
        ops_b = set(intent_b.operations)
        
        return bool(ops_a.intersection(ops_b))


intent_engine = IntentEngine()
