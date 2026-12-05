"""
DataPilot OS — Results API Router.
"""
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from typing import Dict, Any, Optional
from pydantic import BaseModel

from backend.results.interpreter import result_interpreter
from backend.results.validator import result_validator, ResultValidationReport
from backend.core.error_states import DataPilotError

# Assuming execution_runner is available
try:
    from backend.execution.runner import execution_runner
except ImportError:
    execution_runner = None

router = APIRouter(prefix="/api/results", tags=["results"])

class ResultsValidateRequest(BaseModel):
    execution_id: str
    intent: Dict[str, Any]
    code_version: Optional[str] = "1.0"

class ResultsInterpretRequest(BaseModel):
    execution_id: str
    user_query: str
    intent: Dict[str, Any]

def _validate_execution_record(record: Any, intent: Dict[str, Any], code_version: Optional[str]) -> ResultValidationReport:
    """Validate an execution record using ResultValidator and return a ResultValidationReport."""
    exec_result = getattr(record, "result", None) or getattr(record, "sandbox_result", None)
    if hasattr(result_validator, "validate"):
        return result_validator.validate(exec_result, intent, code_version)

    from backend.ds_engine.code_generator import CodeVersion
    cv = CodeVersion(
        version_id=str(code_version or "1.0"),
        workflow_id=getattr(record, "workflow_id", "wf_results"),
        node_id=getattr(record, "node_id", "node_results"),
        purpose=str(intent.get("purpose") or intent.get("intent_type") or "GENERAL"),
        code=str(getattr(record, "code_version_id", "")),
        expected_outputs=list(intent.get("expected_outputs") or []),
        created_at=str(getattr(record, "started_at", "") or ""),
    )
    payload: Dict[str, Any] = (
        exec_result if isinstance(exec_result, dict)
        else {
            "stdout": getattr(exec_result, "stdout", ""),
            "plot_images": getattr(exec_result, "plots", []),
        }
    )
    res = result_validator.validate_result(cv, payload)
    return ResultValidationReport(
        is_valid=res.is_valid,
        evidence_sufficient=res.is_valid and not res.issues,
        warnings=list(res.issues),
    )


@router.post("/validate")
async def validate_result(request: ResultsValidateRequest):
    if not execution_runner:
        return JSONResponse(status_code=500, content={"error": "NO_RUNNER"})
        
    record = execution_runner.get_status(request.execution_id)
    exec_result = getattr(record, "result", None) or getattr(record, "sandbox_result", None) if record else None
    if not record or not exec_result:
        return JSONResponse(status_code=404, content={"error": "NOT_FOUND"})
        
    report = _validate_execution_record(record, request.intent, request.code_version)
    return report.model_dump()

@router.post("/interpret")
async def interpret_result(request: ResultsInterpretRequest):
    if not execution_runner:
        return JSONResponse(status_code=500, content={"error": "NO_RUNNER"})
        
    record = execution_runner.get_status(request.execution_id)
    exec_result = getattr(record, "result", None) or getattr(record, "sandbox_result", None) if record else None
    if not record or not exec_result:
        return JSONResponse(status_code=404, content={"error": "NOT_FOUND"})
        
    report = _validate_execution_record(record, request.intent, "1.0")
    artifacts = getattr(record, "artifacts", None) or []
    
    result = result_interpreter.interpret(report, exec_result, artifacts, request.user_query, request.intent)
    if isinstance(result, DataPilotError):
        return JSONResponse(status_code=400, content={"error": result.code, "message": result.message})
        
    return result.model_dump()

@router.get("/{execution_id}")
async def get_execution_result(execution_id: str):
    if not execution_runner:
        return JSONResponse(status_code=500, content={"error": "NO_RUNNER"})
        
    record = execution_runner.get_status(execution_id)
    if not record:
        return JSONResponse(status_code=404, content={"error": "NOT_FOUND"})
        
    return {
        "execution_record": record.model_dump() if hasattr(record, "model_dump") else record,
        "artifacts": [a.model_dump() if hasattr(a, "model_dump") else a for a in record.artifacts] if hasattr(record, "artifacts") else [],
        "validation_report": None # Can be generated if needed
    }
