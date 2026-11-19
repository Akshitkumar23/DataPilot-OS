"""
DataPilot OS — Graph API Router.
"""
from fastapi import APIRouter, HTTPException
from typing import Dict, Any, Optional
from pydantic import BaseModel

router = APIRouter(prefix="/api/graph", tags=["graph"])

_active_graphs: Dict[str, dict] = {}

class GraphRunRequest(BaseModel):
    workflow_id: str
    intent: Dict[str, Any]
    dataset_id: str

@router.get("/{graph_id}/state")
async def get_graph_state(graph_id: str):
    state = _active_graphs.get(graph_id)
    if state:
        return state
    return {"status": "NOT_FOUND"}

@router.post("/run")
async def run_graph(request: GraphRunRequest):
    raise HTTPException(
        status_code=501,
        detail={
            "error_code": "GRAPH_EXECUTION_NOT_IMPLEMENTED",
            "message": "Graph execution is not connected; no workflow was started.",
        },
    )
