from fastapi import APIRouter, HTTPException

from app.models.schemas import WorkflowMode, WorkflowRequest, WorkflowResponse
from app.services.workflow_router import run_workflow

router = APIRouter()


@router.post("/run", response_model=WorkflowResponse)
def run(req: WorkflowRequest) -> WorkflowResponse:
    q = req.question or ""
    if req.mode == WorkflowMode.qa_over_docs and not q.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty for QA mode.")
    try:
        out = run_workflow(
            req.mode,
            q,
            req.session_id,
            file_id=req.file_id,
            compare_file_id_a=req.compare_file_id_a,
            compare_file_id_b=req.compare_file_id_b,
            debug_retrieval=req.debug_retrieval,
            use_memory=False,
        )
        return WorkflowResponse(
            answer=out.answer,
            citations=out.citations,
            retrieved_chunks=out.retrieved_chunks,
            mode=out.mode,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model or retrieval error: {e}") from e
