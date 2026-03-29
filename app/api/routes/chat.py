from fastapi import APIRouter, HTTPException

from app.models.schemas import ChatRequest, ChatResponse, WorkflowMode
from app.services.session_memory import append_message
from app.services.workflow_router import run_workflow

router = APIRouter()


@router.post("", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if req.mode == WorkflowMode.qa_over_docs and not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty for QA mode.")
    try:
        user_line = req.question.strip() or f"[{req.mode.value}]"
        append_message(req.session_id, "user", user_line)
        out = run_workflow(
            req.mode,
            req.question,
            req.session_id,
            file_id=req.file_id,
            compare_file_id_a=req.compare_file_id_a,
            compare_file_id_b=req.compare_file_id_b,
            debug_retrieval=req.debug_retrieval,
            use_memory=True,
        )
        append_message(req.session_id, "assistant", out.answer)
        return out
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model or retrieval error: {e}") from e
