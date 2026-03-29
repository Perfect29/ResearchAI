from fastapi import APIRouter, HTTPException

from app.core.config import get_settings
from app.models.schemas import RetrievalDebugRequest, RetrievalDebugResponse
from app.services.qa import docs_to_retrieved_chunks, retrieve_for_question

router = APIRouter()


@router.post("/retrieval", response_model=RetrievalDebugResponse)
def retrieval_debug(body: RetrievalDebugRequest) -> RetrievalDebugResponse:
    settings = get_settings()
    k = body.top_k if body.top_k is not None else settings.retriever_top_k
    try:
        _, pairs = retrieve_for_question(
            body.question,
            top_k=k,
            file_id=body.file_id,
            settings=settings,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Retrieval failed: {e}") from e
    chunks = docs_to_retrieved_chunks(pairs)
    return RetrievalDebugResponse(question=body.question, top_k=k, chunks=chunks)
