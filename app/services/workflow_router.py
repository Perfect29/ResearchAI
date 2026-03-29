from app.core.config import get_settings
from app.deps import get_llm
from app.models.schemas import ChatResponse, WorkflowMode
from app.rag.chains import (
    run_compare,
    run_key_concepts,
    run_qa,
    run_study_notes,
    run_summarize,
    run_with_history,
)
from app.services.evaluation_logger import log_interaction
from app.services.qa import (
    _context_blob,
    build_citations_from_docs,
    docs_to_retrieved_chunks,
    retrieve_broad,
    retrieve_for_compare,
    retrieve_for_question,
)
from app.services.session_memory import format_history


def run_workflow(
    mode: WorkflowMode,
    question: str,
    session_id: str,
    *,
    file_id: str | None = None,
    compare_file_id_a: str | None = None,
    compare_file_id_b: str | None = None,
    debug_retrieval: bool = False,
    use_memory: bool = True,
) -> ChatResponse:
    settings = get_settings()
    history = format_history(session_id) if use_memory else ""
    llm = get_llm()

    docs: list = []
    pairs: list = []

    if mode == WorkflowMode.qa_over_docs:
        docs, pairs = retrieve_for_question(question, settings=settings, file_id=file_id)
        if not docs:
            answer = (
                "No indexed documents match your library yet, or retrieval returned nothing. "
                "Upload files first."
            )
            return ChatResponse(
                answer=answer,
                citations=[],
                retrieved_chunks=[],
                mode=mode,
            )
        if history:
            answer = run_with_history(llm, docs, question, history)
        else:
            answer = run_qa(llm, docs, question)

    elif mode == WorkflowMode.summarize_doc:
        focus = question.strip() or None
        docs, pairs = retrieve_broad(file_id=file_id, settings=settings)
        if not docs:
            answer = "No content retrieved. Upload a document or pick a file when multiple exist."
            return ChatResponse(answer=answer, citations=[], retrieved_chunks=[], mode=mode)
        answer = run_summarize(llm, docs, focus=focus)

    elif mode == WorkflowMode.extract_key_concepts:
        docs, pairs = retrieve_broad(file_id=file_id, settings=settings)
        if not docs:
            answer = "No content retrieved. Upload a document first."
            return ChatResponse(answer=answer, citations=[], retrieved_chunks=[], mode=mode)
        answer = run_key_concepts(llm, docs)

    elif mode == WorkflowMode.generate_notes:
        docs, pairs = retrieve_broad(file_id=file_id, settings=settings)
        if not docs:
            answer = "No content retrieved. Upload a document first."
            return ChatResponse(answer=answer, citations=[], retrieved_chunks=[], mode=mode)
        answer = run_study_notes(llm, docs)

    elif mode == WorkflowMode.compare_docs:
        if not compare_file_id_a or not compare_file_id_b:
            return ChatResponse(
                answer=(
                    "Compare mode requires two documents. "
                    "Select compare_file_id_a and compare_file_id_b."
                ),
                citations=[],
                retrieved_chunks=[],
                mode=mode,
            )
        q = question.strip() or "What are the main similarities and differences?"
        docs, pairs = retrieve_for_compare(
            q,
            compare_file_id_a,
            compare_file_id_b,
            settings=settings,
        )
        if not docs:
            answer = "No chunks retrieved for comparison. Ensure both documents are ingested."
            return ChatResponse(answer=answer, citations=[], retrieved_chunks=[], mode=mode)
        answer = run_compare(llm, docs, question=question.strip() or None)
    else:
        answer = f"Unknown mode: {mode}"
        return ChatResponse(answer=answer, citations=[], retrieved_chunks=[], mode=mode)

    citations = build_citations_from_docs(docs)
    retrieved_chunks = docs_to_retrieved_chunks(pairs) if debug_retrieval else []

    log_interaction(
        question=question or mode.value,
        retrieved_context=_context_blob(docs),
        answer=answer,
        mode=mode.value,
        extra={"session_id": session_id, "file_id": file_id},
    )

    return ChatResponse(
        answer=answer,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
        mode=mode,
    )
