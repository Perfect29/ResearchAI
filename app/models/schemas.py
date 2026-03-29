from enum import Enum
from pydantic import BaseModel, Field


class WorkflowMode(str, Enum):
    qa_over_docs = "qa_over_docs"
    summarize_doc = "summarize_doc"
    compare_docs = "compare_docs"
    extract_key_concepts = "extract_key_concepts"
    generate_notes = "generate_notes"


class DocumentInfo(BaseModel):
    file_id: str
    file_name: str
    stored_path: str
    ingested_at: str
    chunk_count: int = 0


class IngestResponse(BaseModel):
    file_id: str
    file_name: str
    chunks_indexed: int
    message: str


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: str
    question: str
    mode: WorkflowMode = WorkflowMode.qa_over_docs
    file_id: str | None = None
    compare_file_id_a: str | None = None
    compare_file_id_b: str | None = None
    debug_retrieval: bool = False


class Citation(BaseModel):
    file_name: str
    page: int | None = None
    chunk_id: str | None = None
    excerpt: str = Field(default="", description="Short excerpt from the chunk")


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list["RetrievedChunk"] = Field(default_factory=list)
    mode: WorkflowMode


class RetrievedChunk(BaseModel):
    file_name: str
    file_id: str | None = None
    page: int | None = None
    chunk_id: str | None = None
    score: float | None = None
    text: str


class RetrievalDebugRequest(BaseModel):
    question: str
    top_k: int | None = None
    file_id: str | None = None


class RetrievalDebugResponse(BaseModel):
    question: str
    top_k: int
    chunks: list[RetrievedChunk]


class WorkflowRequest(BaseModel):
    session_id: str
    mode: WorkflowMode
    question: str | None = None
    file_id: str | None = None
    compare_file_id_a: str | None = None
    compare_file_id_b: str | None = None
    debug_retrieval: bool = False


class WorkflowResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    mode: WorkflowMode
