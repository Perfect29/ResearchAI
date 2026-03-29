from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, documents, workflows
from app.api.routes.eval import router as eval_router
from app.core.config import get_settings

app = FastAPI(
    title="Research Copilot API",
    description="RAG-backed document assistant with workflow routing and evaluation hooks.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router, prefix="/api/documents", tags=["documents"])
app.include_router(chat.router, prefix="/api/chat", tags=["chat"])
app.include_router(workflows.router, prefix="/api/workflows", tags=["workflows"])
app.include_router(eval_router, prefix="/api/eval", tags=["evaluation"])


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "openai_configured": bool(s.openai_api_key),
        "chroma_path": str(s.vectorstore_dir),
    }
