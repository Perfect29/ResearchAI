from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import DocumentInfo, IngestResponse
from app.services.ingestion import ingest_upload, list_documents

router = APIRouter()


@router.post("/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)) -> IngestResponse:
    try:
        return await ingest_upload(file)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}") from e


@router.get("", response_model=list[DocumentInfo])
def get_documents() -> list[DocumentInfo]:
    return list_documents()
