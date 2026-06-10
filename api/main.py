from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.document_ops import ingest_pdf, list_documents, query_document

app = FastAPI(title="TRAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=8)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/documents")
def get_documents() -> dict:
    return {"documents": list_documents()}


@app.post("/upload_document")
async def upload_document(
    file: UploadFile = File(...),
    force_rebuild: bool = Form(False),
) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    try:
        file_bytes = await file.read()
        return ingest_pdf(file_bytes=file_bytes, filename=file.filename, force_rebuild=force_rebuild)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc


@app.post("/query")
def query(payload: QueryRequest) -> dict:
    try:
        return query_document(
            question=payload.question.strip(),
            document_id=payload.document_id,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc
