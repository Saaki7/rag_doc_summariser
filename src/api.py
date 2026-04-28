from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil
import tempfile
from pathlib import Path

from src.document_loader import load_document, split_documents
from src.vector_store import get_embeddings, get_vector_store
from src.rag_pipeline import query_with_sources

app = FastAPI(title="RAG API", description="Retrieval Augmented Generation with local LLM")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_embeddings = None
_vector_store = None


def _get_store():
    global _embeddings, _vector_store
    if _vector_store is None:
        _embeddings = get_embeddings()
        _vector_store = get_vector_store(_embeddings)
    return _vector_store


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    num_chunks: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        result = query_with_sources(request.question, _get_store())
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
async def ingest_file(file: UploadFile = File(...)):
    suffix = Path(file.filename).suffix.lower()
    supported = {".pdf", ".txt", ".md", ".docx"}
    if suffix not in supported:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        docs = load_document(tmp_path)
        chunks = split_documents(docs)
        store = _get_store()
        store.add_documents(chunks)
        return {"message": f"Ingested {len(chunks)} chunks from '{file.filename}'"}
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.delete("/reset")
def reset_store():
    global _vector_store
    store = _get_store()
    store.delete_collection()
    _vector_store = None
    return {"message": "Vector store cleared"}
