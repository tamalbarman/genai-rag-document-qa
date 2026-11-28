from collections import defaultdict, deque
import hmac
import json
import logging
import os
import threading
import time
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.document_processor import process_document
from app.embedding_service import embed_texts
from app.guardrails import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    ensure_within_directory,
    is_valid_file_header,
    sanitize_filename,
    validate_question,
)
from app.llm_service import (
    build_messages,
    generate_answer,
    list_models,
    resolve_model,
    rewrite_query,
    stream_answer,
)
from app.reranker_service import rerank
from app.vector_store import add_vectors, delete_document, list_documents, search

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

RAG_API_KEY = os.getenv("RAG_API_KEY", "").strip()
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
    if origin.strip()
]

app = FastAPI(title="RAG Document Q&A API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def verify_api_key(request: Request) -> None:
    """Enforce API key authentication when RAG_API_KEY is configured."""
    if not RAG_API_KEY:
        return

    provided = request.headers.get("X-API-Key", "").strip()
    if not provided:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            provided = auth_header[7:].strip()

    if not provided or not hmac.compare_digest(provided, RAG_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def enforce_rate_limit(request: Request) -> None:
    """Sliding-window per-IP rate limiter."""
    if RATE_LIMIT_PER_MINUTE <= 0:
        return

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - 60.0

    with _rate_lock:
        bucket = _rate_buckets[client_ip]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_PER_MINUTE:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait before sending more requests.",
            )
        bucket.append(now)


class ChatMessage(BaseModel):
    role: str
    content: str


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    model: str | None = None
    sources: list[str] | None = None
    history: list[ChatMessage] | None = None
    top_k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
async def health():
    return {"status": "ok", "auth_enabled": bool(RAG_API_KEY)}


@app.get("/models", dependencies=[Depends(verify_api_key)])
async def get_models():
    models = await list_models()
    default_model = await resolve_model()
    return {"models": models, "default": default_model}


@app.get("/documents", dependencies=[Depends(verify_api_key)])
async def get_documents():
    return {"documents": list_documents()}


@app.delete("/documents/{filename}", dependencies=[Depends(verify_api_key)])
async def remove_document(filename: str):
    try:
        safe_name = sanitize_filename(filename)
        file_path = ensure_within_directory(UPLOAD_DIR, os.path.join(UPLOAD_DIR, safe_name))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    removed_chunks = delete_document(safe_name)
    file_removed = False
    if os.path.exists(file_path):
        os.remove(file_path)
        file_removed = True

    if removed_chunks == 0 and not file_removed:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    return {
        "message": f"Deleted '{safe_name}'",
        "chunks_removed": removed_chunks,
    }


@app.post("/upload", dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)])
async def upload_document(file: UploadFile = File(...)):
    try:
        safe_name = sanitize_filename(file.filename)
        file_path = ensure_within_directory(UPLOAD_DIR, os.path.join(UPLOAD_DIR, safe_name))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    total_bytes = 0
    first_chunk = True
    try:
        with open(file_path, "wb") as buffer:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                if first_chunk:
                    first_chunk = False
                    if not is_valid_file_header(safe_name, chunk[:64]):
                        raise HTTPException(
                            status_code=400,
                            detail="Invalid file content for the uploaded file extension.",
                        )
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
                    )
                buffer.write(chunk)
    except HTTPException:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise
    except Exception:
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.exception("Failed saving uploaded file '%s'", safe_name)
        raise HTTPException(status_code=500, detail="Failed to process uploaded file.")

    if total_bytes == 0:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        records = process_document(file_path, safe_name)
    except Exception:
        if os.path.exists(file_path):
            os.remove(file_path)
        logger.exception("Failed parsing document '%s'", safe_name)
        raise HTTPException(status_code=400, detail="Could not parse uploaded document.")

    if not records:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in this file (it may be empty or scanned).",
        )

    delete_document(safe_name)

    texts = [r["text"] for r in records]
    vectors = embed_texts(texts)
    add_vectors(vectors, records)

    return {
        "message": f"Uploaded and indexed '{safe_name}'",
        "filename": safe_name,
        "chunks_stored": len(records),
    }


@app.post("/ask", dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)])
async def ask_question(request: QuestionRequest):
    ok, result = validate_question(request.question)
    if not ok:
        raise HTTPException(status_code=400, detail=result)

    question = result
    resolved_model = await resolve_model(request.model)
    history = [m.model_dump() for m in request.history] if request.history else None
    search_query = await rewrite_query(question, history=history, model=resolved_model)

    query_vector = embed_texts([search_query])[0]
    candidates = search(
        query_vector,
        top_k=max(request.top_k * 3, 15),
        query_text=search_query,
        sources=request.sources,
    )
    retrieved_chunks = rerank(search_query, candidates, top_k=request.top_k)

    if not retrieved_chunks:
        return {
            "question": question,
            "rewritten_query": search_query,
            "answer": "No relevant content found in the uploaded documents.",
            "model": resolved_model,
            "sources": [],
        }

    messages = build_messages(question, retrieved_chunks, history=history)
    answer = await generate_answer(messages, model=resolved_model)

    return {
        "question": question,
        "rewritten_query": search_query,
        "answer": answer,
        "model": resolved_model,
        "sources": retrieved_chunks,
    }


@app.post("/ask/stream", dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)])
async def ask_question_stream(request: QuestionRequest):
    ok, result = validate_question(request.question)
    if not ok:
        raise HTTPException(status_code=400, detail=result)

    question = result
    resolved_model = await resolve_model(request.model)
    history = [m.model_dump() for m in request.history] if request.history else None
    search_query = await rewrite_query(question, history=history, model=resolved_model)

    query_vector = embed_texts([search_query])[0]
    candidates = search(
        query_vector,
        top_k=max(request.top_k * 3, 15),
        query_text=search_query,
        sources=request.sources,
    )
    retrieved_chunks = rerank(search_query, candidates, top_k=request.top_k)

    async def event_stream():
        yield json.dumps(
            {
                "type": "sources",
                "model": resolved_model,
                "rewritten_query": search_query,
                "sources": retrieved_chunks,
            }
        ) + "\n"

        if not retrieved_chunks:
            yield json.dumps(
                {
                    "type": "token",
                    "content": "No relevant content found in the uploaded documents.",
                }
            ) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
            return

        messages = build_messages(question, retrieved_chunks, history=history)
        async for token in stream_answer(messages, model=resolved_model):
            yield json.dumps({"type": "token", "content": token}) + "\n"

        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
