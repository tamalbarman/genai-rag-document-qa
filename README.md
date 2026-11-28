# RAG Document Question Answering System

A local, full-stack Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **FAISS + BM25 Hybrid Search**, **Cross-Encoder Reranking**, **SentenceTransformers**, **Ollama (Qwen)**, and **Streamlit**.

Upload PDF documents, ask questions in a streaming chat UI, and get grounded answers with filename and page citations.

---

## Features

- **Local LLM via Ollama (Qwen-ready):** Auto-detects installed Ollama models (preferring `qwen*`) and streams responses via `/api/chat`.
- **Hybrid Search + Reranking:** Combines dense semantic search (`FAISS` + `all-MiniLM-L6-v2`) with `BM25` keyword scoring, then re-ranks candidates with a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
- **Conversational Query Rewriting:** Rewrites follow-up questions into standalone search queries using recent chat history.
- **Persistent Vector Store:** Saves the FAISS index and chunk metadata (`source`, `page`) to `data/vector_store/` across restarts.
- **Multi-Format Ingestion:** Supports `.pdf`, `.txt`, and `.md` files with sentence-aware chunking and page metadata.
- **Containerized Deployment:** Includes `Dockerfile` and `docker-compose.yml` for one-command Docker startup.
- **RAG Evaluation:** Includes `eval/evaluate_rag.py` to measure groundedness and end-to-end latency.
- **Production Guardrails:** Prompt-injection filtering, `<context>` delimiting, secret redaction, optional API key auth, CORS, per-IP rate limiting, and PDF magic-byte/size validation.
- **Clean Streaming Chat UI:** Multi-file PDF upload, document filtering, `top_k` controls, compact citations, and Markdown transcript export.

---

## Architecture

```text
Streamlit UI (frontend.py)
   │  GET /health, /models, /documents
   │  POST /upload, /ask/stream
   ▼
FastAPI Backend (app/main.py)
   ├── Security Guardrails (app/guardrails.py)
   ├── PDF Extraction & Chunking (app/document_processor.py)
   ├── Embeddings: all-MiniLM-L6-v2 (app/embedding_service.py)
   ├── Persistent FAISS + BM25 Store (app/vector_store.py)
   ├── Cross-Encoder Reranker (app/reranker_service.py)
   └── Ollama /api/chat + Query Rewriting (app/llm_service.py)
```

---

## Project Structure

```text
genai-rag-document-qa/
├── app/
│   ├── main.py                # FastAPI routes (/upload, /ask, /ask/stream, /documents, /models)
│   ├── guardrails.py          # Input/upload validation, prompt-injection & secret redaction
│   ├── document_processor.py  # Page-aware PDF extraction & sentence-aware chunking
│   ├── embedding_service.py   # SentenceTransformer embedding wrapper
│   ├── vector_store.py        # Persistent FAISS + BM25 hybrid search
│   ├── reranker_service.py    # Cross-encoder reranking with fallback
│   └── llm_service.py         # Ollama /api/chat streaming & query rewriting
├── tests/
│   ├── test_document_processor.py
│   ├── test_guardrails.py
│   └── test_ai_enhancements.py
├── frontend.py                # Streamlit chat UI
├── start.sh                   # One-command launcher for backend + frontend
├── .env.example               # Optional environment configuration
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start Ollama & Pull a Qwen Model
Install Ollama from [ollama.com](https://ollama.com), then run:
```bash
ollama pull qwen2.5:3b
ollama serve
```
*(Any installed `qwen*` model in `ollama list` is picked up automatically.)*

### 3. Run the Application
Use the included launcher script:
```bash
chmod +x start.sh
./start.sh
```
Or start with Docker Compose:
```bash
docker compose up --build
```
Or start both services manually in separate terminals:
```bash
uvicorn app.main:app --reload
streamlit run frontend.py
```

---

## Configuration

Copy `.env.example` to `.env` (or export variables in your shell) to customize defaults:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Override default Ollama model tag |
| `RAG_API_URL` | `http://127.0.0.1:8000` | FastAPI backend URL used by Streamlit |
| `VECTOR_STORE_DIR` | `data/vector_store` | Directory for persisted FAISS index & chunks |
| `ENABLE_RERANKER` | `true` | Enable cross-encoder reranking |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model name |
| `RAG_API_KEY` | *(empty)* | Optional API key enforced via `X-API-Key` or Bearer token |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP rate limit for `/upload`, `/ask`, `/ask/stream` |
| `MAX_UPLOAD_MB` | `20` | Maximum allowed PDF upload size in MB |

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Backend health check |
| `GET` | `/models` | List installed Ollama models and resolved default |
| `GET` | `/documents` | List indexed PDFs and chunk counts |
| `POST` | `/upload` | Upload and index a PDF (`multipart/form-data`) |
| `DELETE` | `/documents/{filename}` | Remove a document from the index and disk |
| `POST` | `/ask` | Ask a question (JSON response with `answer`, `rewritten_query`, `sources`) |
| `POST` | `/ask/stream` | Ask a question (NDJSON streaming tokens + `sources`) |

### Example `curl` Requests
```bash
# Upload a PDF
curl -F "file=@sample.pdf" http://127.0.0.1:8000/upload

# Ask a question
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key takeaways?"}'
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

MIT License
