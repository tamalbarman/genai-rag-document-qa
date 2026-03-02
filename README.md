# 📄 RAG Document Question Answering System

A full-stack Retrieval-Augmented Generation (RAG) system built with:

- FastAPI (Backend API)
- FAISS (Vector Search)
- SentenceTransformers (Embeddings)
- Ollama (Local LLM)
- Streamlit (Frontend UI)

This project allows users to upload PDF documents and ask questions grounded strictly in the document content.

---

## 🚀 Features

- 📤 Upload PDF documents
- ✂️ Automatic text chunking
- 🧠 Semantic embeddings (MiniLM)
- 🔎 Vector similarity search with FAISS
- 🤖 Local LLM inference via Ollama
- 💬 Chat-style Streamlit interface
- 📚 Source transparency (retrieved chunks shown)
- 🛡️ Hallucination-controlled prompting

---

## 🏗️ Architecture

Streamlit UI
↓
FastAPI Backend
↓
Chunking → Embeddings → FAISS
↑
User Question → Retrieval → Context Injection → LLM → Answer

---

## 📂 Project Structure

rag-document-qa/
│
├── app/
│ ├── main.py
│ ├── document_processor.py
│ ├── embedding_service.py
│ ├── vector_store.py
│ └── llm_service.py
│
├── data/
│ └── uploads/
│
├── frontend.py
├── requirements.txt
└── README.md

---

## ⚙️ Tech Stack

| Layer      | Technology                              |
| ---------- | --------------------------------------- |
| Backend    | FastAPI                                 |
| Frontend   | Streamlit                               |
| Embeddings | SentenceTransformers (all-MiniLM-L6-v2) |
| Vector DB  | FAISS                                   |
| LLM        | Ollama (Mistral / Phi3)                 |
| Language   | Python 3.11                             |

---

## 🧪 How It Works

1. User uploads a PDF
2. Text is extracted and chunked
3. Chunks are embedded into 384-dimension vectors
4. Vectors are stored in FAISS
5. User asks a question
6. Question is embedded
7. Similar chunks are retrieved
8. Context is injected into prompt
9. Local LLM generates grounded answer

---

## 🛠 Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/yourusername/rag-document-qa.git
cd rag-document-qa
2️⃣ Create Virtual Environment
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Install Ollama

Download from:
https://ollama.com

Pull a lightweight model:

ollama pull phi3:mini

or

ollama pull mistral
▶️ Running the Application
Start Backend
uvicorn app.main:app --reload
Start Frontend
streamlit run frontend.py
🌐 API Endpoints
Upload Document
POST /upload

Uploads and indexes a PDF.

Ask Question
POST /ask

Request Body:

{
  "question": "What is the main topic?"
}

Response:

{
  "question": "...",
  "answer": "...",
  "sources": [...]
}
⚠️ Current Limitations

FAISS index is in-memory (reset on restart)

No document separation (all chunks stored together)

No authentication

CPU-based inference (slower than GPU)

🚀 Future Improvements

Persistent FAISS index

Multi-document support with metadata filtering

Streaming token responses

Hybrid search (BM25 + Vector)

Authentication & multi-user support

Docker deployment

Cloud-ready architecture

🎯 Learning Outcomes

This project demonstrates:

Retrieval-Augmented Generation (RAG)

Vector embeddings

Semantic search

LLM prompt engineering

Local model inference

Full-stack GenAI application development

📜 License

MIT License


---

# 💡 Pro Tip for GitHub

After uploading:

- Add a short demo GIF (screen recording)
- Add screenshots of:
  - Upload page
  - Chat interface
  - Source expansion
- Add “⭐ If you found this useful, consider starring the repo”

That increases credibility.

---

# 🎯 What This Project Shows Recruiters

It proves you understand:

- RAG architecture
- Vector databases
- LLM integration
- Backend API design
- Full-stack AI systems
- Debugging real infra issues

This is not a toy script.
This is a structured AI system.

---

If you want, I can also:

- Write a professional LinkedIn post for this
- Help you structure this as a portfolio project
- Convert it into Docker production setup
- Upgrade it into Agentic RAG

What’s next?
```
