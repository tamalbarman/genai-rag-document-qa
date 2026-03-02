import os
import shutil
from fastapi import FastAPI, UploadFile, File
from app.document_processor import extract_text_from_pdf, chunk_text
from app.embedding_service import embed_texts
from app.vector_store import add_vectors, search
from app.llm_service import generate_answer
from fastapi import Body
from pydantic import BaseModel

app = FastAPI()

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extract text
    text = extract_text_from_pdf(file_path)

    # Chunk text
    chunks = chunk_text(text)

    # Generate embeddings
    vectors = embed_texts(chunks)

    # Store in FAISS
    add_vectors(vectors, chunks)

    return {
        "message": "File uploaded",
        "chunks_stored": len(chunks)
    }

class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    question = request.question

    query_vector = embed_texts([question])[0]
    retrieved_chunks = search(query_vector)

    if not retrieved_chunks:
        return {
            "question": question,
            "answer": "No relevant content found in document.",
            "sources": []
        }

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are a helpful document assistant.

Based on the provided context, determine the main topic of the document.

Use reasonable inference if the topic is strongly implied.
Do not use outside knowledge.

Context:
{context}

Question:
{question}

Answer:
"""

    answer = await generate_answer(prompt)

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved_chunks
    }