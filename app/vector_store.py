from collections import Counter
import json
import math
import os
import re
import threading
import faiss
import numpy as np

# all-MiniLM-L6-v2 produces 384-dimension normalized vectors
DIMENSION = 384
STORE_DIR = os.getenv("VECTOR_STORE_DIR", "data/vector_store")
INDEX_PATH = os.path.join(STORE_DIR, "index.faiss")
CHUNKS_PATH = os.path.join(STORE_DIR, "chunks.json")

_lock = threading.Lock()


def _create_empty_index() -> faiss.IndexFlatIP:
    return faiss.IndexFlatIP(DIMENSION)


def _load_store() -> tuple[faiss.IndexFlatIP, list[dict]]:
    os.makedirs(STORE_DIR, exist_ok=True)
    if os.path.exists(INDEX_PATH) and os.path.exists(CHUNKS_PATH):
        loaded_index = faiss.read_index(INDEX_PATH)
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            loaded_chunks = json.load(f)
        if loaded_index.ntotal == len(loaded_chunks):
            return loaded_index, loaded_chunks
    return _create_empty_index(), []


def _save_store() -> None:
    os.makedirs(STORE_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(stored_chunks, f, ensure_ascii=False, indent=2)


index, stored_chunks = _load_store()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _bm25_scores(query: str, candidate_indices: list[int], k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
    """Compute lightweight BM25 keyword scores over candidate chunk indices."""
    query_tokens = _tokenize(query)
    if not query_tokens or not candidate_indices:
        return {}

    docs_tokens = {idx: _tokenize(stored_chunks[idx]["text"]) for idx in candidate_indices}
    avgdl = sum(len(toks) for toks in docs_tokens.values()) / len(candidate_indices)
    if avgdl == 0:
        return {}

    n_docs = len(candidate_indices)
    df = Counter()
    for toks in docs_tokens.values():
        for term in set(toks):
            df[term] += 1

    scores = {}
    for idx, toks in docs_tokens.items():
        tf = Counter(toks)
        doc_len = len(toks)
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            freq = tf[term]
            denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * (freq * (k1 + 1.0)) / denom
        scores[idx] = score

    return scores


def add_vectors(vectors, chunks: list[dict | str]) -> None:
    """Add embeddings and chunk metadata to the persistent FAISS store."""
    if len(chunks) == 0:
        return

    normalized_chunks = [
        c if isinstance(c, dict) else {"text": str(c), "source": "unknown", "page": None}
        for c in chunks
    ]
    vectors_np = np.array(vectors, dtype="float32")
    if vectors_np.ndim == 1:
        vectors_np = vectors_np.reshape(1, -1)

    with _lock:
        index.add(vectors_np)
        stored_chunks.extend(normalized_chunks)
        _save_store()


def delete_document(source: str) -> int:
    """Remove all chunks belonging to a source document and rebuild the FAISS index."""
    global index, stored_chunks

    with _lock:
        keep_indices = [i for i, chunk in enumerate(stored_chunks) if chunk.get("source") != source]
        removed_count = len(stored_chunks) - len(keep_indices)
        if removed_count == 0:
            return 0

        new_index = _create_empty_index()
        if keep_indices:
            kept_vectors = np.vstack([index.reconstruct(i) for i in keep_indices]).astype("float32")
            new_index.add(kept_vectors)

        index = new_index
        stored_chunks = [stored_chunks[i] for i in keep_indices]
        _save_store()
        return removed_count


def list_documents() -> list[dict]:
    """Return indexed source filenames and their chunk counts."""
    with _lock:
        counts = Counter(chunk.get("source", "unknown") for chunk in stored_chunks)
    return [{"source": src, "chunks": count} for src, count in sorted(counts.items())]


def search(
    query_vector,
    top_k: int = 5,
    query_text: str | None = None,
    sources: list[str] | None = None,
    min_score: float = 0.15,
) -> list[dict]:
    """Hybrid search combining FAISS dense similarity with optional BM25 keyword boost."""
    with _lock:
        total = len(stored_chunks)
        if total == 0 or index.ntotal == 0:
            return []

        allowed_sources = set(sources) if sources else None
        candidate_indices = [
            i for i, c in enumerate(stored_chunks)
            if allowed_sources is None or c.get("source") in allowed_sources
        ]
        if not candidate_indices:
            return []

        query_np = np.array([query_vector], dtype="float32")
        fetch_k = min(total, max(top_k * 4, 20))
        scores_arr, indices_arr = index.search(query_np, fetch_k)

        dense_scores = {}
        for score, idx in zip(scores_arr[0], indices_arr[0]):
            if 0 <= idx < total and (allowed_sources is None or stored_chunks[idx].get("source") in allowed_sources):
                dense_scores[int(idx)] = float(score)

        bm25 = _bm25_scores(query_text, list(dense_scores.keys())) if query_text else {}
        max_bm25 = max(bm25.values(), default=0.0)

        ranked = []
        for idx, dense_score in dense_scores.items():
            if dense_score < min_score:
                continue
            bm25_norm = (bm25.get(idx, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            combined = 0.75 * dense_score + 0.25 * bm25_norm
            chunk = stored_chunks[idx]
            ranked.append(
                {
                    "text": chunk["text"],
                    "source": chunk.get("source", "unknown"),
                    "page": chunk.get("page"),
                    "score": round(dense_score, 4),
                    "_combined": combined,
                }
            )

        ranked.sort(key=lambda item: item["_combined"], reverse=True)
        results = []
        for item in ranked[:top_k]:
            item.pop("_combined", None)
            results.append(item)

        return results
