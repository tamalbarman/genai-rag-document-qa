import faiss
import numpy as np

# all-MiniLM-L6-v2 produces 384 dimension vectors
dimension = 384

# Inner Product index (since we normalized embeddings)
index = faiss.IndexFlatIP(dimension)

# We need to store chunks in memory temporarily
stored_chunks = []


def add_vectors(vectors, chunks):
    global stored_chunks

    vectors = np.array(vectors).astype("float32")
    index.add(vectors)

    stored_chunks.extend(chunks)


def search(query_vector, top_k=5):
    query_vector = np.array([query_vector]).astype("float32")

    scores, indices = index.search(query_vector, top_k)

    results = []
    for i in indices[0]:
        if i < len(stored_chunks):
            results.append(stored_chunks[i])

    return results