from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_texts(texts):
    return model.encode(texts, normalize_embeddings=True)

# if __name__ == "__main__":
#     vectors = embed_texts(["Hello world"])
#     print("Vector shape:", vectors.shape)