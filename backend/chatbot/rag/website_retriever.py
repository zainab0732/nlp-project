# backend/chatbot/rag/website_retriever.py

import numpy as np
from .embeddings import get_embeddings_model
from .website_loader import load_website_chunks


def create_website_vector_db(embedding_model=None):
    """
    Loads website chunks, computes embeddings, normalizes them,
    and returns a simple vector DB in-memory.
    """

    # Require caller to pass an embedding model; otherwise attempt to create one.
    if embedding_model is None:
        try:
            embedding_model = get_embeddings_model()
            print("ℹ️ create_website_vector_db: Created a fresh embedding model")
        except Exception as e:
            print(f"❌ create_website_vector_db: failed to create embedding model: {e}")
            return None

    chunks = load_website_chunks()
    if not chunks:
        print("⚠️ No website chunks found. Vector DB not created.")
        return None

    texts = [c["text"] for c in chunks]
    urls = [c["url"] for c in chunks]

    # Compute embeddings
    try:
        embeddings = embedding_model.embed_documents(texts)
    except Exception as e:
        print(f"❌ Embedding error: {e}")
        return None

    embeddings = np.array(embeddings, dtype=float)

    # Normalize vectors
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    embeddings = embeddings / norms

    vectordb = {
        "embeddings": embeddings,
        "texts": texts,
        "urls": urls
    }

    print(f"✅ Website vector DB created with {len(texts)} chunks")
    return vectordb
