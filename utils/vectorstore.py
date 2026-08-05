import os
import pickle
import numpy as np
import faiss
from dotenv import load_dotenv

load_dotenv()

FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH")
METADATA_PATH = os.getenv("METADATA_PATH")


# ----------------------------------------
# SAVE INDEX + METADATA
# ----------------------------------------
def save_faiss(index, metadata):
    """Save FAISS index and metadata."""
    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)

    faiss.write_index(index, FAISS_INDEX_PATH)
    print("✅ Saved FAISS index →", FAISS_INDEX_PATH)

    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)
    print("✅ Saved metadata →", METADATA_PATH)


# ----------------------------------------
# LOAD INDEX + METADATA
# ----------------------------------------
def load_faiss():
    """Load FAISS index + metadata from disk."""
    if not os.path.exists(FAISS_INDEX_PATH):
        print("⚠️ No FAISS index found.")
        return None, None

    if not os.path.exists(METADATA_PATH):
        print("⚠️ Metadata file missing.")
        return None, None

    index = faiss.read_index(FAISS_INDEX_PATH)

    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)

    print("✅ FAISS index + metadata loaded.")
    return index, metadata


# ----------------------------------------
# BUILD FAISS INDEX
# ----------------------------------------
def build_faiss_index(embeddings, metadata):
    """
    embeddings: numpy array (n, d)
    metadata: list of dicts like:
        { "text": ..., "source": ..., "page": ... }
    """
    embeddings = embeddings.astype("float32")
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    save_faiss(index, metadata)
    return index


# ----------------------------------------
# SEARCH FAISS INDEX
# ----------------------------------------
def search_faiss(query_embedding, k=5):
    """
    Search FAISS index and return top-k metadata entries.
    """
    index, metadata = load_faiss()
    if index is None:
        return []

    query_embedding = query_embedding.astype("float32").reshape(1, -1)
    distances, indices = index.search(query_embedding, k)

    results = []
    for idx in indices[0]:
        if idx < len(metadata):
            results.append(metadata[idx])

    return results
