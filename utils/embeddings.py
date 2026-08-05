from sentence_transformers import SentenceTransformer
import numpy as np

# Load the model once
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_text(text: str):
    """
    Generate a single embedding vector for any text.
    Used for:
        - PDF text chunks
        - User query
    """
    return np.array(model.encode(text))
