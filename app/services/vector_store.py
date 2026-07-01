"""
vector_store.py — Vector database management using FAISS.
"""

import os
import pickle
import faiss
import numpy as np

from app.config import settings

# Global state holders for loaded index and metadata
_index: faiss.Index | None = None
_chunks: list[str] | None = None


def build_index(vectors: np.ndarray, chunks: list[str]) -> None:
    """
    Build a new FAISS index from the provided vectors and save it to disk along with metadata.
    """
    global _index, _chunks
    
    os.makedirs(settings.DATABASE_DIR, exist_ok=True)
    
    dimension = vectors.shape[1]
    # Use L2 distance IndexFlatL2 (or IndexFlatIP for Inner Product / Cosine if normalized)
    # We will use IndexFlatL2 for robustness
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors.astype('float32'))
    
    # Save the index to disk
    faiss.write_index(index, settings.FAISS_INDEX_PATH)
    
    # Save metadata (the chunks)
    with open(settings.METADATA_PATH, "wb") as f:
        pickle.dump(chunks, f)
        
    _index = index
    _chunks = chunks
    print(f"[vector_store] Successfully built and saved index with {len(chunks)} vectors.")


def load_index() -> bool:
    """
    Load the FAISS index and metadata chunks from disk if they exist.
    Returns True if loaded successfully, False otherwise.
    """
    global _index, _chunks
    
    if os.path.exists(settings.FAISS_INDEX_PATH) and os.path.exists(settings.METADATA_PATH):
        try:
            _index = faiss.read_index(settings.FAISS_INDEX_PATH)
            with open(settings.METADATA_PATH, "rb") as f:
                _chunks = pickle.load(f)
            print(f"[vector_store] Loaded existing FAISS index with {_index.ntotal} vectors.")
            return True
        except Exception as e:
            print(f"[vector_store] Error loading existing index: {e}")
            return False
    return False


def search(query_vector: np.ndarray, top_k: int | None = None) -> list[str]:
    """
    Perform a similarity search on the loaded FAISS index.
    """
    global _index, _chunks
    
    if _index is None or _chunks is None:
        if not load_index():
            raise ValueError("FAISS index has not been loaded or built yet.")
            
    k = top_k or settings.TOP_K
    # Ensure query_vector has shape (1, dim) and type float32
    q_vec = query_vector.astype('float32')
    
    distances, indices = _index.search(q_vec, k)
    
    results = []
    # indices[0] contains the index positions of closest vectors
    for idx in indices[0]:
        if idx != -1 and idx < len(_chunks):
            results.append(_chunks[idx])
            
    return results
