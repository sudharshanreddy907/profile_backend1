"""
embedding.py — Sentence Transformer embeddings for text and queries.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings

# Module-level singleton — loaded once on first use
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model."""
    global _model
    if _model is None:
        print(f"[embedding] Loading model: {settings.EMBEDDING_MODEL}")
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        print(f"[embedding] Model loaded successfully")
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of text chunks.

    Args:
        texts: List of text strings to embed.

    Returns:
        NumPy array of shape (len(texts), embedding_dim).
    """
    model = _get_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    print(f"[embedding] Embedded {len(texts)} texts → shape {embeddings.shape}")
    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string.

    Args:
        query: The query text.

    Returns:
        NumPy array of shape (1, embedding_dim).
    """
    model = _get_model()
    embedding = model.encode([query], convert_to_numpy=True)
    return embedding
