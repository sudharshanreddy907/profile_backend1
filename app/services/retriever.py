"""
retriever.py — Retrieves relevant document chunks matching a query.
"""

from app.services.embedding import embed_query
from app.services.vector_store import search
from app.config import settings


def retrieve_relevant_chunks(query: str, top_k: int | None = None) -> list[str]:
    """
    Given a user query, embed it and search FAISS to return the top_k most relevant chunks.
    """
    k = top_k or settings.TOP_K
    
    # 1. Embed query text
    query_vector = embed_query(query)
    
    # 2. Search FAISS index
    relevant_chunks = search(query_vector, top_k=k)
    
    print(f"[retriever] Retrieved {len(relevant_chunks)} chunks for query: '{query}'")
    return relevant_chunks
