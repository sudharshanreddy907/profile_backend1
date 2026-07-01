"""
main.py — Main entry point for FastAPI application.
Ingests knowledge base data and sets up routing/CORS on startup.
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.chat import router as chat_router
from app.services.loader import load_text
from app.services.chunker import split_text
from app.services.embedding import embed_texts
from app.services.vector_store import build_index, load_index

app = FastAPI(
    title="Custom Knowledge Chatbot API",
    description="FastAPI Backend for Custom Knowledge RAG Chatbot",
    version="1.0.0",
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """
    On startup, load text data, split into chunks, embed,
    and save/load FAISS index.
    """
    print("[main] Starting initialization & ingestion process...")
    
    # Try loading existing FAISS database index unless FORCE_REINGEST is True
    index_exists = os.path.exists(settings.FAISS_INDEX_PATH)
    
    if index_exists and not settings.FORCE_REINGEST:
        print("[main] Found existing FAISS database. Loading it...")
        loaded = load_index()
        if loaded:
            print("[main] Initialization complete. Server ready.")
            return
        else:
            print("[main] Failed to load existing database. Will re-ingest data.")

    # Ingest data
    try:
        # 1. Load full text
        # If there's no data directory, make one
        os.makedirs(os.path.dirname(settings.DATA_FILE), exist_ok=True)
        
        # Fallback to copy d:\portfolio\portfolio_backend\data\about_me.txt if it's there
        # but config points to data/about_me.txt
        if not os.path.exists(settings.DATA_FILE):
            # Check if it was placed elsewhere
            alternative_path = os.path.join(os.path.dirname(settings.BASE_DIR), "data", "about_me.txt")
            if os.path.exists(alternative_path):
                import shutil
                shutil.copy(alternative_path, settings.DATA_FILE)
                print(f"[main] Copied data file from {alternative_path} to {settings.DATA_FILE}")

        text = load_text()
        
        # 2. Chunk text
        chunks = split_text(text)
        if not chunks:
            print("[main] Warning: No chunks generated. Vector database remains unbuilt.")
            return
            
        # 3. Embed text
        vectors = embed_texts(chunks)
        
        # 4. Save to FAISS vector database
        build_index(vectors, chunks)
        print("[main] Ingestion completed. FAISS index created and saved.")
        
    except Exception as e:
        print(f"[main] Error during data ingestion: {e}")
        print("[main] Application will start but chatbot features may fail until data is ingested.")


# Include routes
app.include_router(chat_router)
