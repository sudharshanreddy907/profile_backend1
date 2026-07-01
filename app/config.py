"""
config.py — Central configuration loaded from environment variables.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings loaded from .env file."""

    # OpenRouter / OpenAI-compatible
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_API_BASE: str = os.getenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "cohere/north-mini-code:free")

    # CORS
    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    ]

    # Data ingestion
    FORCE_REINGEST: bool = os.getenv("FORCE_REINGEST", "false").lower() == "true"

    # Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_FILE: str = os.path.join(BASE_DIR, "data", "about_me.txt")
    DATABASE_DIR: str = os.path.join(BASE_DIR, "database")
    FAISS_INDEX_PATH: str = os.path.join(DATABASE_DIR, "faiss.index")
    METADATA_PATH: str = os.path.join(DATABASE_DIR, "metadata.pkl")

    # Embedding model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Chunking
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # Retrieval
    TOP_K: int = 3


settings = Settings()
