"""
loader.py — Reads the custom knowledge text file.
"""

import os
from app.config import settings


def load_text(file_path: str | None = None) -> str:
    """
    Read the knowledge base text file and return its full content.

    Args:
        file_path: Optional override path. Defaults to settings.DATA_FILE.

    Returns:
        The entire text content of the file.

    Raises:
        FileNotFoundError: If the data file does not exist.
    """
    path = file_path or settings.DATA_FILE

    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"[loader] Loaded {len(text)} characters from {path}")
    return text
