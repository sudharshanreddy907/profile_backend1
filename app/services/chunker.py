"""
chunker.py — Splits text into overlapping chunks for embedding.
"""

from app.config import settings


def split_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """
    Split a large text into smaller overlapping chunks.

    Uses a simple character-based sliding window with sentence-boundary
    awareness — it tries to break at newlines or periods to avoid
    cutting sentences in half.

    Args:
        text:          The full text to split.
        chunk_size:    Max characters per chunk (default from settings).
        chunk_overlap: Overlap between consecutive chunks (default from settings).

    Returns:
        A list of text chunk strings.
    """
    size = chunk_size or settings.CHUNK_SIZE
    overlap = chunk_overlap or settings.CHUNK_OVERLAP

    if not text or not text.strip():
        return []

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + size

        # If we haven't reached the end, try to break at a clean boundary
        if end < len(text):
            # Look for the last newline within the chunk
            last_newline = text.rfind("\n", start, end)
            if last_newline > start + size // 2:
                end = last_newline + 1
            else:
                # Fall back to last period
                last_period = text.rfind(". ", start, end)
                if last_period > start + size // 2:
                    end = last_period + 2

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move forward by (end - overlap), but at least 1 char to avoid infinite loop
        start = max(start + 1, end - overlap)

    print(f"[chunker] Split text into {len(chunks)} chunks (size={size}, overlap={overlap})")
    return chunks
