"""
request.py — Pydantic models for incoming requests.
"""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Body for POST /chat."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The user's question to the chatbot.",
        examples=["Who is Sudharshan?", "What projects has he built?"],
    )
