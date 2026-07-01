"""
response.py — Pydantic models for outgoing responses.
"""

from pydantic import BaseModel, Field


class ChatResponse(BaseModel):
    """Body returned by POST /chat."""
    answer: str = Field(
        ...,
        description="The chatbot's answer generated from the knowledge base.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="The text chunks used as context to generate the answer.",
    )


class HealthResponse(BaseModel):
    """Body returned by GET /health."""
    status: str = "ok"
