"""
chat.py — FastAPI chat & health routes.
"""

from fastapi import APIRouter, HTTPException

from app.models.request import ChatRequest
from app.models.response import ChatResponse, HealthResponse
from app.services.rag import answer_question

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    POST /chat
    Process user query through the RAG pipeline and return the response.
    """
    try:
        response = await answer_question(request.question)
        return response
    except Exception as e:
        print(f"[routes/chat] Error generating chat response: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while generating response: {str(e)}"
        )


@router.get("/health", response_model=HealthResponse)
async def health_endpoint():
    """
    GET /health
    Verify that the API server is up and running.
    """
    return HealthResponse()
