"""
rag.py — RAG pipeline orchestration.
"""

from app.services.retriever import retrieve_relevant_chunks
from app.services.llm import generate_response
from app.models.response import ChatResponse


async def answer_question(question: str) -> ChatResponse:
    """
    Complete RAG workflow:
    1. Retrieve top context chunks.
    2. Format prompt instructions.
    3. Generate response using OpenRouter LLM.
    """
    # 1. Retrieve top matching chunks
    sources = retrieve_relevant_chunks(question)
    
    # 2. Build the context string
    context_str = "\n---\n".join(sources)
    
    # 3. Create instruction telling the LLM to only use the provided context
    system_instruction = (
        "You are an intelligent, friendly AI assistant. You answer questions "
        "about Sudharshan Reddy Nelaturi based ONLY on the provided context.\n\n"
        "Rules:\n"
        "1. Strictly answer the question based only on the provided context.\n"
        "2. If the context does not contain the answer to the user's question, "
        "politely state that you do not have that information and it is not in the "
        "provided text file.\n"
        "3. Do not make up facts or use general knowledge not in the document."
    )
    
    prompt = (
        f"Context information:\n"
        f"======================\n"
        f"{context_str}\n"
        f"======================\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    
    # 4. Generate answer
    answer = await generate_response(prompt=prompt, system_instruction=system_instruction)
    
    return ChatResponse(
        answer=answer,
        sources=sources
    )
