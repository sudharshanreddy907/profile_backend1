"""
llm.py — Client for generating completions using OpenRouter API.
"""

import httpx
from app.config import settings


async def generate_response(prompt: str, system_instruction: str) -> str:
    """
    Call OpenRouter API using HTTPX client asynchronously.
    """
    url = f"{settings.OPENAI_API_BASE.rstrip('/')}/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://localhost:8000",  # Required/recommended by OpenRouter
        "X-Title": "Portfolio Custom Knowledge Chatbot",
    }
    
    payload = {
        "model": settings.OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1,  # Low temperature for strict answering
    }
    
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            answer = data["choices"][0]["message"]["content"]
            return answer.strip()
        except httpx.HTTPStatusError as e:
            print(f"[llm] OpenRouter API HTTP error: {e.response.text}")
            return f"Error communicating with OpenRouter: {e.response.status_code}"
        except Exception as e:
            print(f"[llm] OpenRouter API error: {e}")
            return f"Error communicating with OpenRouter: {str(e)}"
