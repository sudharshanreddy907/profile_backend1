# Custom Knowledge RAG Chatbot Backend

This is the FastAPI backend repository for a custom knowledge chatbot designed to answer questions using document context parsed from local documents and processed via a Retrieval-Augmented Generation (RAG) pipeline.

## Project Structure

```text
chatbot/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── routes/
│   │      chat.py
│   ├── services/
│   │      loader.py
│   │      chunker.py
│   │      embedding.py
│   │      vector_store.py
│   │      retriever.py
│   │      llm.py
│   │      rag.py
│   └── models/
│          request.py
│          response.py
│
├── data/
│      about_me.txt (Knowledge Base text source)
│
├── database/
│      faiss.index (FAISS database)
│      metadata.pkl (Chunks metadata map)
│
├── .env
├── requirements.txt
├── render.yaml
└── start.sh
```

## Technologies Used

- **Framework:** Python 3.11/3.12 + FastAPI
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Database:** FAISS
- **LLM API Provider:** OpenRouter

## Local Setup

1. **Clone & Open folder:**
   ```bash
   cd portfolio_backend
   ```

2. **Create and Activate Virtual Environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify `.env` configuration:**
   Make sure you have your OpenRouter credentials filled in:
   ```env
   OPENAI_API_KEY=sk-or-...
   OPENAI_API_BASE=https://openrouter.ai/api/v1
   OPENROUTER_MODEL=cohere/north-mini-code:free
   CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
   ```

5. **Run the server:**
   ```bash
   uvicorn app.main:app --reload
   ```
   The backend service automatically reads, chunks, embeds, and saves database representations of your text file `data/about_me.txt` into the `/database` directory on first launch.

6. **Endpoints:**
   - **Health Check:** `GET /health`
   - **Chat API:** `POST /chat` with JSON body:
     ```json
     {
       "question": "Who is Sudharshan?"
     }
     ```
