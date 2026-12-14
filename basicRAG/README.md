# Simple RAG: book Q&A

A small browser UI backed by a FastAPI service. It answers questions about the sample *Hands-On Machine Learning* PDF using the LangChain RAG pipeline.
![simple RAG](simple_RAG.png)
## Project files

- `frontend/index.html`, `frontend/styles.css`, `frontend/app.js`: browser interface and API client.
- `backend/main.py`: PDF loading, chunking, FAISS retrieval, Groq answer generation, and HTTP endpoints.
- `documents/`: source PDF used by the demo.
- `.env`: put your `GROQ_API_KEY` here. Do not commit or share this file.

## Install and configure

This is a `uv` project. From the project root, sync the dependencies declared in `pyproject.toml` (and recorded in `uv.lock`):

```bash
uv sync
```

`uv sync` creates and uses the project virtual environment at `.venv/`. Copy `.env.example` to `.env`, then add your Groq key to `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

The notebook and API use the `openai/gpt-oss-120b` model through `ChatGroq`. The API reads the key from the project-root `.env` file. Keep `.env` private; it is excluded by `.gitignore`.

The sample book PDF is not committed. Place a copy you are permitted to use at the path expected by the backend under `documents/` (see `PDF_PATH` in `backend/main.py`).

## Start the backend

Open a terminal at the project root and run:

```bash
uv run uvicorn backend.main:app --reload
```

FastAPI serves at `http://127.0.0.1:8000`. Interactive endpoint docs are at `http://127.0.0.1:8000/docs`.

On first startup, the service downloads/loads the Hugging Face embedding model, reads the sample PDF, creates chunks, and saves a FAISS index under `vectorstore_db/`. Later starts load that saved index. If you replace the PDF, remove `vectorstore_db/` and restart to rebuild the index.

## Start the frontend

Open a second terminal at the project root:

```bash
uv run python -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:5500`. The browser code in `frontend/app.js` sends the typed question to the API and renders its answer and retrieved source excerpts. Keep both servers running while using the UI.

## API endpoints

### `GET /api/health`

Returns `{"status":"ok"}` when the API is running.

### `POST /api/chat`

Send JSON:

```json
{"question":"What is supervised learning?"}
```

Example response:

```json
{
  "answer": "...",
  "sources": [
    {"page": 23, "excerpt": "..."}
  ]
}
```

`backend/main.py` retrieves the four most relevant chunks, passes them with the question to the model, and returns the answer plus excerpts. The page number is one-based to match how readers count PDF pages.

## Connecting another frontend

The frontend API address is set near the top of `frontend/app.js`:

```js
const API_URL = "http://127.0.0.1:8000";
```

The `/api/chat` call uses `fetch`, POST, a JSON content type, and `{ question }` as its body. If you serve the UI from another local port, add that exact origin to `allow_origins` in `backend/main.py`'s CORS middleware.


> [!WARNING]

> **Local machine requirements & first-run indexing**
>
> While answer generation runs in the cloud via Groq (`ChatGroq`), **PDF embeddings (`sentence-transformers/all-MiniLM-L6-v2` + PyTorch + `faiss-cpu`) run locally** on your machine.
>
> - **Recommended specs:** 4+ thread CPU, **8 GB RAM minimum** (**16 GB recommended** if running an IDE/browser alongside), and **~10 GB free disk space** for `.venv` dependencies, the Hugging Face model cache, and `vectorstore_db/`. No dedicated GPU is required.
> - **Low-RAM / older CPU note:** Building the index for a large book (~500+ pages) on CPU can be slow or stall if your system starts swapping. Once `vectorstore_db/` is created, subsequent startups and queries are fast.
> - **If your PC struggles:**
>   1. **Build the index in Google Colab:** Run the PDF chunking + `FAISS.from_documents(...)` step once on Colab (with a free T4 GPU), zip `vectorstore_db/`, and place it in the project root so the backend skips indexing.
>   2. **Use an embedding API:** Replace `HuggingFaceEmbeddings` in `backend/main.py` with a hosted embedding provider (e.g., OpenAI, Gemini, or Cohere) to avoid installing PyTorch and computing embeddings locally.
>   3. **Start small:** Test first with a smaller PDF (or fewer pages) and close heavy apps while building the initial index.