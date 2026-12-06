# Collection of RAG systems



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