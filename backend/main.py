"""FastAPI service supporting both Simple RAG and Corrective RAG (CRAG)."""

import os
from contextlib import asynccontextmanager
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from firecrawl import FirecrawlApp
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from backend.crag_graph import build_crag_graph, run_crag
from backend.simple_rag import run_simple_rag
from backend.vectorstore import DEFAULT_GROQ_MODEL, ROOT, create_vectorstore


class ChatRequest(BaseModel):
    """Incoming chat query and selected RAG strategy."""

    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["simple", "crag"] = "simple"


class Source(BaseModel):
    """A cited book passage or web search result."""

    kind: Literal["book", "web"] = "book"
    page: int | None = None
    title: str | None = None
    url: str | None = None
    excerpt: str


class ChatResponse(BaseModel):
    """Answer payload returned to the frontend."""

    mode: Literal["simple", "crag"]
    answer: str
    sources: list[Source]
    verdict: str | None = None
    reason: str | None = None
    web_query: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(ROOT / ".env")
    try:
        retriever = create_vectorstore().as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )
        llm = ChatGroq(model=DEFAULT_GROQ_MODEL, temperature=0)
        firecrawl_key = os.getenv("FIRECRAWL_API_KEY")
        firecrawl = FirecrawlApp(api_key=firecrawl_key) if firecrawl_key else None

        app.state.retriever = retriever
        app.state.llm = llm
        app.state.crag_app = build_crag_graph(
            retriever=retriever,
            llm=llm,
            firecrawl=firecrawl,
        )
        app.state.firecrawl_enabled = bool(firecrawl_key)
    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize RAG. Check dependencies, PDF, and GROQ_API_KEY: {exc}"
        ) from exc
    yield


app = FastAPI(title="Simple RAG & CRAG API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "modes": ["simple", "crag"],
        "web_search_enabled": bool(getattr(app.state, "firecrawl_enabled", False)),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    try:
        if request.mode == "crag":
            result = run_crag(app.state.crag_app, question)
        else:
            result = run_simple_rag(question, app.state.retriever, app.state.llm)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ChatResponse(**result)
