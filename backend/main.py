"""FastAPI service for the book question-answering RAG demo."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "documents" / "Hands-On-Machine-Learning-with-Scikit-Learn-Keras-and-Tensorflow_-Concepts-Tools-and-Techniques-to-Build-Intelligent-Systems-O'Reilly-Media-2019.pdf"
INDEX_PATH = ROOT / "vectorstore_db"

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer only from the supplied context. If the answer is not in the context, say 'I don't know. There is no information in the context to answer this question.'"),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    page: int | None
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]


def create_vectorstore() -> FAISS:
    """Load a saved index, or build it from the sample PDF the first time."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    if (INDEX_PATH / "index.faiss").exists():
        return FAISS.load_local(
            str(INDEX_PATH), embeddings, allow_dangerous_deserialization=True
        )

    if not PDF_PATH.exists():
        raise RuntimeError(f"Sample PDF not found: {PDF_PATH}")
    docs = PyPDFLoader(str(PDF_PATH)).load()
    for doc in docs:
        doc.page_content = doc.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
    chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(INDEX_PATH))
    return vectorstore


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(ROOT / ".env")
    try:
        app.state.retriever = create_vectorstore().as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )
        app.state.llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    except Exception as exc:
        raise RuntimeError(f"Could not initialize RAG. Check dependencies, PDF, and GROQ_API_KEY: {exc}") from exc
    yield


app = FastAPI(title="Simple RAG API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    docs: list[Document] = app.state.retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    answer: Any = (prompt | app.state.llm).invoke({"question": question, "context": context})
    sources = [
        Source(
            page=(doc.metadata.get("page", -1) + 1) if isinstance(doc.metadata.get("page"), int) else None,
            excerpt=doc.page_content[:500],
        )
        for doc in docs
    ]
    return ChatResponse(answer=str(answer.content), sources=sources)
