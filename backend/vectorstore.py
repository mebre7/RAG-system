"""Shared configuration, FAISS vectorstore setup, and source formatting."""

from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = (
    ROOT
    / "documents"
    / "Hands-On-Machine-Learning-with-Scikit-Learn-Keras-and-Tensorflow_-Concepts-Tools-and-Techniques-to-Build-Intelligent-Systems-O'Reilly-Media-2019.pdf"
)
INDEX_PATH = ROOT / "vectorstore_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def create_vectorstore(
    pdf_path: Path = PDF_PATH,
    index_path: Path = INDEX_PATH,
    embedding_model: str = EMBEDDING_MODEL,
) -> FAISS:
    """Load a saved FAISS index, or build it from the source PDF on first run."""
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    if (index_path / "index.faiss").exists():
        return FAISS.load_local(
            str(index_path), embeddings, allow_dangerous_deserialization=True
        )

    if not pdf_path.exists():
        raise RuntimeError(f"Sample PDF not found: {pdf_path}")

    docs = PyPDFLoader(str(pdf_path)).load()
    for doc in docs:
        doc.page_content = doc.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
    ).split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(index_path))
    return vectorstore


def format_sources(docs: list[Document], max_excerpt_chars: int = 500) -> list[dict[str, Any]]:
    """Convert LangChain documents (book chunks or web results) into API source dicts."""
    sources: list[dict[str, Any]] = []
    for doc in docs:
        metadata = doc.metadata or {}
        url = metadata.get("url")
        title = metadata.get("title")
        if url:
            sources.append(
                {
                    "kind": "web",
                    "page": None,
                    "title": title or url,
                    "url": url,
                    "excerpt": doc.page_content[:max_excerpt_chars],
                }
            )
            continue

        raw_page = metadata.get("page")
        page = raw_page + 1 if isinstance(raw_page, int) else None
        sources.append(
            {
                "kind": "book",
                "page": page,
                "title": title,
                "url": None,
                "excerpt": doc.page_content[:max_excerpt_chars],
            }
        )
    return sources
