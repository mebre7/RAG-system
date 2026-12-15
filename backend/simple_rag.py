"""Simple RAG pipeline: retrieve top chunks and generate a grounded answer."""

from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from backend.vectorstore import format_sources

SIMPLE_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer only from the supplied context. If the answer is not in the context, "
            "say 'I don't know. There is no information in the context to answer this question.'",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)


def run_simple_rag(question: str, retriever: Any, llm: Any) -> dict[str, Any]:
    """Run basic retrieve-then-generate RAG for a single question."""
    docs: list[Document] = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    answer = (SIMPLE_RAG_PROMPT | llm).invoke({"question": question, "context": context})
    return {
        "mode": "simple",
        "answer": str(getattr(answer, "content", answer)),
        "sources": format_sources(docs),
        "verdict": None,
        "reason": None,
        "web_query": None,
    }
