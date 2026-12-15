"""CRAG state, structured-output schemas, prompts, and LangGraph node factories."""

import re
from collections.abc import Callable
from typing import Any, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

UPPER_THR = 0.7
LOWER_THR = 0.3


class CRAGState(TypedDict):
    """Shared state passed across nodes in the Corrective RAG graph."""

    question: str
    docs: list[Document]

    good_docs: list[Document]
    verdict: str
    reason: str

    strips: list[str]
    kept_strips: list[str]
    refined_context: str

    web_docs: list[Document]
    web_query: str

    answer: str


class DocEvalScore(BaseModel):
    """Relevance score and explanation for a single retrieved chunk."""

    score: float
    reason: str


class KeepOrDrop(BaseModel):
    """Binary sentence-level relevance filter judgment."""

    keep: bool


class WebQuery(BaseModel):
    """Rewritten keyword query for web search."""

    query: str


DOC_EVAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict retrieval evaluator for RAG.\n"
            "You will be given ONE retrieved chunk and a question.\n"
            "Return a relevance score in [0.0, 1.0].\n"
            "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
            "- 0.0: chunk is irrelevant\n"
            "Be conservative with high scores.\n"
            "Also return a short reason.\n"
            "Output JSON only.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

FILTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question into a web search query composed of keywords.\n"
            "Rules:\n"
            "- Keep it short (6-14 words)\n"
            "- If the question implies recency (e.g., recent/latest/last week/last month), "
            "add a constraint like (last 30 days).\n"
            "- Do not answer the question.\n"
            "- Do not call any tool named JSON\n"
            "- Return JSON with a single key: query",
        ),
        ("human", "Question: {question}"),
    ]
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful ML tutor. Answer only from the provided context. "
            "If the answer is not contained within the context, say 'I don't know.'",
        ),
        ("human", "Question: {question}\n\nContext:\n{refined_context}"),
    ]
)


def decompose_to_sentence(text: str) -> list[str]:
    """Split context text into cleaned sentence strips longer than 20 characters."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 20]


def _extract_web_item_fields(result: Any) -> tuple[str, str, str]:
    """Extract (title, url, content) from Firecrawl SearchResultWeb, Document, or dict."""
    if isinstance(result, dict):
        metadata = result.get("metadata") or {}
        title = result.get("title") or metadata.get("title") or ""
        url = result.get("url") or metadata.get("url") or ""
        raw_content = result.get("markdown") or result.get("description") or ""
        return str(title), str(url), str(raw_content)

    metadata = getattr(result, "metadata", None)
    title = getattr(result, "title", None) or (getattr(metadata, "title", None) if metadata else None) or ""
    url = getattr(result, "url", None) or (getattr(metadata, "url", None) if metadata else None) or ""
    # SearchResultWeb has `description` (and no `markdown` or `metadata`), whereas scraped Document has `markdown`.
    raw_content = getattr(result, "markdown", None) or getattr(result, "description", None) or ""
    return str(title), str(url), str(raw_content)


def route_after_eval(state: CRAGState) -> str:
    """Route CORRECT verdicts straight to refinement; otherwise rewrite and search the web."""
    if state["verdict"] == "CORRECT":
        return "refine"
    return "rewrite_query"


def make_retrieve_node(retriever: Any) -> Callable[[CRAGState], dict[str, Any]]:
    """Create the initial vectorstore retrieval node."""

    def retrieve(state: CRAGState) -> dict[str, Any]:
        return {"docs": retriever.invoke(state["question"])}

    return retrieve


def make_eval_node(llm: Any) -> Callable[[CRAGState], dict[str, Any]]:
    """Create the chunk-by-chunk retrieval evaluation node."""
    doc_eval_chain = DOC_EVAL_PROMPT | llm.with_structured_output(
        DocEvalScore, method="json_schema"
    )

    def eval_each_doc_node(state: CRAGState) -> dict[str, Any]:
        question = state["question"]
        scores: list[float] = []
        good: list[Document] = []

        for doc in state["docs"]:
            out = doc_eval_chain.invoke({"question": question, "chunk": doc.page_content})
            scores.append(out.score)
            if out.score > LOWER_THR:
                good.append(doc)

        if any(score > UPPER_THR for score in scores):
            return {
                "good_docs": good,
                "verdict": "CORRECT",
                "reason": f"At least one retrieved chunk scored > {UPPER_THR}.",
            }

        if not scores or all(score < LOWER_THR for score in scores):
            return {
                "good_docs": [],
                "verdict": "INCORRECT",
                "reason": f"All retrieved chunks scored < {LOWER_THR}. No chunk is sufficient.",
            }

        return {
            "good_docs": good,
            "verdict": "AMBIGUOUS",
            "reason": (
                f"No chunk scored > {UPPER_THR}, but not all were < {LOWER_THR}. "
                "Mixed relevance signal."
            ),
        }

    return eval_each_doc_node


def make_refine_node(llm: Any) -> Callable[[CRAGState], dict[str, Any]]:
    """Create the decompose-filter-recompose refinement node."""
    filter_chain = FILTER_PROMPT | llm.with_structured_output(
        KeepOrDrop, method="json_schema"
    )

    def refine(state: CRAGState) -> dict[str, Any]:
        question = state["question"]
        verdict = state.get("verdict")

        if verdict == "CORRECT":
            docs_to_use = state["good_docs"]
        elif verdict == "INCORRECT":
            docs_to_use = state["web_docs"]
        else:
            docs_to_use = state["docs"] + state["web_docs"]

        context = "\n\n".join(doc.page_content for doc in docs_to_use)
        strips = decompose_to_sentence(context)
        kept = [
            strip
            for strip in strips
            if filter_chain.invoke({"question": question, "sentence": strip}).keep
        ]
        refined_context = "\n".join(kept).strip()

        return {
            "strips": strips,
            "kept_strips": kept,
            "refined_context": refined_context,
        }

    return refine


def make_rewrite_query_node(llm: Any) -> Callable[[CRAGState], dict[str, Any]]:
    """Create the query-rewriting node for web search."""
    rewrite_chain = REWRITE_PROMPT | llm.with_structured_output(
        WebQuery, method="json_schema"
    )

    def rewrite_query_node(state: CRAGState) -> dict[str, Any]:
        out = rewrite_chain.invoke({"question": state["question"]})
        return {"web_query": out.query}

    return rewrite_query_node


def make_web_search_node(firecrawl: Any) -> Callable[[CRAGState], dict[str, Any]]:
    """Create the Firecrawl web-search node."""

    def web_search(state: CRAGState) -> dict[str, Any]:
        if firecrawl is None:
            raise RuntimeError(
                "FIRECRAWL_API_KEY is not configured. Web search is required when book chunks "
                "are insufficient (INCORRECT or AMBIGUOUS verdict)."
            )

        query = state.get("web_query") or state["question"]
        search_result = firecrawl.search(
            query,
            limit=5,
            scrape_options={"formats": ["markdown"]},
        )
        web_items = (
            search_result.get("web")
            if isinstance(search_result, dict)
            else getattr(search_result, "web", None)
        ) or []

        web_docs: list[Document] = []
        for result in web_items:
            title, url, raw_content = _extract_web_item_fields(result)
            content = raw_content[:3000]
            text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
            web_docs.append(
                Document(page_content=text, metadata={"url": url, "title": title})
            )

        return {"web_docs": web_docs}

    return web_search


def make_generate_node(llm: Any) -> Callable[[CRAGState], dict[str, Any]]:
    """Create the final answer generation node."""
    generate_chain = GENERATE_PROMPT | llm

    def generate(state: CRAGState) -> dict[str, Any]:
        out = generate_chain.invoke(
            {
                "question": state["question"],
                "refined_context": state["refined_context"],
            }
        )
        return {"answer": str(getattr(out, "content", out))}

    return generate
