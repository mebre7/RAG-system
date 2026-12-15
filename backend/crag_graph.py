"""Compiled Corrective RAG (CRAG) LangGraph workflow and execution helper."""

import os
import sys
from typing import Any

from dotenv import load_dotenv
from firecrawl import FirecrawlApp
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from backend.crag_nodes import (
    CRAGState,
    make_eval_node,
    make_generate_node,
    make_refine_node,
    make_retrieve_node,
    make_rewrite_query_node,
    make_web_search_node,
    route_after_eval,
)
from backend.vectorstore import (
    DEFAULT_GROQ_MODEL,
    ROOT,
    create_vectorstore,
    format_sources,
)


def build_crag_graph(retriever: Any, llm: Any, firecrawl: Any = None) -> Any:
    """Build and compile the full CRAG LangGraph StateGraph."""
    graph = StateGraph(CRAGState)
    graph.add_node("retrieve", make_retrieve_node(retriever))
    graph.add_node("eval_each_doc", make_eval_node(llm))
    graph.add_node("rewrite_query", make_rewrite_query_node(llm))
    graph.add_node("web_search", make_web_search_node(firecrawl))
    graph.add_node("refine", make_refine_node(llm))
    graph.add_node("generate", make_generate_node(llm))

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "eval_each_doc")
    graph.add_conditional_edges(
        "eval_each_doc",
        route_after_eval,
        {
            "refine": "refine",
            "rewrite_query": "rewrite_query",
        },
    )
    graph.add_edge("rewrite_query", "web_search")
    graph.add_edge("web_search", "refine")
    graph.add_edge("refine", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def _select_crag_source_docs(state: dict[str, Any]) -> list[Any]:
    verdict = state.get("verdict")
    if verdict == "CORRECT":
        return state.get("good_docs") or state.get("docs") or []
    if verdict == "INCORRECT":
        return state.get("web_docs") or []
    return (state.get("docs") or []) + (state.get("web_docs") or [])


def run_crag(crag_app: Any, question: str) -> dict[str, Any]:
    """Execute the compiled CRAG graph and return a normalized response payload."""
    initial_state: CRAGState = {
        "question": question,
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_docs": [],
        "web_query": "",
        "answer": "",
    }
    res = crag_app.invoke(initial_state)
    source_docs = _select_crag_source_docs(res)
    return {
        "mode": "crag",
        "answer": str(res.get("answer", "")),
        "sources": format_sources(source_docs),
        "verdict": res.get("verdict") or None,
        "reason": res.get("reason") or None,
        "web_query": res.get("web_query") or None,
    }


def main() -> None:
    """Run CRAG from the command line against the local index."""
    load_dotenv(ROOT / ".env")
    question = " ".join(sys.argv[1:]).strip() or "Explain the bias-variance tradeoff."
    retriever = create_vectorstore().as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )
    llm = ChatGroq(model=DEFAULT_GROQ_MODEL, temperature=0)
    firecrawl_key = os.getenv("FIRECRAWL_API_KEY")
    firecrawl = FirecrawlApp(api_key=firecrawl_key) if firecrawl_key else None
    crag_app = build_crag_graph(retriever=retriever, llm=llm, firecrawl=firecrawl)
    result = run_crag(crag_app, question)

    print("VERDICT:", result["verdict"])
    print("REASON:", result["reason"])
    if result["web_query"]:
        print("WEB QUERY:", result["web_query"])
    print("\nOUTPUT:\n", result["answer"])


if __name__ == "__main__":
    main()
