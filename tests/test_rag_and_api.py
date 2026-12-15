"""Automated unit and API tests for Simple RAG and Corrective RAG (CRAG)."""

import unittest

from fastapi.testclient import TestClient
from firecrawl.v2.types import Document as FirecrawlDocument
from firecrawl.v2.types import DocumentMetadata, SearchData, SearchResultWeb
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

from backend.crag_graph import build_crag_graph, run_crag
from backend.crag_nodes import DocEvalScore, KeepOrDrop, WebQuery
from backend.main import app
from backend.simple_rag import run_simple_rag


class FakeRetriever:
    """In-memory retriever returning fixed documents and recording queries."""

    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        self.queries: list[str] = []

    def invoke(self, query: str) -> list[Document]:
        self.queries.append(query)
        return list(self.docs)


class FakeLLM(Runnable):
    """Fake LangChain chat model supporting pipe syntax and with_structured_output."""

    def __init__(
        self,
        scores_by_chunk: dict[str, tuple[float, str]] | None = None,
        kept_substrings: list[str] | None = None,
        rewritten_query: str = "rewritten search query",
        answer_text: str = "Final generated answer.",
    ) -> None:
        self.scores_by_chunk = scores_by_chunk or {}
        self.kept_substrings = kept_substrings or []
        self.rewritten_query = rewritten_query
        self.answer_text = answer_text
        self.structured_methods: list[str | None] = []
        self.last_generate_context: str = ""

    def invoke(self, prompt_value, config=None, **kwargs) -> AIMessage:
        self.last_generate_context = prompt_value.to_string()
        return AIMessage(content=self.answer_text)

    def with_structured_output(self, schema, **kwargs):
        self.structured_methods.append(kwargs.get("method"))

        def _structured_call(prompt_value):
            text = prompt_value.to_string()
            if schema is DocEvalScore:
                for chunk_key, (score, reason) in self.scores_by_chunk.items():
                    if chunk_key in text:
                        return DocEvalScore(score=score, reason=reason)
                return DocEvalScore(score=0.0, reason="Irrelevant")

            if schema is KeepOrDrop:
                keep = any(sub in text for sub in self.kept_substrings)
                return KeepOrDrop(keep=keep)

            if schema is WebQuery:
                return WebQuery(query=self.rewritten_query)

            raise AssertionError(f"Unexpected schema: {schema}")

        return RunnableLambda(_structured_call)


class FakeFirecrawl:
    """Fake Firecrawl client returning mixed SearchResultWeb and Document results."""

    def __init__(self, web_results: list[object]) -> None:
        self.web_results = web_results
        self.calls: list[dict[str, object]] = []

    def search(self, query: str, limit: int = 5, scrape_options=None) -> SearchData:
        self.calls.append(
            {"query": query, "limit": limit, "scrape_options": scrape_options}
        )
        return SearchData(web=self.web_results)


class SimpleAndCragTests(unittest.TestCase):
    def test_simple_rag_returns_answer_and_book_sources(self) -> None:
        docs = [
            Document(
                page_content="Gradient descent iteratively updates parameters to minimize loss.",
                metadata={"page": 119},
            ),
            Document(
                page_content="The learning rate controls step size during optimization.",
                metadata={"page": 120},
            ),
        ]
        retriever = FakeRetriever(docs)
        llm = FakeLLM(answer_text="Gradient descent minimizes a cost function step by step.")

        result = run_simple_rag("How does gradient descent work?", retriever, llm)

        self.assertEqual(result["mode"], "simple")
        self.assertEqual(result["answer"], "Gradient descent minimizes a cost function step by step.")
        self.assertEqual(len(result["sources"]), 2)
        self.assertEqual(result["sources"][0]["kind"], "book")
        self.assertEqual(result["sources"][0]["page"], 120)
        self.assertIsNone(result["verdict"])

    def test_crag_correct_path_skips_web_search_and_filters_sentences(self) -> None:
        docs = [
            Document(
                page_content=(
                    "High bias causes underfitting on training data. "
                    "Unrelated historical remark about early calculators."
                ),
                metadata={"page": 27},
            ),
            Document(
                page_content="Completely unrelated appendix table of contents entry.",
                metadata={"page": 500},
            ),
        ]
        retriever = FakeRetriever(docs)
        llm = FakeLLM(
            scores_by_chunk={
                "High bias causes underfitting": (0.9, "Directly explains bias."),
                "appendix table": (0.1, "Irrelevant."),
            },
            kept_substrings=["High bias causes underfitting"],
            answer_text="Bias causes underfitting while variance causes overfitting.",
        )
        firecrawl = FakeFirecrawl([])

        crag_app = build_crag_graph(retriever, llm, firecrawl=firecrawl)
        result = run_crag(crag_app, "Explain the bias-variance tradeoff.")

        self.assertEqual(result["mode"], "crag")
        self.assertEqual(result["verdict"], "CORRECT")
        self.assertIsNone(result["web_query"])
        self.assertEqual(firecrawl.calls, [])
        self.assertIn("High bias causes underfitting", llm.last_generate_context)
        self.assertNotIn("Unrelated historical remark", llm.last_generate_context)
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["page"], 28)
        self.assertTrue(all(m == "json_schema" for m in llm.structured_methods))

    def test_crag_incorrect_path_rewrites_query_and_handles_search_result_web(self) -> None:
        docs = [
            Document(
                page_content="Linear regression fits a line to training examples.",
                metadata={"page": 110},
            )
        ]
        retriever = FakeRetriever(docs)
        firecrawl = FakeFirecrawl(
            [
                # SearchResultWeb has no `.metadata` attribute!
                SearchResultWeb(
                    url="https://example.com/ai-news-1",
                    title="AI News Digest",
                    description="Latest AI news covers new open-weight model releases.",
                ),
                FirecrawlDocument(
                    markdown="Recent AI safety guidelines were published this week. Unrelated footer.",
                    metadata=DocumentMetadata(
                        title="AI Safety Weekly",
                        url="https://example.com/ai-safety",
                    ),
                ),
            ]
        )
        llm = FakeLLM(
            scores_by_chunk={"Linear regression": (0.1, "Not about latest news.")},
            kept_substrings=["Latest AI news covers", "Recent AI safety guidelines"],
            rewritten_query="latest AI news (last 30 days)",
            answer_text="Recent AI news includes new open-weight releases and safety updates.",
        )

        crag_app = build_crag_graph(retriever, llm, firecrawl=firecrawl)
        result = run_crag(crag_app, "latest AI news")

        self.assertEqual(result["verdict"], "INCORRECT")
        self.assertEqual(result["web_query"], "latest AI news (last 30 days)")
        self.assertEqual(firecrawl.calls[0]["query"], "latest AI news (last 30 days)")
        self.assertEqual(len(result["sources"]), 2)
        self.assertEqual(result["sources"][0]["kind"], "web")
        self.assertEqual(result["sources"][0]["url"], "https://example.com/ai-news-1")
        self.assertEqual(result["sources"][1]["title"], "AI Safety Weekly")

    def test_crag_ambiguous_path_combines_book_and_web_docs(self) -> None:
        docs = [
            Document(
                page_content="Batch normalization normalizes activations across the mini-batch.",
                metadata={"page": 330},
            )
        ]
        retriever = FakeRetriever(docs)
        firecrawl = FakeFirecrawl(
            [
                FirecrawlDocument(
                    markdown="Layer normalization normalizes across features for each sample independently.",
                    metadata=DocumentMetadata(
                        title="Norm Comparison",
                        url="https://example.com/norm",
                    ),
                )
            ]
        )
        llm = FakeLLM(
            scores_by_chunk={
                "Batch normalization": (0.5, "Covers batch norm, missing layer norm.")
            },
            kept_substrings=[
                "Batch normalization normalizes",
                "Layer normalization normalizes",
            ],
            rewritten_query="batch normalization vs layer normalization",
            answer_text="Batch norm normalizes across a batch; layer norm normalizes across features.",
        )

        crag_app = build_crag_graph(retriever, llm, firecrawl=firecrawl)
        result = run_crag(crag_app, "Batch normalization vs layer normalization")

        self.assertEqual(result["verdict"], "AMBIGUOUS")
        self.assertEqual(result["web_query"], "batch normalization vs layer normalization")
        self.assertEqual([s["kind"] for s in result["sources"]], ["book", "web"])
        self.assertIn("Batch normalization normalizes", llm.last_generate_context)
        self.assertIn("Layer normalization normalizes", llm.last_generate_context)


class FastAPIModeEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        docs = [
            Document(
                page_content="Validation sets help tune hyperparameters without touching the test set.",
                metadata={"page": 30},
            )
        ]
        self.retriever = FakeRetriever(docs)
        self.llm = FakeLLM(
            scores_by_chunk={"Validation sets": (0.95, "Directly answers validation set use.")},
            kept_substrings=["Validation sets help tune"],
            answer_text="Validation sets are used to select and tune models.",
        )
        app.state.retriever = self.retriever
        app.state.llm = self.llm
        app.state.crag_app = build_crag_graph(self.retriever, self.llm, firecrawl=None)
        app.state.firecrawl_enabled = False
        self.client = TestClient(app)

    def test_health_reports_supported_modes(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["modes"], ["simple", "crag"])
        self.assertFalse(payload["web_search_enabled"])

    def test_chat_defaults_to_simple_and_supports_crag_mode(self) -> None:
        simple_resp = self.client.post("/api/chat", json={"question": "Why use a validation set?"})
        self.assertEqual(simple_resp.status_code, 200)
        self.assertEqual(simple_resp.json()["mode"], "simple")
        self.assertIsNone(simple_resp.json()["verdict"])

        crag_resp = self.client.post(
            "/api/chat",
            json={"question": "Why use a validation set?", "mode": "crag"},
        )
        self.assertEqual(crag_resp.status_code, 200)
        crag_data = crag_resp.json()
        self.assertEqual(crag_data["mode"], "crag")
        self.assertEqual(crag_data["verdict"], "CORRECT")
        self.assertEqual(crag_data["sources"][0]["page"], 31)

    def test_chat_returns_503_when_crag_needs_web_search_without_firecrawl(self) -> None:
        app.state.crag_app = build_crag_graph(
            self.retriever,
            FakeLLM(scores_by_chunk={"Validation sets": (0.1, "Irrelevant")}),
            firecrawl=None,
        )
        resp = self.client.post(
            "/api/chat",
            json={"question": "latest AI news", "mode": "crag"},
        )
        self.assertEqual(resp.status_code, 503)
        self.assertIn("FIRECRAWL_API_KEY", resp.json()["detail"])

    def test_chat_rejects_invalid_mode(self) -> None:
        resp = self.client.post(
            "/api/chat",
            json={"question": "Hello", "mode": "unknown"},
        )
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
