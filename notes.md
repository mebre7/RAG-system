## 1. Simple RAG
## 2. Corrective RAG (CRAG)
![CRAG](CRAG_diagram.png)

_Figure: An overview of the proposed CRAG at inference. A retrieval evaluator is constructed to evaluate the relevance of the retrieved documents to the input, and estimate a confidence degree based on which different knowledge retrieval actions of {**Correct**, **Incorrect**, **Ambiguous**} can be triggered._