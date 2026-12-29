# Agentic Self-Corrective RAG (CRAG + Multi-Hop)

An Advanced RAG pipeline built with **LangGraph**, **Qdrant** (Hybrid Dense + BM25), **Cross-Encoder Reranking**, **Corrective Web Fallback**, and **Self-RAG Hallucination Checking**.

## Architecture Flow
1. **Query Decomposition**: Breaks complex multi-hop questions into focused sub-queries.
2. **Hybrid Retrieval + Reranking**: Combines dense vector search and sparse/BM25 search, then reranks top candidates.
3. **Relevance Grading (CRAG)**: Grades retrieved chunks; if insufficient, rewrites the query or triggers web search fallback.
4. **Grounded Generation + Self-Check**: Synthesizes an answer with inline citations and verifies every claim against retrieved evidence.
5. **Evaluation**: Measures Context Precision, Context Recall, Faithfulness, and Answer Relevance via RAGAS.

## Project Structure
- `data/raw/` — Source documents (PDF, Markdown, HTML)
- `data/processed/` — Parsed & chunked intermediate artifacts
- `data/eval/` — Golden QA pairs for RAGAS benchmarking
- `src/ingestion/` — Document loading, chunking, and hybrid indexing
- `src/retrieval/` — Hybrid search, reranking, and web fallback
- `src/agent/` — LangGraph state, nodes, and corrective loop
- `src/evaluation/` — Automated RAGAS evaluation runner
- `src/api/` — FastAPI server
- `ui/` — Streamlit interface with reasoning trace and citations
- `tests/` — Unit and integration tests
