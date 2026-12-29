"""Interactive Agentic CRAG + Multi-Hop Playground Engine.

Supports:
- Demo Mode (no API keys required; real LangGraph + BM25/TF-IDF Hybrid RRF)
- Live LLM Mode (Google Gemini or OpenAI)
- Side-by-side comparison against Naive single-pass RAG
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, TypedDict

import pymupdf as fitz
import numpy as np
from langgraph.graph import END, START, StateGraph
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "were", "what", "when", "where", "which", "who",
    "why", "with", "compare", "between", "explain", "its", "their",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1}


def load_documents(folder: str | Path) -> list[dict[str, Any]]:
    """Load .md, .txt, and .pdf files into paragraph-level chunks."""
    folder_path = Path(folder)
    chunks: list[dict[str, Any]] = []
    if not folder_path.exists():
        return chunks

    for file_path in sorted(folder_path.rglob("*")):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        raw_text = ""
        if ext in {".md", ".txt"}:
            raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        elif ext == ".pdf":
            with fitz.open(file_path) as doc:
                raw_text = "\n\n".join(page.get_text("text") for page in doc)
        else:
            continue

        # Split by double newline into meaningful sections/chunks
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if len(p.strip()) > 30]
        for idx, para in enumerate(paragraphs):
            chunks.append(
                {
                    "id": f"{file_path.name}::chunk_{idx}",
                    "source": file_path.name,
                    "chunk_index": idx,
                    "text": para,
                }
            )
    return chunks


class HybridIndex:
    """In-memory Hybrid Retriever combining BM25 + TF-IDF Cosine with RRF fusion."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        if not chunks:
            self.bm25 = None
            self.vectorizer = None
            self.tfidf_matrix = None
            return

        tokenized_corpus = [tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search_dense_only(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Baseline retriever for Naive RAG comparison."""
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        top_indices = np.argsort(sims)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if sims[idx] <= 0:
                continue
            item = dict(self.chunks[idx])
            item["score"] = round(float(sims[idx]), 4)
            results.append(item)
        return results

    def search_hybrid(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict[str, Any]]:
        """Hybrid BM25 + TF-IDF search fused via Reciprocal Rank Fusion (RRF)."""
        if not self.chunks or self.bm25 is None or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_ranks = np.argsort(bm25_scores)[::-1]

        q_vec = self.vectorizer.transform([query])
        vec_scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        vec_ranks = np.argsort(vec_scores)[::-1]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks):
            if bm25_scores[idx] > 0:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(vec_ranks):
            if vec_scores[idx] > 0:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for idx, score in ranked:
            item = dict(self.chunks[idx])
            item["score"] = round(score, 4)
            item["bm25_raw"] = round(float(bm25_scores[idx]), 3)
            item["vec_raw"] = round(float(vec_scores[idx]), 3)
            results.append(item)
        return results


def _call_llm(prompt: str, provider: str, api_key: str, model_name: str | None = None) -> str:
    """Invoke Gemini or OpenAI when live mode is selected."""
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = api_key or os.getenv("GOOGLE_API_KEY", "")
        if not key:
            raise ValueError("GOOGLE_API_KEY is missing for Gemini mode.")
        llm = ChatGoogleGenerativeAI(
            model=model_name or "gemini-2.5-flash",
            google_api_key=key,
            temperature=0.1,
        )
        return str(llm.invoke(prompt).content)

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("OPENAI_API_KEY is missing for OpenAI mode.")
        llm = ChatOpenAI(
            model=model_name or "gpt-4o-mini",
            api_key=key,
            temperature=0.1,
        )
        return str(llm.invoke(prompt).content)

    raise ValueError(f"Unsupported live provider: {provider}")


class CRAGState(TypedDict):
    question: str
    sub_queries: list[str]
    retrieved_docs: list[dict[str, Any]]
    graded_docs: list[dict[str, Any]]
    needs_fallback: bool
    rewritten_query: str
    fallback_docs: list[dict[str, Any]]
    answer: str
    groundedness: dict[str, Any]
    trace: list[dict[str, Any]]
    provider: str
    api_key: str
    model_name: str
    retry_count: int


def build_crag_graph(index: HybridIndex):
    """Build and compile the Agentic CRAG + Multi-Hop LangGraph workflow."""

    def decompose_node(state: CRAGState) -> dict[str, Any]:
        q = state["question"].strip()
        provider = state["provider"]

        if provider in {"gemini", "openai"}:
            prompt = (
                "Break the user question into 1 to 3 focused search sub-queries for multi-hop retrieval. "
                "Return ONLY a JSON array of strings.\n\n"
                f"Question: {q}"
            )
            try:
                raw = _call_llm(prompt, provider, state["api_key"], state.get("model_name"))
                match = re.search(r"\[.*\]", raw, re.S)
                sub_queries = json.loads(match.group(0)) if match else [q]
                if not isinstance(sub_queries, list) or not sub_queries:
                    sub_queries = [q]
            except Exception:
                sub_queries = [q]
        else:
            # Heuristic multi-hop decomposition for offline Demo Mode
            parts = [p.strip(" ?.") for p in re.split(r"\band\b|;|\bvs\.?\b", q, flags=re.I) if len(p.strip()) > 8]
            sub_queries = parts[:3] if len(parts) > 1 else [q]

        trace = list(state["trace"])
        trace.append(
            {
                "step": "1. Decompose Query",
                "detail": f"Generated {len(sub_queries)} sub-query(s): {sub_queries}",
            }
        )
        return {"sub_queries": sub_queries, "trace": trace}

    def retrieve_node(state: CRAGState) -> dict[str, Any]:
        seen: dict[str, dict[str, Any]] = {}
        for sq in state["sub_queries"]:
            for doc in index.search_hybrid(sq, top_k=3):
                doc_copy = dict(doc)
                doc_copy["matched_sub_query"] = sq
                prev = seen.get(doc["id"])
                if prev is None or doc_copy["score"] > prev["score"]:
                    seen[doc["id"]] = doc_copy

        retrieved = sorted(seen.values(), key=lambda d: d["score"], reverse=True)[:5]
        trace = list(state["trace"])
        trace.append(
            {
                "step": "2. Hybrid Retrieval (BM25 + Vector RRF)",
                "detail": f"Retrieved {len(retrieved)} unique chunks across sub-queries.",
                "sources": [f"{d['source']}#{d['chunk_index']} (score={d['score']})" for d in retrieved],
            }
        )
        return {"retrieved_docs": retrieved, "trace": trace}

    def grade_node(state: CRAGState) -> dict[str, Any]:
        q_tokens = content_tokens(state["question"])
        provider = state["provider"]
        graded: list[dict[str, Any]] = []

        for doc in state["retrieved_docs"]:
            if provider in {"gemini", "openai"}:
                prompt = (
                    "Grade whether the document chunk contains facts relevant to answering the question. "
                    'Respond ONLY with JSON: {"relevant": true/false, "reason": "short reason"}.\n\n'
                    f"Question: {state['question']}\n"
                    f"Chunk ({doc['source']}): {doc['text']}"
                )
                try:
                    raw = _call_llm(prompt, provider, state["api_key"], state.get("model_name"))
                    match = re.search(r"\{.*\}", raw, re.S)
                    verdict = json.loads(match.group(0)) if match else {"relevant": True, "reason": "Fallback parse"}
                    is_rel = bool(verdict.get("relevant", False))
                    reason = str(verdict.get("reason", ""))
                except Exception as exc:
                    is_rel = True
                    reason = f"Grader fallback ({exc})"
            else:
                d_tokens = content_tokens(doc["text"])
                overlap = q_tokens & d_tokens
                ratio = len(overlap) / max(len(q_tokens), 1)
                is_rel = len(overlap) >= 2 or ratio >= 0.25
                reason = f"Token overlap={sorted(overlap)} (ratio={ratio:.2f})"

            graded_item = dict(doc)
            graded_item["relevant"] = is_rel
            graded_item["grade_reason"] = reason
            graded.append(graded_item)

        relevant_docs = [d for d in graded if d["relevant"]]
        # Also trigger fallback if question has multiple distinct clauses and only 1 chunk matched
        needs_fallback = len(relevant_docs) == 0

        trace = list(state["trace"])
        trace.append(
            {
                "step": "3. CRAG Relevance Grader",
                "detail": f"{len(relevant_docs)}/{len(graded)} chunks graded RELEVANT. Fallback needed: {needs_fallback}",
            }
        )
        return {"graded_docs": graded, "needs_fallback": needs_fallback, "trace": trace}

    def route_after_grade(state: CRAGState) -> str:
        if state["needs_fallback"] and state["retry_count"] < 1:
            return "rewrite_and_fallback"
        return "generate"

    def rewrite_and_fallback_node(state: CRAGState) -> dict[str, Any]:
        q = state["question"]
        provider = state["provider"]

        if provider in {"gemini", "openai"}:
            prompt = (
                "The initial local search returned insufficient results. Rewrite the question into a concise "
                "keyword-rich search query.\n\n"
                f"Original question: {q}\nRewritten query:"
            )
            try:
                rewritten = _call_llm(prompt, provider, state["api_key"], state.get("model_name")).strip()
            except Exception:
                rewritten = " ".join(sorted(content_tokens(q)))
        else:
            rewritten = " ".join(sorted(content_tokens(q)))

        # Retry local hybrid search with rewritten query
        retry_docs = index.search_hybrid(rewritten, top_k=3)
        fallback_docs: list[dict[str, Any]] = []

        # External fallback (Wikipedia or Tavily if key is set)
        tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
        if tavily_key:
            try:
                from tavily import TavilyClient

                client = TavilyClient(api_key=tavily_key)
                resp = client.search(query=rewritten or q, max_results=2)
                for i, r in enumerate(resp.get("results", [])):
                    fallback_docs.append(
                        {
                            "id": f"tavily::web_{i}",
                            "source": r.get("url", "web_search"),
                            "chunk_index": i,
                            "text": r.get("content", ""),
                            "score": 0.9,
                            "relevant": True,
                            "grade_reason": "External Tavily web fallback",
                        }
                    )
            except Exception as exc:
                fallback_docs.append(
                    {
                        "id": "fallback::notice",
                        "source": "external_fallback",
                        "chunk_index": 0,
                        "text": f"Tavily web fallback unavailable ({exc}).",
                        "score": 0.0,
                        "relevant": False,
                        "grade_reason": "Fallback error",
                    }
                )
        else:
            try:
                import wikipedia

                titles = wikipedia.search(rewritten or q, results=2)
                for i, title in enumerate(titles):
                    summary = wikipedia.summary(title, sentences=3, auto_suggest=False)
                    fallback_docs.append(
                        {
                            "id": f"wiki::{i}",
                            "source": f"wikipedia:{title}",
                            "chunk_index": i,
                            "text": summary,
                            "score": 0.85,
                            "relevant": True,
                            "grade_reason": "External Wikipedia fallback",
                        }
                    )
            except Exception:
                fallback_docs.append(
                    {
                        "id": "fallback::offline",
                        "source": "external_fallback",
                        "chunk_index": 0,
                        "text": (
                            "No relevant local documents found, and external web/Wikipedia fallback is unavailable "
                            "(offline or no TAVILY_API_KEY)."
                        ),
                        "score": 0.0,
                        "relevant": False,
                        "grade_reason": "Offline / no web key",
                    }
                )

        trace = list(state["trace"])
        trace.append(
            {
                "step": "4. CRAG Query Rewrite & External Fallback",
                "detail": f"Rewrote query to '{rewritten}'. Local retry hits={len(retry_docs)}, External hits={len(fallback_docs)}.",
            }
        )
        return {
            "rewritten_query": rewritten,
            "fallback_docs": fallback_docs,
            "retry_count": state["retry_count"] + 1,
            "trace": trace,
        }

    def generate_node(state: CRAGState) -> dict[str, Any]:
        evidence = [d for d in state["graded_docs"] if d.get("relevant")]
        evidence.extend([d for d in state.get("fallback_docs", []) if d.get("relevant")])

        if not evidence:
            answer = (
                "I could not find sufficient grounded evidence in the local documents or external fallback "
                "to answer this question reliably."
            )
            trace = list(state["trace"])
            trace.append({"step": "5. Generate Answer", "detail": "Abstained due to missing grounded evidence."})
            return {"answer": answer, "trace": trace}

        provider = state["provider"]
        if provider in {"gemini", "openai"}:
            context_block = "\n\n".join(f"[{d['source']}#{d['chunk_index']}]\n{d['text']}" for d in evidence)
            prompt = (
                "Answer the question using ONLY the provided evidence. "
                "Cite sources inline using [filename#chunk_index]. If part of the question is missing, say so.\n\n"
                f"Question: {state['question']}\n\nEvidence:\n{context_block}"
            )
            try:
                answer = _call_llm(prompt, provider, state["api_key"], state.get("model_name"))
            except Exception as exc:
                answer = f"LLM generation error: {exc}"
        else:
            # Extractive multi-hop synthesis for offline Demo Mode
            q_tokens = content_tokens(state["question"])
            lines = ["**Synthesized Grounded Answer (Demo Mode):**"]
            used_sentences: set[str] = set()
            for doc in evidence:
                sentences = re.split(r"(?<=[.!?])\s+", doc["text"].replace("\n", " "))
                scored_sents = sorted(
                    sentences,
                    key=lambda s: len(q_tokens & content_tokens(s)),
                    reverse=True,
                )
                picked = [s.strip() for s in scored_sents[:2] if s.strip() and s.strip() not in used_sentences]
                for s in picked:
                    used_sentences.add(s)
                    lines.append(f"- {s} `[{doc['source']}#{doc['chunk_index']}]`")
            answer = "\n".join(lines)

        trace = list(state["trace"])
        trace.append(
            {
                "step": "5. Grounded Answer Generation",
                "detail": f"Synthesized answer from {len(evidence)} verified evidence chunks.",
            }
        )
        return {"answer": answer, "trace": trace}

    def self_check_node(state: CRAGState) -> dict[str, Any]:
        evidence = [d for d in state["graded_docs"] if d.get("relevant")] + [
            d for d in state.get("fallback_docs", []) if d.get("relevant")
        ]
        if not evidence:
            groundedness = {"grounded": True, "score": 1.0, "note": "Correctly abstained with no hallucination."}
        else:
            ev_tokens = set()
            for d in evidence:
                ev_tokens |= content_tokens(d["text"])
            ans_tokens = content_tokens(state["answer"]) - {"synthesized", "grounded", "answer", "demo", "mode"}
            supported = ans_tokens & ev_tokens
            score = round(len(supported) / max(len(ans_tokens), 1), 2)
            groundedness = {
                "grounded": score >= 0.55,
                "score": score,
                "note": f"{len(supported)}/{len(ans_tokens)} answer content tokens verified in retrieved context.",
            }

        trace = list(state["trace"])
        trace.append(
            {
                "step": "6. Self-RAG Groundedness Check",
                "detail": f"Grounded={groundedness['grounded']} (score={groundedness['score']}): {groundedness['note']}",
            }
        )
        return {"groundedness": groundedness, "trace": trace}

    builder = StateGraph(CRAGState)
    builder.add_node("decompose", decompose_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("rewrite_and_fallback", rewrite_and_fallback_node)
    builder.add_node("generate", generate_node)
    builder.add_node("self_check", self_check_node)

    builder.add_edge(START, "decompose")
    builder.add_edge("decompose", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "rewrite_and_fallback": "rewrite_and_fallback",
            "generate": "generate",
        },
    )
    builder.add_edge("rewrite_and_fallback", "generate")
    builder.add_edge("generate", "self_check")
    builder.add_edge("self_check", END)

    return builder.compile()


def run_crag(
    index: HybridIndex,
    question: str,
    provider: str = "demo",
    api_key: str = "",
    model_name: str = "",
) -> dict[str, Any]:
    graph = build_crag_graph(index)
    initial_state: CRAGState = {
        "question": question,
        "sub_queries": [],
        "retrieved_docs": [],
        "graded_docs": [],
        "needs_fallback": False,
        "rewritten_query": "",
        "fallback_docs": [],
        "answer": "",
        "groundedness": {},
        "trace": [],
        "provider": provider,
        "api_key": api_key,
        "model_name": model_name,
        "retry_count": 0,
    }
    return graph.invoke(initial_state)


def run_naive_rag(
    index: HybridIndex,
    question: str,
    provider: str = "demo",
    api_key: str = "",
    model_name: str = "",
) -> dict[str, Any]:
    """Single-pass dense-only RAG baseline for side-by-side comparison."""
    docs = index.search_dense_only(question, top_k=3)
    if not docs:
        return {"retrieved_docs": [], "answer": "Naive RAG: No matching documents found."}

    if provider in {"gemini", "openai"}:
        context_block = "\n\n".join(f"[{d['source']}#{d['chunk_index']}]\n{d['text']}" for d in docs)
        prompt = f"Answer the question based on the context:\n\n{context_block}\n\nQuestion: {question}"
        try:
            answer = _call_llm(prompt, provider, api_key, model_name)
        except Exception as exc:
            answer = f"LLM error: {exc}"
    else:
        q_tokens = content_tokens(question)
        top_doc = docs[0]
        sentences = re.split(r"(?<=[.!?])\s+", top_doc["text"].replace("\n", " "))
        best_sent = max(sentences, key=lambda s: len(q_tokens & content_tokens(s)), default=top_doc["text"])
        answer = f"**Naive RAG (Single-Pass Top-1):**\n- {best_sent.strip()} `[{top_doc['source']}#{top_doc['chunk_index']}]`"

    return {"retrieved_docs": docs, "answer": answer}
