"""Hybrid dense + sparse/BM25 indexing into Qdrant or local processed store."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
import uuid
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models import Chunk, Document
from src.config import settings
from src.ingestion.chunker import ChunkStrategy, chunk_documents
from src.ingestion.loader import load_directory

IndexBackend = Literal["auto", "qdrant", "local"]
EmbeddingProvider = Literal["auto", "openai", "gemini", "huggingface", "local"]


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25 indexing."""
    return re.findall(r"[a-z0-9]+", text.lower())


def format_chunk_for_index(chunk: Chunk) -> str:
    """Include source/section header context alongside chunk text when indexing."""
    header_parts = [chunk.source]
    if chunk.section:
        header_parts.append(chunk.section)
    header = " | ".join(header_parts)
    return f"[{header}]\n{chunk.text}"


def build_sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """Build deterministic sparse term indices and log-TF weights for Qdrant."""
    counts = Counter(tokenize(text))
    if not counts:
        return [], []
    # Resolve rare CRC32 collisions by summing weights for identical indices.
    bucketed: dict[int, float] = {}
    for term, tf in counts.items():
        idx = zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF
        bucketed[idx] = bucketed.get(idx, 0.0) + (1.0 + math.log(tf))
    indices = sorted(bucketed)
    values = [round(bucketed[i], 6) for i in indices]
    return indices, values


def save_jsonl(items: list[BaseModel], path: Path) -> Path:
    """Persist a list of Pydantic models as UTF-8 JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(item.model_dump_json() + "\n")
    return path


def load_documents_jsonl(path: Path) -> list[Document]:
    """Load persisted Document objects from a JSONL file."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [Document.model_validate_json(line) for line in fh if line.strip()]


def load_chunks_jsonl(path: Path) -> list[Chunk]:
    """Load persisted Chunk objects from a JSONL file."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [Chunk.model_validate_json(line) for line in fh if line.strip()]


class DenseEmbedder:
    """Embeds chunks and queries via LangChain (OpenAI, Gemini, HuggingFace) or local TF-IDF."""

    def __init__(self, provider: EmbeddingProvider = "auto") -> None:
        self._requested_provider = provider
        self.provider = self._resolve_provider(provider)
        self._vectorizer: TfidfVectorizer | None = None
        self._api_client: Any = None

    @staticmethod
    def _is_real_key(key: str | None) -> bool:
        return bool(key and not key.strip().startswith("your_"))

    @classmethod
    def _resolve_provider(cls, provider: EmbeddingProvider) -> str:
        if provider != "auto":
            return provider
        if cls._is_real_key(settings.openai_api_key):
            return "openai"
        if cls._is_real_key(settings.google_api_key):
            return "gemini"
        if importlib.util.find_spec("langchain_huggingface") is not None:
            return "huggingface"
        return "local"

    def _get_api_client(self) -> Any:
        if self._api_client is not None:
            return self._api_client

        if self.provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            self._api_client = OpenAIEmbeddings(
                model=settings.openai_embedding_model,
                api_key=settings.openai_api_key,
            )
            return self._api_client

        if self.provider == "gemini":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            self._api_client = GoogleGenerativeAIEmbeddings(
                model=settings.gemini_embedding_model,
                google_api_key=settings.google_api_key,
            )
            return self._api_client

        if self.provider == "huggingface":
            from langchain_huggingface import HuggingFaceEmbeddings

            self._api_client = HuggingFaceEmbeddings(
                model_name=settings.huggingface_embedding_model,
                encode_kwargs={"normalize_embeddings": True},
            )
            return self._api_client

        raise ValueError(f"Unsupported LangChain embedding provider: {self.provider}")

    def _fit_transform_local(self, texts: list[str]) -> np.ndarray:
        try:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            matrix = self._vectorizer.fit_transform(texts)
        except ValueError:
            # Fallback when corpus contains only stop words or single-character tokens.
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2))
            matrix = self._vectorizer.fit_transform(texts)
        return matrix.toarray().astype(np.float32)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        """Fit (for local TF-IDF) and embed a list of texts into a 2D float32 array."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        if self.provider in {"openai", "gemini", "huggingface"}:
            try:
                vectors = self._get_api_client().embed_documents(texts)
                return np.asarray(vectors, dtype=np.float32)
            except Exception as exc:
                if self._requested_provider != "auto":
                    raise
                print(f"[indexer] Warning: {self.provider} embeddings failed ({exc}); falling back to local TF-IDF.")
                self.provider = "local"

        return self._fit_transform_local(texts)

    def fit_only(self, texts: list[str]) -> None:
        """Fit the local TF-IDF vocabulary without overwriting cached embeddings."""
        if self.provider == "local" and texts:
            self.fit_transform(texts)

    def transform_query(self, query: str) -> np.ndarray:
        """Embed a single search query into a 1D float32 vector."""
        if self.provider in {"openai", "gemini", "huggingface"}:
            vec = self._get_api_client().embed_query(query)
            return np.asarray(vec, dtype=np.float32)

        if self._vectorizer is None:
            raise RuntimeError("Local TF-IDF embedder is not fitted yet. Call index_chunks() first.")
        return self._vectorizer.transform([query]).toarray().astype(np.float32)[0]


def _qdrant_available() -> bool:
    return importlib.util.find_spec("qdrant_client") is not None


class HybridIndexer:
    """Indexes Chunk objects with both dense vectors and BM25 sparse representations."""

    def __init__(
        self,
        processed_dir: str | Path | None = None,
        backend: IndexBackend = "auto",
        embedding_provider: EmbeddingProvider = "auto",
        collection_name: str | None = None,
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
    ) -> None:
        self.processed_dir = Path(processed_dir or settings.data_processed_dir)
        self.collection_name = collection_name or settings.qdrant_collection
        self.qdrant_url = qdrant_url if qdrant_url is not None else settings.qdrant_url
        self.qdrant_api_key = qdrant_api_key if qdrant_api_key is not None else settings.qdrant_api_key
        self.backend = self._resolve_backend(backend)
        self.embedder = DenseEmbedder(provider=embedding_provider)

        self.chunks: list[Chunk] = []
        self._index_texts: list[str] = []
        self._dense_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._bm25: BM25Okapi | None = None
        self._qdrant_client: Any = None

    @staticmethod
    def _resolve_backend(backend: IndexBackend) -> str:
        if backend == "qdrant":
            if not _qdrant_available():
                raise ImportError("qdrant-client is not installed. Run: pip install qdrant-client")
            return "qdrant"
        if backend == "local":
            return "local"
        return "qdrant" if _qdrant_available() else "local"

    def _get_qdrant_client(self) -> Any:
        if self._qdrant_client is not None:
            return self._qdrant_client

        from qdrant_client import QdrantClient

        if self.qdrant_url:
            self._qdrant_client = QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)
        else:
            qdrant_path = self.processed_dir / "qdrant"
            qdrant_path.mkdir(parents=True, exist_ok=True)
            self._qdrant_client = QdrantClient(path=str(qdrant_path))
        return self._qdrant_client

    def close(self) -> None:
        """Close any open Qdrant client cleanly."""
        if self._qdrant_client is not None:
            try:
                self._qdrant_client.close()
            except Exception:
                pass
            self._qdrant_client = None

    def _local_dense_dim(self, client: Any) -> int | None:
        """Read actual stored dense vector width in local Qdrant (guards Windows rmtree locks)."""
        try:
            col = client._client.collections.get(self.collection_name)
            if col is not None and "dense" in col.vectors and col.vectors["dense"].ndim == 2:
                if col.vectors["dense"].shape[0] > 0:
                    return int(col.vectors["dense"].shape[1])
        except Exception:
            pass
        return None

    def _ensure_qdrant_collection(self, vector_dim: int) -> None:
        from qdrant_client.models import Distance, SparseVectorParams, VectorParams

        client = self._get_qdrant_client()
        existing = {c.name for c in client.get_collections().collections}
        if self.collection_name in existing:
            info = client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            meta_dim = vectors_cfg["dense"].size if isinstance(vectors_cfg, dict) and "dense" in vectors_cfg else None
            stored_dim = self._local_dense_dim(client)
            if meta_dim == vector_dim and (stored_dim is None or stored_dim == vector_dim):
                return

            # Recreate collection when switching embedding providers changes dense dimension.
            if not self.qdrant_url:
                # Close local Qdrant first so Windows releases storage.sqlite before rmtree.
                self.close()
                col_dir = self.processed_dir / "qdrant" / "collection" / self.collection_name
                if col_dir.exists():
                    shutil.rmtree(col_dir)
                meta_file = self.processed_dir / "qdrant" / "meta.json"
                if meta_file.exists():
                    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(meta_data, dict) and "collections" in meta_data:
                        meta_data["collections"].pop(self.collection_name, None)
                        meta_file.write_text(json.dumps(meta_data), encoding="utf-8")
                client = self._get_qdrant_client()
            else:
                client.delete_collection(self.collection_name)

        client.create_collection(
            collection_name=self.collection_name,
            vectors_config={"dense": VectorParams(size=vector_dim, distance=Distance.COSINE)},
            sparse_vectors_config={"bm25": SparseVectorParams()},
        )

    def _upsert_qdrant(self, chunks: list[Chunk], index_texts: list[str], dense_matrix: np.ndarray) -> None:
        from qdrant_client.models import PointStruct, SparseVector

        if dense_matrix.shape[0] == 0:
            return

        self._ensure_qdrant_collection(vector_dim=int(dense_matrix.shape[1]))
        client = self._get_qdrant_client()

        points: list[PointStruct] = []
        for idx, (chunk, idx_text) in enumerate(zip(chunks, index_texts)):
            sp_indices, sp_values = build_sparse_vector(idx_text)
            payload = chunk.model_dump()
            payload["index_text"] = idx_text
            points.append(
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.id)),
                    vector={
                        "dense": dense_matrix[idx].tolist(),
                        "bm25": SparseVector(indices=sp_indices, values=sp_values),
                    },
                    payload=payload,
                )
            )

        batch_size = 64
        for start in range(0, len(points), batch_size):
            client.upsert(collection_name=self.collection_name, points=points[start : start + batch_size])

    def _build_local_indexes(self, chunks: list[Chunk], dense_matrix: np.ndarray) -> None:
        self.chunks = list(chunks)
        self._index_texts = [format_chunk_for_index(c) for c in self.chunks]
        self._dense_matrix = dense_matrix
        tokenized = [tokenize(t) for t in self._index_texts]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def index_chunks(self, chunks: list[Chunk]) -> dict[str, Any]:
        """Persist chunks, build dense + BM25 vectors, and store in the active backend."""
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = save_jsonl(chunks, self.processed_dir / "chunks.jsonl")

        index_texts = [format_chunk_for_index(c) for c in chunks]
        dense_matrix = self.embedder.fit_transform(index_texts)
        self._build_local_indexes(chunks, dense_matrix)

        if self.backend == "qdrant" and chunks:
            self._upsert_qdrant(chunks, index_texts, dense_matrix)

        # Persist embeddings for reuse on reload (avoids re-calling API embedders).
        np.save(self.processed_dir / "embeddings.npy", dense_matrix)
        meta = {
            "backend": self.backend,
            "embedding_provider": self.embedder.provider,
            "collection_name": self.collection_name,
            "total_chunks": len(chunks),
            "vector_dim": int(dense_matrix.shape[1]) if dense_matrix.ndim == 2 and dense_matrix.shape[0] else 0,
        }
        (self.processed_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return {
            **meta,
            "chunks_path": str(chunks_path),
        }

    def load_from_processed(self) -> int:
        """Reload persisted chunks and dense/BM25 indexes from data/processed."""
        chunks = load_chunks_jsonl(self.processed_dir / "chunks.jsonl")
        if not chunks:
            self._build_local_indexes([], np.zeros((0, 0), dtype=np.float32))
            return 0

        index_texts = [format_chunk_for_index(c) for c in chunks]
        emb_path = self.processed_dir / "embeddings.npy"
        meta_path = self.processed_dir / "index_meta.json"
        meta_provider = None
        if meta_path.exists():
            meta_provider = json.loads(meta_path.read_text(encoding="utf-8")).get("embedding_provider")

        dense_matrix: np.ndarray | None = None
        if emb_path.exists() and meta_provider in {None, self.embedder.provider}:
            loaded = np.load(emb_path)
            if loaded.shape[0] == len(chunks):
                dense_matrix = loaded
                self.embedder.fit_only(index_texts)

        if dense_matrix is None:
            dense_matrix = self.embedder.fit_transform(index_texts)

        self._build_local_indexes(chunks, dense_matrix)
        return len(chunks)

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[dict[str, Any]]:
        """Run Hybrid Dense + BM25 search with Reciprocal Rank Fusion (RRF)."""
        if not query.strip():
            return []

        if self.backend == "qdrant" and self._qdrant_available_for_query():
            return self._search_qdrant(query, top_k=top_k, rrf_k=rrf_k)

        return self._search_local(query, top_k=top_k, rrf_k=rrf_k)

    def _qdrant_available_for_query(self) -> bool:
        return self._qdrant_client is not None or (self.processed_dir / "qdrant").exists() or bool(self.qdrant_url)

    def _search_qdrant(self, query: str, top_k: int, rrf_k: int) -> list[dict[str, Any]]:
        from qdrant_client.models import Filter, Fusion, FusionQuery, HasIdCondition, Prefetch, SparseVector

        client = self._get_qdrant_client()
        q_dense = self.embedder.transform_query(query).tolist()
        sp_indices, sp_values = build_sparse_vector(query)

        prefetch = [Prefetch(query=q_dense, using="dense", limit=top_k * 2)]
        if sp_indices:
            prefetch.append(
                Prefetch(
                    query=SparseVector(indices=sp_indices, values=sp_values),
                    using="bm25",
                    limit=top_k * 2,
                )
            )

        resp = client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
        )
        if not resp.points:
            return []

        hit_ids = [p.id for p in resp.points]
        id_filter = Filter(must=[HasIdCondition(has_id=hit_ids)])

        dense_resp = client.query_points(
            collection_name=self.collection_name,
            query=q_dense,
            using="dense",
            query_filter=id_filter,
            limit=len(hit_ids),
        )
        dense_map = {p.id: round(float(p.score), 4) for p in dense_resp.points}

        bm25_map: dict[Any, float] = {}
        if sp_indices:
            bm25_resp = client.query_points(
                collection_name=self.collection_name,
                query=SparseVector(indices=sp_indices, values=sp_values),
                using="bm25",
                query_filter=id_filter,
                limit=len(hit_ids),
            )
            bm25_map = {p.id: round(float(p.score), 4) for p in bm25_resp.points}

        results: list[dict[str, Any]] = []
        for point in resp.points:
            payload = dict(point.payload or {})
            payload.pop("index_text", None)
            payload["score"] = round(float(point.score), 4)
            payload["dense_raw"] = dense_map.get(point.id, 0.0)
            payload["bm25_raw"] = bm25_map.get(point.id, 0.0)
            results.append(payload)
        return results

    def _search_local(self, query: str, top_k: int, rrf_k: int) -> list[dict[str, Any]]:
        if not self.chunks or self._bm25 is None or self._dense_matrix.size == 0:
            return []

        q_vec = self.embedder.transform_query(query).reshape(1, -1)
        dense_scores = cosine_similarity(q_vec, self._dense_matrix).flatten()
        dense_ranks = np.argsort(dense_scores)[::-1]

        bm25_scores = self._bm25.get_scores(tokenize(query))
        bm25_ranks = np.argsort(bm25_scores)[::-1]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_ranks):
            if dense_scores[idx] > 0:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(bm25_ranks):
            if bm25_scores[idx] > 0:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for idx, score in ranked:
            item = self.chunks[idx].model_dump()
            item["score"] = round(score, 4)
            item["dense_raw"] = round(float(dense_scores[idx]), 4)
            item["bm25_raw"] = round(float(bm25_scores[idx]), 4)
            results.append(item)
        return results


def run_ingestion(
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    strategy: ChunkStrategy | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_chunk_chars: int | None = None,
    backend: IndexBackend | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> dict[str, Any]:
    """Run the full ingestion pipeline: load -> chunk -> persist -> hybrid index."""
    src_dir = Path(raw_dir or settings.data_raw_dir)
    out_dir = Path(processed_dir or settings.data_processed_dir)

    documents = load_directory(src_dir)
    docs_path = save_jsonl(documents, out_dir / "documents.jsonl")

    chunks = chunk_documents(
        documents,
        strategy=strategy or settings.chunk_strategy,
        chunk_size=chunk_size if chunk_size is not None else settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        min_chunk_chars=min_chunk_chars if min_chunk_chars is not None else settings.min_chunk_chars,
    )

    indexer = HybridIndexer(
        processed_dir=out_dir,
        backend=backend or settings.index_backend,
        embedding_provider=embedding_provider or settings.embedding_provider,
    )
    try:
        index_summary = indexer.index_chunks(chunks)
    finally:
        indexer.close()

    return {
        "documents_loaded": len(documents),
        "documents_path": str(docs_path),
        "chunks_created": len(chunks),
        **index_summary,
    }


if __name__ == "__main__":
    summary = run_ingestion()
    print("Ingestion complete:")
    print(json.dumps(summary, indent=2))

    indexer = HybridIndexer()
    indexer.load_from_processed()
    sample_query = "How did HelixAI acquisition impact NovaCloud GPU capacity?"
    hits = indexer.search(sample_query, top_k=3)
    print(f"\nSample hybrid search for: {sample_query!r}")
    for hit in hits:
        print(
            f"- {hit['source']} (score={hit['score']}, dense={hit.get('dense_raw')}, "
            f"bm25={hit.get('bm25_raw')}, section={hit.get('section')})"
        )
