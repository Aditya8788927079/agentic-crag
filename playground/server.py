"""FastAPI web playground server for Agentic CRAG + Multi-Hop."""

from __future__ import annotations

import base64
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models import Document
from src.ingestion.chunker import ChunkStrategy, chunk_document, count_tokens, find_overlap_suffix
from src.ingestion.loader import load_directory

DATA_DIR = ROOT_DIR / "data" / "raw"
HTML_PATH = Path(__file__).resolve().parent / "index.html"
CHUNKING_HTML_PATH = Path(__file__).resolve().parent / "chunking.html"

load_dotenv(ROOT_DIR / ".env")

app = FastAPI(title="Agentic CRAG Playground")

_chunks = None
_index = None
_engine_error: str | None = None


def _get_engine():
    global _chunks, _index, _engine_error
    if _index is not None:
        from playground.engine import run_crag, run_naive_rag
        return _chunks, _index, run_crag, run_naive_rag
    try:
        from playground.engine import HybridIndex, load_documents, run_crag, run_naive_rag
    except ModuleNotFoundError as exc:
        _engine_error = f"CRAG query engine dependency missing ({exc}). Run: python -m pip install scikit-learn"
        raise HTTPException(status_code=503, detail=_engine_error) from exc
    _chunks = load_documents(DATA_DIR)
    _index = HybridIndex(_chunks)
    return _chunks, _index, run_crag, run_naive_rag


def reload_index() -> None:
    global _chunks, _index
    from playground.engine import HybridIndex, load_documents

    _chunks = load_documents(DATA_DIR)
    _index = HybridIndex(_chunks)


class QueryRequest(BaseModel):
    question: str
    provider: str = "demo"
    api_key: str = ""
    model_name: str = ""


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> str:
    return HTML_PATH.read_text(encoding="utf-8")


@app.get("/chunking", response_class=HTMLResponse)
def serve_chunking_ui() -> str:
    return CHUNKING_HTML_PATH.read_text(encoding="utf-8")


@app.get("/api/chunking/docs")
def list_chunking_docs() -> dict:
    docs = load_directory(DATA_DIR)
    return {
        "docs": [
            {
                "id": d.id,
                "source": d.source,
                "file_type": d.file_type,
                "page_number": d.page_number,
                "title": d.title,
                "content": d.content,
                "char_count": len(d.content),
                "token_count": count_tokens(d.content),
                "metadata": d.metadata,
            }
            for d in docs
        ]
    }


class ChunkingRequest(BaseModel):
    doc_id: str | None = None
    custom_text: str | None = None
    file_type: Literal["md", "txt", "html", "pdf"] = "md"
    strategy: ChunkStrategy = "hierarchical"
    chunk_size: int = 400
    chunk_overlap: int = 80
    min_chunk_chars: int = 30


@app.post("/api/chunking/run")
def run_chunking_lab(req: ChunkingRequest) -> dict:
    if req.custom_text is not None and req.custom_text.strip():
        target_doc = Document(
            id="custom_sandbox",
            content=req.custom_text,
            source="custom_input." + req.file_type,
            file_type=req.file_type,
            title="Custom Input",
        )
    elif req.doc_id:
        loaded_docs = load_directory(DATA_DIR)
        match = next((d for d in loaded_docs if d.id == req.doc_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Document '{req.doc_id}' not found.")
        target_doc = match
    else:
        raise HTTPException(status_code=400, detail="Provide either doc_id or custom_text.")

    try:
        chunks = chunk_document(
            target_doc,
            strategy=req.strategy,
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
            min_chunk_chars=req.min_chunk_chars,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    serialized = []
    for i, c in enumerate(chunks):
        overlap = find_overlap_suffix(chunks[i - 1].text, c.text) if i > 0 else ""
        item = c.model_dump()
        item["overlap_with_prev"] = overlap
        serialized.append(item)

    char_counts = [c.metadata["char_count"] for c in chunks]
    token_counts = [c.metadata["token_count"] for c in chunks]
    return {
        "document": {
            "id": target_doc.id,
            "source": target_doc.source,
            "file_type": target_doc.file_type,
            "char_count": len(target_doc.content),
            "token_count": count_tokens(target_doc.content),
        },
        "summary": {
            "strategy": req.strategy,
            "total_chunks": len(chunks),
            "avg_chars": round(sum(char_counts) / len(char_counts), 1) if char_counts else 0,
            "avg_tokens": round(sum(token_counts) / len(token_counts), 1) if token_counts else 0,
            "min_chars": min(char_counts) if char_counts else 0,
            "max_chars": max(char_counts) if char_counts else 0,
        },
        "chunks": serialized,
    }


@app.get("/api/docs")
def list_docs() -> dict:
    chunks, _, _, _ = _get_engine()
    counts = Counter(c["source"] for c in chunks)
    return {
        "total_chunks": len(chunks),
        "files": [{"name": k, "chunks": v} for k, v in sorted(counts.items())],
    }


class UploadRequest(BaseModel):
    filename: str
    content_base64: str


@app.post("/api/upload")
def upload_doc(req: UploadRequest) -> dict:
    _get_engine()
    upload_dir = DATA_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(req.filename or "uploaded.txt").name
    dest = upload_dir / safe_name
    raw_b64 = req.content_base64.split(",", 1)[-1]
    dest.write_bytes(base64.b64decode(raw_b64))
    reload_index()
    chunks, _, _, _ = _get_engine()
    return {"message": f"Uploaded {safe_name}. Total chunks: {len(chunks)}", "total_chunks": len(chunks)}


@app.post("/api/query")
def query_playground(req: QueryRequest) -> dict:
    _, index, run_crag, run_naive_rag = _get_engine()
    crag_result = run_crag(
        index=index,
        question=req.question,
        provider=req.provider,
        api_key=req.api_key,
        model_name=req.model_name,
    )
    naive_result = run_naive_rag(
        index=index,
        question=req.question,
        provider=req.provider,
        api_key=req.api_key,
        model_name=req.model_name,
    )
    return {"crag": crag_result, "naive": naive_result}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("playground.server:app", host="127.0.0.1", port=8000, reload=False)
