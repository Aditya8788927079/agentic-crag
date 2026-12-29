"""Hierarchical and recursive chunking utilities for loaded Documents."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

import tiktoken
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from models import Chunk, Document

ChunkStrategy = Literal["fixed", "recursive", "hierarchical"]

_HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]
_RECURSIVE_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens via tiktoken cl100k_base, falling back offline to an estimate."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text))
    # Offline fallback when tiktoken BPE vocab is not cached locally
    return len(re.findall(r"\w+|[^\w\s]", text))


def _validate_params(chunk_size: int, chunk_overlap: int, min_chunk_chars: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
    if min_chunk_chars < 0:
        raise ValueError("min_chunk_chars must be >= 0.")


def _split_fixed(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[str, str | None]]:
    """Naive fixed-size character window (can split mid-word/mid-sentence)."""
    step = chunk_size - chunk_overlap
    pieces: list[tuple[str, str | None]] = []
    for start in range(0, len(text), step):
        segment = text[start : start + chunk_size].strip()
        if segment:
            pieces.append((segment, None))
        if start + chunk_size >= len(text):
            break
    return pieces


def _split_recursive(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[str, str | None]]:
    """Split on paragraph/sentence/word boundaries before falling back to characters."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_RECURSIVE_SEPARATORS,
    )
    return [(piece.strip(), None) for piece in splitter.split_text(text) if piece.strip()]


def _format_section(header_meta: dict[str, str]) -> str | None:
    parts = [header_meta[key].strip() for key in ("h1", "h2", "h3") if header_meta.get(key)]
    return " > ".join(parts) if parts else None


def _split_hierarchical(
    doc: Document,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, str | None]]:
    """Split by Markdown headers first to keep section context, then recursively."""
    has_markdown_headers = doc.file_type == "md" or bool(doc.metadata.get("ocr_used")) or "#" in doc.content
    if not has_markdown_headers:
        return _split_recursive(doc.content, chunk_size, chunk_overlap)

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_RECURSIVE_SEPARATORS,
    )

    sections = header_splitter.split_text(doc.content)
    if not sections:
        return _split_recursive(doc.content, chunk_size, chunk_overlap)

    pieces: list[tuple[str, str | None]] = []
    for sec in sections:
        section_label = _format_section(sec.metadata)
        sec_text = sec.page_content.strip()
        if not sec_text:
            continue

        if len(sec_text) <= chunk_size:
            pieces.append((sec_text, section_label))
        else:
            for sub in recursive_splitter.split_text(sec_text):
                if sub.strip():
                    pieces.append((sub.strip(), section_label))
    return pieces


def chunk_document(
    doc: Document,
    strategy: ChunkStrategy = "hierarchical",
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    min_chunk_chars: int = 30,
) -> list[Chunk]:
    """Split a single Document into Chunk objects using the chosen strategy."""
    _validate_params(chunk_size, chunk_overlap, min_chunk_chars)

    if not doc.content.strip():
        return []

    if strategy == "fixed":
        raw_pieces = _split_fixed(doc.content, chunk_size, chunk_overlap)
    elif strategy == "recursive":
        raw_pieces = _split_recursive(doc.content, chunk_size, chunk_overlap)
    elif strategy == "hierarchical":
        raw_pieces = _split_hierarchical(doc, chunk_size, chunk_overlap)
    else:
        raise ValueError(f"Unsupported chunking strategy: {strategy}")

    chunks: list[Chunk] = []
    for idx, (piece_text, section) in enumerate(
        (p for p in raw_pieces if len(p[0]) >= min_chunk_chars)
    ):
        chunks.append(
            Chunk(
                id=f"{doc.id}_c{idx}",
                doc_id=doc.id,
                chunk_index=idx,
                text=piece_text,
                source=doc.source,
                page_number=doc.page_number,
                section=section,
                metadata={
                    **doc.metadata,
                    "title": doc.title,
                    "file_type": doc.file_type,
                    "strategy": strategy,
                    "char_count": len(piece_text),
                    "token_count": count_tokens(piece_text),
                },
            )
        )
    return chunks


def chunk_documents(
    documents: list[Document],
    strategy: ChunkStrategy = "hierarchical",
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    min_chunk_chars: int = 30,
) -> list[Chunk]:
    """Chunk a list of Documents into a flat list of Chunks."""
    _validate_params(chunk_size, chunk_overlap, min_chunk_chars)
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(
                doc,
                strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                min_chunk_chars=min_chunk_chars,
            )
        )
    return all_chunks


def find_overlap_suffix(prev_text: str, curr_text: str, min_len: int = 8) -> str:
    """Return the overlapping substring between the end of prev_text and start of curr_text."""
    max_check = min(len(prev_text), len(curr_text))
    for length in range(max_check, min_len - 1, -1):
        if prev_text.endswith(curr_text[:length]):
            return curr_text[:length]
    return ""


if __name__ == "__main__":
    from src.ingestion.loader import load_directory

    docs = load_directory("data/raw")
    chunks = chunk_documents(docs, strategy="hierarchical", chunk_size=500, chunk_overlap=80)
    print(f"Loaded {len(docs)} doc(s) -> produced {len(chunks)} chunk(s):")
    for c in chunks:
        print(
            f"- {c.id} | source={c.source} | section={c.section!r} "
            f"| chars={c.metadata['char_count']} | tokens={c.metadata['token_count']}"
        )
