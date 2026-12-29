from typing import Any, Literal
from pydantic import BaseModel, Field


class Document(BaseModel):
    """Normalized document (or PDF page) returned by a loader."""
    id: str
    content: str
    source: str
    file_type: Literal["pdf", "md", "html", "txt"]
    page_number: int | None = None
    total_pages: int | None = None
    title: str | None = None
    author: str | None = None
    file_hash: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Chunked unit stored in Qdrant and graded by CRAG."""
    id: str
    doc_id: str
    chunk_index: int
    text: str
    source: str
    page_number: int | None = None
    section: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)