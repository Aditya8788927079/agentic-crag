"""Document loaders (PDF, Markdown, HTML, TXT) with metadata extraction and OCR routing."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup

from models import Document

MIN_TEXT_CHARS = 50
SUPPORTED_EXTENSIONS = {".md", ".txt", ".html", ".htm", ".pdf"}


def compute_file_hash(file_path: Path) -> str:
    """Return a short deterministic SHA-256 hex digest for a file."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]


def clean_text(text: str) -> str:
    """Normalize extracted text by stripping null bytes and excess blank lines."""
    text = text.replace("\x00", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_text_or_md(file_path: Path) -> list[Document]:
    """Load a plain text or Markdown file into a single Document."""
    ext = file_path.suffix.lower().lstrip(".")
    file_hash = compute_file_hash(file_path)
    content = clean_text(file_path.read_text(encoding="utf-8", errors="ignore"))
    if not content:
        return []

    return [
        Document(
            id=f"{file_hash}_0",
            content=content,
            source=file_path.name,
            file_type="md" if ext == "md" else "txt",
            title=file_path.stem,
            file_hash=file_hash,
        )
    ]


def load_html(file_path: Path) -> list[Document]:
    """Load an HTML file, removing script/style tags and extracting its title."""
    file_hash = compute_file_hash(file_path)
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else file_path.stem
    content = clean_text(soup.get_text(separator="\n"))
    if not content:
        return []

    return [
        Document(
            id=f"{file_hash}_0",
            content=content,
            source=file_path.name,
            file_type="html",
            title=title,
            file_hash=file_hash,
        )
    ]


def run_ocr_with_docling(file_path: Path) -> str:
    """Run OCR on a scanned PDF using Docling and return cleaned Markdown text."""
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(file_path))
    return clean_text(result.document.export_to_markdown())


def load_pdf(
    file_path: Path,
    ocr_fn: Callable[[Path], str] = run_ocr_with_docling,
) -> list[Document]:
    """Load a PDF page-by-page via PyMuPDF, routing scanned image pages to OCR."""
    file_hash = compute_file_hash(file_path)
    docs: list[Document] = []
    needs_ocr = False

    with pymupdf.open(file_path) as pdf:
        total_pages = len(pdf)
        meta = pdf.metadata or {}
        title = meta.get("title") or file_path.stem
        author = meta.get("author") or None

        for page in pdf:
            page_num = page.number + 1
            text = clean_text(page.get_text("text"))
            images = page.get_images(full=True)

            # Route to OCR when a page has embedded images but almost no selectable text.
            if len(text) < MIN_TEXT_CHARS and len(images) > 0:
                needs_ocr = True
                break

            if not text:
                continue

            docs.append(
                Document(
                    id=f"{file_hash}_p{page_num}",
                    content=text,
                    source=file_path.name,
                    file_type="pdf",
                    page_number=page_num,
                    total_pages=total_pages,
                    title=title,
                    author=author,
                    file_hash=file_hash,
                    metadata={"has_images": len(images) > 0, "ocr_used": False},
                )
            )

    if needs_ocr:
        ocr_text = clean_text(ocr_fn(file_path))
        if not ocr_text:
            return []
        return [
            Document(
                id=f"{file_hash}_ocr",
                content=ocr_text,
                source=file_path.name,
                file_type="pdf",
                total_pages=total_pages,
                title=title,
                author=author,
                file_hash=file_hash,
                metadata={"has_images": True, "ocr_used": True},
            )
        ]

    return docs


_LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".md": load_text_or_md,
    ".txt": load_text_or_md,
    ".html": load_html,
    ".htm": load_html,
    ".pdf": load_pdf,
}


def load_file(file_path: str | Path) -> list[Document]:
    """Load a single file by routing on its file extension."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    loader_fn = _LOADERS.get(path.suffix.lower())
    if loader_fn is None:
        raise ValueError(f"Unsupported file extension: {path.suffix}")

    return loader_fn(path)


def load_directory(folder: str | Path) -> list[Document]:
    """Recursively load all supported documents in a folder."""
    folder_path = Path(folder)
    if not folder_path.exists():
        return []

    documents: list[Document] = []
    for path in sorted(folder_path.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents.extend(load_file(path))
    return documents

if __name__ == "__main__":
    docs = load_directory("data/raw")
    print(f"Loaded {len(docs)} document(s):")
    for doc in docs:
        print(f"- {doc.source} | type={doc.file_type} | page={doc.page_number} | chars={len(doc.content)}")
    print(docs[0].metadata)
    print(docs[(len(docs)-1)])