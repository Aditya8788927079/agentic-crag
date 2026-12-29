"""Unit and integration tests for the complete ingestion pipeline (load, chunk, index)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from src.ingestion import (
    DenseEmbedder,
    HybridIndexer,
    chunk_documents,
    load_chunks_jsonl,
    load_directory,
    load_documents_jsonl,
    load_file,
    run_ingestion,
)
from src.ingestion.indexer import build_sparse_vector
from src.ingestion.loader import load_pdf


class TestIngestionPipeline(unittest.TestCase):
    def test_loader_formats_and_ocr_routing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            md_file = tmp_path / "notes.md"
            md_file.write_text("# Title\n\n## Section A\nHelixAI added 4,096 H200 GPUs.", encoding="utf-8")
            md_docs = load_file(md_file)
            self.assertEqual(len(md_docs), 1)
            self.assertEqual(md_docs[0].file_type, "md")

            html_file = tmp_path / "page.html"
            html_file.write_text(
                "<html><head><title>Doc</title><script>bad()</script></head><body><p>Clean body.</p></body></html>",
                encoding="utf-8",
            )
            html_docs = load_file(html_file)
            self.assertEqual(len(html_docs), 1)
            self.assertEqual(html_docs[0].title, "Doc")
            self.assertNotIn("bad()", html_docs[0].content)

            digital_pdf = tmp_path / "digital.pdf"
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((40, 60), "NovaCloud Q3 revenue reached $412 million with 66% gross margin.")
            doc.save(digital_pdf)
            doc.close()

            pdf_docs = load_file(digital_pdf)
            self.assertEqual(len(pdf_docs), 1)
            self.assertEqual(pdf_docs[0].page_number, 1)
            self.assertFalse(pdf_docs[0].metadata["ocr_used"])

            img_path = tmp_path / "scan.png"
            img = Image.new("RGB", (400, 120), "white")
            ImageDraw.Draw(img).text((20, 40), "Scanned invoice", fill="black")
            img.save(img_path)

            scanned_pdf = tmp_path / "scanned.pdf"
            sdoc = pymupdf.open()
            spage = sdoc.new_page(width=400, height=120)
            spage.insert_image(spage.rect, filename=str(img_path))
            sdoc.save(scanned_pdf)
            sdoc.close()

            ocr_docs = load_pdf(scanned_pdf, ocr_fn=lambda _: "# Scanned Heading\nOCR content extracted.")
            self.assertEqual(len(ocr_docs), 1)
            self.assertTrue(ocr_docs[0].metadata["ocr_used"])

    def test_chunker_strategies_and_validation(self) -> None:
        docs = load_directory("data/raw/sample_docs")
        self.assertEqual(len(docs), 3)

        hier = chunk_documents(docs, strategy="hierarchical", chunk_size=500, chunk_overlap=80)
        self.assertGreaterEqual(len(hier), 6)
        self.assertTrue(all(c.section for c in hier))

        rec = chunk_documents(docs, strategy="recursive", chunk_size=300, chunk_overlap=50)
        self.assertGreater(len(rec), 3)
        self.assertTrue(all(c.section is None for c in rec))

        fixed = chunk_documents(docs, strategy="fixed", chunk_size=250, chunk_overlap=50)
        self.assertGreater(len(fixed), 3)

        with self.assertRaises(ValueError):
            chunk_documents(docs, strategy="recursive", chunk_size=100, chunk_overlap=100)

    def test_sparse_vector_builder(self) -> None:
        indices, values = build_sparse_vector("NovaCloud GPU capacity GPU")
        self.assertEqual(len(indices), len(values))
        self.assertEqual(len(indices), 3)
        self.assertTrue(all(i >= 0 for i in indices))
        self.assertTrue(all(v >= 1.0 for v in values))

    def test_huggingface_langchain_embedder(self) -> None:
        class _FakeHF:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return [[1.0, 0.0, 0.0] for _ in texts]

            def embed_query(self, query: str) -> list[float]:
                return [1.0, 0.0, 0.0]

        with patch("langchain_huggingface.HuggingFaceEmbeddings", _FakeHF):
            embedder = DenseEmbedder(provider="huggingface")
            mat = embedder.fit_transform(["chunk one", "chunk two"])
            q_vec = embedder.transform_query("test query")
            self.assertEqual(mat.shape, (2, 3))
            self.assertEqual(mat.dtype, np.float32)
            self.assertEqual(q_vec.shape, (3,))

    def test_end_to_end_ingestion_persist_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            processed_dir = tmp_path / "processed"
            raw_dir.mkdir()

            (raw_dir / "gpu_note.md").write_text(
                "# GPU Expansion\n\n## Oregon Cluster\nHelixAI added 4,096 H200 GPUs to reach 10,240 GPUs.",
                encoding="utf-8",
            )
            (raw_dir / "finance.txt").write_text(
                "NovaCloud Q3 revenue was $412 million and gross margin was 66 percent.",
                encoding="utf-8",
            )

            summary = run_ingestion(
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                strategy="hierarchical",
                chunk_size=400,
                chunk_overlap=60,
                backend="local",
                embedding_provider="local",
            )
            self.assertEqual(summary["documents_loaded"], 2)
            self.assertGreaterEqual(summary["chunks_created"], 2)
            self.assertEqual(summary["backend"], "local")

            persisted_docs = load_documents_jsonl(processed_dir / "documents.jsonl")
            persisted_chunks = load_chunks_jsonl(processed_dir / "chunks.jsonl")
            self.assertEqual(len(persisted_docs), 2)
            self.assertEqual(len(persisted_chunks), summary["chunks_created"])

            reloaded = HybridIndexer(
                processed_dir=processed_dir,
                backend="local",
                embedding_provider="local",
            )
            count = reloaded.load_from_processed()
            self.assertEqual(count, summary["chunks_created"])

            hits = reloaded.search("How many H200 GPUs did HelixAI add?", top_k=2)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0]["source"], "gpu_note.md")
            self.assertIn("score", hits[0])

    def test_qdrant_recreates_collection_on_dimension_change(self) -> None:
        if importlib.util.find_spec("qdrant_client") is None:
            self.skipTest("qdrant-client not installed in this environment")

        from models import Chunk

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            chunks = [
                Chunk(
                    id="c1",
                    doc_id="d1",
                    chunk_index=0,
                    text="HelixAI added 4096 GPUs in Oregon.",
                    source="doc.md",
                )
            ]

            idx1 = HybridIndexer(processed_dir=tmp_path, backend="qdrant", embedding_provider="local")
            try:
                idx1.index_chunks(chunks)
            finally:
                idx1.close()

            class _FakeHF:
                def __init__(self, **kwargs) -> None:
                    pass

                def embed_documents(self, texts: list[str]) -> list[list[float]]:
                    return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

                def embed_query(self, query: str) -> list[float]:
                    return [0.5, 0.5, 0.5, 0.5]

            with patch("langchain_huggingface.HuggingFaceEmbeddings", _FakeHF):
                idx2 = HybridIndexer(processed_dir=tmp_path, backend="qdrant", embedding_provider="huggingface")
                try:
                    summary = idx2.index_chunks(chunks)
                    self.assertEqual(summary["vector_dim"], 4)
                    hits = idx2.search("Oregon GPUs", top_k=1)
                    self.assertEqual(len(hits), 1)
                    self.assertIsNotNone(hits[0]["dense_raw"])
                    self.assertGreater(hits[0]["bm25_raw"], 0.0)
                finally:
                    idx2.close()


if __name__ == "__main__":
    unittest.main()
