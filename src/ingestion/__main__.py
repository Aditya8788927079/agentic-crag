"""CLI entrypoint for `python -m src.ingestion`."""

import argparse
import json

from src.ingestion.indexer import HybridIndexer, run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Agentic CRAG ingestion pipeline.")
    parser.add_argument("--strategy", choices=["fixed", "recursive", "hierarchical"], default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument("--backend", choices=["auto", "qdrant", "local"], default=None)
    parser.add_argument("--provider", choices=["auto", "openai", "gemini", "huggingface", "local"], default=None)
    parser.add_argument("--query", default="How did HelixAI acquisition impact NovaCloud GPU capacity?")
    args = parser.parse_args()

    summary = run_ingestion(
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        backend=args.backend,
        embedding_provider=args.provider,
    )
    print("Ingestion complete:")
    print(json.dumps(summary, indent=2))

    indexer = HybridIndexer(
        backend=summary["backend"],
        embedding_provider=summary["embedding_provider"],
    )
    indexer.load_from_processed()
    try:
        hits = indexer.search(args.query, top_k=3)
        print(f"\nSample hybrid search for: {args.query!r}")
        for hit in hits:
            print(
                f"- {hit['source']} (score={hit['score']}, dense={hit.get('dense_raw')}, "
                f"bm25={hit.get('bm25_raw')}, section={hit.get('section')})"
            )
    finally:
        indexer.close()


if __name__ == "__main__":
    main()
