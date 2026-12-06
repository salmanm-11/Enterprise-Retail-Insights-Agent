"""Build or rebuild the Chroma vector index from docs/.

Usage:
    python -m scripts.build_index
    python -m scripts.build_index --offline --rebuild
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import get_settings
from src.rag.chunker import load_and_chunk_docs
from src.rag.embeddings import get_embedding_provider
from src.rag.vector_store import ChromaVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk docs/ and index into Chroma.")
    parser.add_argument("--offline", action="store_true", help="Use local deterministic embeddings.")
    parser.add_argument("--rebuild", action="store_true", help="Delete and rebuild existing collection.")
    parser.add_argument("--docs-dir", type=Path, default=None)
    args = parser.parse_args()

    settings = get_settings()
    docs_dir = args.docs_dir or settings.docs_dir
    embedder = get_embedding_provider(settings, force_local=args.offline)
    store = ChromaVectorStore(settings, embedder=embedder)

    chunks = load_and_chunk_docs(docs_dir)
    indexed = store.index_chunks(chunks, force_rebuild=args.rebuild)
    print(
        f"Indexed {indexed} chunks from '{docs_dir}' into Chroma collection "
        f"(provider={embedder.provider_name})."
    )


if __name__ == "__main__":
    main()
