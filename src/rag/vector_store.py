"""Chroma vector store indexing and top-k semantic search with sanitization."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from src.config import Settings, get_settings
from src.rag.chunker import DocumentChunk, load_and_chunk_docs
from src.rag.embeddings import EmbeddingProvider, get_embedding_provider
from src.rag.sanitizer import sanitize_untrusted_text


@dataclass(frozen=True)
class RetrievedChunk:
    """A semantic search result with source metadata and sanitization status."""

    chunk_id: str
    source: str
    title: str
    doc_id: str
    section: str
    text: str
    score: float
    injection_detected: bool


class ChromaVectorStore:
    """Persistent Chroma vector store over chunked business markdown documents."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedding_provider(self.settings)
        persist_dir = Path(self.settings.chroma_persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection_name = f"{self.settings.chroma_collection}_{self.embedder.provider_name}"

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine", "provider": self.embedder.provider_name},
        )

    def index_chunks(self, chunks: list[DocumentChunk], *, force_rebuild: bool = False) -> int:
        """Index pre-chunked documents into Chroma and return indexed count."""
        if force_rebuild:
            with contextlib.suppress(Exception):
                self._client.delete_collection(name=self._collection_name)

        collection = self._get_or_create_collection()
        if not chunks:
            return 0

        ids = [c.chunk_id for c in chunks]
        texts = [c.text for c in chunks]
        metadatas: list[dict[str, Any]] = [
            {
                "source": c.source,
                "title": c.title,
                "doc_id": c.doc_id,
                "section": c.section,
                "category": c.category,
            }
            for c in chunks
        ]
        embeddings = self.embedder.embed_documents(texts)

        collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def ensure_indexed(self, *, force_rebuild: bool = False) -> int:
        """Ensure docs/ is indexed in Chroma if the collection is currently empty."""
        collection = self._get_or_create_collection()
        if not force_rebuild and collection.count() > 0:
            return collection.count()
        chunks = load_and_chunk_docs(Path(self.settings.docs_dir))
        return self.index_chunks(chunks, force_rebuild=force_rebuild)

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        """Run semantic search and return top-k sanitized chunks with source attribution."""
        if not query or not query.strip():
            return []

        k = top_k or self.settings.top_k_results
        count = self.ensure_indexed()
        if count == 0:
            return []

        collection = self._get_or_create_collection()
        query_vec = self.embedder.embed_query(query)
        raw = collection.query(
            query_embeddings=[query_vec],
            n_results=min(k, count),
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            sanitized = sanitize_untrusted_text(text)
            # Cosine distance -> similarity score bounded [0, 1]
            similarity = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    source=str(meta.get("source", "unknown")),
                    title=str(meta.get("title", "Untitled")),
                    doc_id=str(meta.get("doc_id", "")),
                    section=str(meta.get("section", "")),
                    text=sanitized.sanitized_text,
                    score=similarity,
                    injection_detected=sanitized.injection_detected,
                )
            )
        return results

    def health_check(self) -> dict[str, Any]:
        """Report vector store readiness and indexed chunk count."""
        try:
            collection = self._get_or_create_collection()
            return {
                "status": "ok",
                "backend": self.settings.vector_backend,
                "embedding_provider": self.embedder.provider_name,
                "collection": self._collection_name,
                "indexed_chunks": collection.count(),
            }
        except Exception as exc:
            return {
                "status": "error",
                "backend": self.settings.vector_backend,
                "error": str(exc),
            }
