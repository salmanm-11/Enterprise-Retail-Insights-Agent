"""Embedding providers: Gemini Embedding API (`google-genai`) and deterministic offline fallback."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

from google import genai
from google.genai import types

from src.config import Settings, get_settings
from src.logging_utils import redact_text

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class EmbeddingProvider(Protocol):
    """Protocol for text embedding generators."""

    provider_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""


class GeminiEmbeddingProvider:
    """Generates embeddings using the Google Gemini Embedding API."""

    provider_name = "gemini"

    def __init__(self, settings: Settings) -> None:
        api_key = settings.gemini_api_key.get_secret_value().strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbeddingProvider.")
        self._settings = settings
        self._model = settings.gemini_embedding_model
        self._client = genai.Client(api_key=api_key)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            try:
                resp = self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                )
            except Exception as exc:
                safe_msg = redact_text(str(exc), self._settings.known_secrets())
                raise RuntimeError(f"Gemini embedding request failed: {safe_msg}") from exc
            for emb in resp.embeddings or []:
                vectors.append(list(emb.values or []))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        try:
            resp = self._client.models.embed_content(
                model=self._model,
                contents=text,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            )
        except Exception as exc:
            safe_msg = redact_text(str(exc), self._settings.known_secrets())
            raise RuntimeError(f"Gemini query embedding failed: {safe_msg}") from exc
        if not resp.embeddings:
            raise RuntimeError("Gemini embedding API returned no embeddings.")
        return list(resp.embeddings[0].values or [])


class DeterministicLocalEmbeddings:
    """Offline deterministic 384-dim hashed bag-of-ngrams embedder for tests & CI."""

    provider_name = "local"

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)

        features: list[str] = []
        # Repeat exact word tokens twice so short acronyms like SP/RJ/MG carry strong signal
        features.extend(tokens)
        features.extend(tokens)
        # Add token bigrams and character trigrams for robust fuzzy matching
        for idx in range(len(tokens) - 1):
            features.append(f"{tokens[idx]}_{tokens[idx + 1]}")
        for tok in tokens:
            if len(tok) >= 4:
                for j in range(len(tok) - 2):
                    features.append(f"c3:{tok[j : j + 3]}")

        if not features:
            vec[0] = 1.0
            return vec

        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def get_embedding_provider(
    settings: Settings | None = None,
    *,
    force_local: bool = False,
) -> EmbeddingProvider:
    """Return GeminiEmbeddingProvider when configured, else DeterministicLocalEmbeddings."""
    cfg = settings or get_settings()
    if force_local or cfg.offline_mode or not cfg.has_gemini_key():
        return DeterministicLocalEmbeddings()
    return GeminiEmbeddingProvider(cfg)
