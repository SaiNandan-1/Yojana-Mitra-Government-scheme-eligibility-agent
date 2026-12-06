"""Embedding backends. Production uses Ollama; tests use a deterministic local embedder."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Protocol


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Embeds through a local Ollama server (default model: bge-m3, multilingual)."""

    def __init__(self, client: Any, model: str, query_prefix: str = "", doc_prefix: str = "", batch_size: int = 16,
                 on_cpu: bool = False):
        self.client = client
        self.model = model
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        # On small GPUs (4 GB) the embedding model and the chat model can't both fit in VRAM, so Ollama
        # keeps swapping them. Short query embeddings are fast on the CPU, which leaves the GPU to chat.
        self.options = {"num_gpu": 0} if on_cpu else None
        self.batch_size = batch_size
        self._dim: int | None = None

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            try:
                extra = {"options": self.options} if self.options else {}
                resp = self.client.embed(model=self.model, input=batch, **extra)
            except Exception as exc:
                raise EmbeddingError(_ollama_hint(exc, self.model)) from exc
            vectors = [list(map(float, v)) for v in getattr(resp, "embeddings", None) or resp["embeddings"]]
            if len(vectors) != len(batch):
                raise EmbeddingError("Embedding server returned the wrong number of vectors.")
            for v in vectors:
                if self._dim is None:
                    self._dim = len(v)
                if len(v) != self._dim or not all(math.isfinite(x) for x in v):
                    raise EmbeddingError("Embedding server returned malformed vectors.")
            out.extend(vectors)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


def _ollama_hint(exc: Exception, model: str) -> str:
    status = getattr(exc, "status_code", None)
    if status == 404 or "not found" in str(exc).lower():
        return f"Model '{model}' is not installed. Run: ollama pull {model}"
    if isinstance(exc, (ConnectionError, OSError)) or "connect" in str(exc).lower():
        return "Cannot reach Ollama. Is it running? Start it with: ollama serve"
    return f"Embedding failed ({type(exc).__name__})."


class HashingEmbedder:
    """Deterministic bag-of-words embedder (feature hashing, unigrams + bigrams).

    Used in tests and CI so the RAG pipeline can be exercised without a model
    server. Lexical, not semantic: good enough for a regression baseline.
    """

    def __init__(self, dim: int = 512, model: str = "hashing-512"):
        self.dim = dim
        self.model = model

    _STOP = frozenset(
        ["a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "at", "by", "with", "from", "is", "are", "be", "as", "it", "its", "this", "that", "who", "what", "which", "can", "do", "does", "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "them", "their", "there", "any", "all", "per", "up", "above", "below", "not", "no", "if", "than", "more"]
    )

    def _vec(self, text: str) -> list[float]:
        words = [w[:-1] if len(w) > 3 and w.endswith("s") else w
                 for w in re.findall(r"[a-z0-9₹]+", text.lower()) if w not in self._STOP]
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        v = [0.0] * self.dim
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)
