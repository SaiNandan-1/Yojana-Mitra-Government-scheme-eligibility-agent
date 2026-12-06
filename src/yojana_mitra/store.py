"""ChromaDB vector store for scheme chunks: idempotent ingestion and filtered search."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from .corpus import Chunk, SchemeDoc, chunk_document
from .embeddings import Embedder

log = logging.getLogger(__name__)

COLLECTION = "scheme_chunks"
SCHEMA_VERSION = 1


class StoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    scheme_id: str
    scheme_name: str
    section: str
    text: str
    source_url: str
    distance: float


@dataclass(frozen=True)
class IngestReport:
    added: int
    updated: int
    unchanged: int
    deleted: int

    @property
    def total(self) -> int:
        return self.added + self.updated + self.unchanged


def persistent_client(path: Path) -> Any:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)  # profile-free, but keep the index private to this user
    except OSError:  # pragma: no cover - e.g. Windows
        pass
    return chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))


class SchemeStore:
    def __init__(self, client: Any, embedder: Embedder):
        self.client = client
        self.embedder = embedder
        self.col = self._open()

    def _open(self) -> Any:
        col = self.client.get_or_create_collection(
            COLLECTION,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embed_model": self.embedder.model, "schema": SCHEMA_VERSION},
            embedding_function=None,  # we always pass our own vectors; never download a default model
        )
        meta = col.metadata or {}
        if meta.get("embed_model") != self.embedder.model:
            raise StoreError(
                f"The index was built with embedding model '{meta.get('embed_model')}' but "
                f"'{self.embedder.model}' is configured. Re-run: yojana-mitra ingest --rebuild"
            )
        return col

    def count(self) -> int:
        return self.col.count()

    def ingest(self, docs: list[SchemeDoc], rebuild: bool = False) -> IngestReport:
        if rebuild:
            self.client.delete_collection(COLLECTION)
            self.col = self._open()
        chunks: list[Chunk] = [c for d in docs for c in chunk_document(d)]
        wanted = {c.id: c for c in chunks}
        existing = self.col.get(include=["metadatas"])
        old = {i: (m or {}).get("hash") for i, m in zip(existing["ids"], existing["metadatas"])}

        to_write = [c for c in chunks if old.get(c.id) != c.content_hash]
        stale = [i for i in old if i not in wanted]
        if stale:
            self.col.delete(ids=stale)
        if to_write:
            vectors = self.embedder.embed_documents([c.embed_text for c in to_write])
            self.col.upsert(
                ids=[c.id for c in to_write],
                embeddings=vectors,
                documents=[c.text for c in to_write],
                metadatas=[
                    {
                        "scheme_id": c.scheme_id,
                        "scheme_name": c.scheme_name,
                        "section": c.section,
                        "state": c.state,
                        "level": c.level,
                        "source_url": c.source_url,
                        "hash": c.content_hash,
                    }
                    for c in to_write
                ],
            )
        added = sum(1 for c in to_write if c.id not in old)
        report = IngestReport(added, len(to_write) - added, len(chunks) - len(to_write), len(stale))
        log.info("ingest: %s", report)
        return report

    def search(
        self,
        query: str,
        state: str | None = None,
        scheme_id: str | None = None,
        k: int = 5,
        max_distance: float = 0.65,
    ) -> list[Hit]:
        if self.col.count() == 0:
            raise StoreError("The scheme index is empty. Run: yojana-mitra ingest")
        clauses: list[dict] = []
        # Central schemes always apply; state schemes only for the user's own state.
        clauses.append({"$or": [{"state": "ALL"}, {"state": state}]} if state else {"state": "ALL"})
        if scheme_id:
            clauses.append({"scheme_id": scheme_id})
        where = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        res = self.col.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=max(1, min(k, 20)),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            if dist > max_distance:
                continue
            hits.append(
                Hit(cid, meta["scheme_id"], meta["scheme_name"], meta["section"], doc, meta["source_url"], round(dist, 4))
            )
        return hits
