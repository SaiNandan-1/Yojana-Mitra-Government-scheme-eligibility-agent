import json
import os

import pytest

from yojana_mitra.corpus import CorpusError, chunk_document, load_corpus, parse_document
from yojana_mitra.embeddings import EmbeddingError, HashingEmbedder, OllamaEmbedder
from yojana_mitra.evaluation import run_retrieval_eval
from yojana_mitra.store import SchemeStore, StoreError, persistent_client

META = {"id": "demo_scheme", "name": "Demo Scheme", "level": "central", "state": "ALL", "category": "Test",
        "source_url": "https://example.gov.in/", "last_verified": "2026-12-04"}


def _doc(meta=None, body="# Demo\n\n## Overview\nSome text.\n\n## Eligibility\nAge 18 or above.\n"):
    return "---\n" + json.dumps(meta or META) + "\n---\n" + body


# ---- corpus -----------------------------------------------------------------------
def test_bundled_corpus_loads(docs):
    assert len(docs) == 23
    assert {d.meta.id for d in docs if d.meta.level == "state"} == {
        "tn_magalir_urimai", "tn_pudhumai_penn", "tn_tamizh_pudhalvan", "tn_cmchis", "tn_elderly_health"}
    assert all(d.meta.state == "Tamil Nadu" for d in docs if d.meta.level == "state")
    for d in docs:
        titles = [t for t, _ in d.sections]
        assert "Eligibility" in titles and "How to apply" in titles, d.meta.id


def test_parse_sections():
    d = parse_document(_doc())
    assert [t for t, _ in d.sections] == ["Overview", "Eligibility"]


@pytest.mark.parametrize(
    "raw",
    [
        "# no front matter",
        _doc({**META, "id": "Bad ID!"}),
        _doc({**META, "state": "Atlantis"}),
        _doc({**META, "source_url": "not-a-url"}),
        _doc({**META, "unexpected": 1}),
        _doc(body="# Title only\nno sections"),
    ],
)
def test_invalid_documents_rejected(raw):
    with pytest.raises(CorpusError):
        parse_document(raw)


def test_long_sections_split_with_overlap():
    long = " ".join(f"Sentence number {i} explains a rule." for i in range(80))
    d = parse_document(_doc(body=f"## Eligibility\n{long}\n"))
    chunks = chunk_document(d, max_chars=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 + 60 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunks[0].text.split()[-1] in chunks[1].text  # overlap carries context


def test_corpus_dir_rejects_symlinks_and_big_files(tmp_path):
    (tmp_path / "a.md").write_text(_doc())
    outside = tmp_path.parent / "outside.md"
    outside.write_text(_doc({**META, "id": "other"}))
    os.symlink(outside, tmp_path / "link.md")
    with pytest.raises(CorpusError, match="symlink"):
        load_corpus(tmp_path)
    (tmp_path / "link.md").unlink()
    (tmp_path / "big.md").write_text(_doc({**META, "id": "big"}) + "x" * 300_000)
    with pytest.raises(CorpusError, match="too large"):
        load_corpus(tmp_path)


def test_duplicate_ids_rejected(tmp_path):
    (tmp_path / "a.md").write_text(_doc())
    (tmp_path / "b.md").write_text(_doc())
    with pytest.raises(CorpusError, match="duplicate"):
        load_corpus(tmp_path)


# ---- store ------------------------------------------------------------------------
def test_ingest_is_incremental(tmp_path, docs):
    s = SchemeStore(persistent_client(tmp_path), HashingEmbedder())
    first = s.ingest(docs)
    assert first.added == first.total > 90 and first.deleted == 0
    again = s.ingest(docs)
    assert again.unchanged == first.total and again.added == again.updated == 0

    edited = parse_document(_doc())
    report = s.ingest(docs[:-1] + [edited])
    assert report.deleted > 0 and report.added == 2
    assert s.count() == report.total


def test_embedding_model_mismatch_detected(tmp_path, docs):
    client = persistent_client(tmp_path)
    SchemeStore(client, HashingEmbedder(model="model-a")).ingest(docs[:1])
    with pytest.raises(StoreError, match="rebuild"):
        SchemeStore(client, HashingEmbedder(model="model-b"))


def test_rebuild(tmp_path, docs):
    s = SchemeStore(persistent_client(tmp_path), HashingEmbedder())
    s.ingest(docs)
    r = s.ingest(docs[:2], rebuild=True)
    assert r.deleted == 0 and s.count() == r.total


def test_empty_index_error(tmp_path):
    s = SchemeStore(persistent_client(tmp_path), HashingEmbedder())
    with pytest.raises(StoreError, match="ingest"):
        s.search("anything")


def test_state_filter(store):
    q = "monthly 1000 rupees for women heads of family Magalir Urimai"
    tn = {h.scheme_id for h in store.search(q, state="Tamil Nadu", k=10, max_distance=2)}
    kl = {h.scheme_id for h in store.search(q, state="Kerala", k=10, max_distance=2)}
    none = {h.scheme_id for h in store.search(q, state=None, k=10, max_distance=2)}
    assert "tn_magalir_urimai" in tn
    assert not any(s.startswith("tn_") for s in kl | none)


def test_scheme_filter_and_distance_threshold(store):
    hits = store.search("documents required", scheme_id="pmuy", k=5, max_distance=2)
    assert hits and {h.scheme_id for h in hits} == {"pmuy"}
    assert store.search("zzz qqq xxx", k=5, max_distance=0.05) == []


def test_retrieval_baseline_with_lexical_embedder(store):
    # Regression floor for the offline hashing embedder; bge-m3 via Ollama scores higher.
    m = run_retrieval_eval(store, k=5)
    assert m.n == 34
    assert m.hit_at_k >= 0.7, m.misses


# ---- Ollama embedder ----------------------------------------------------------------
class _FakeOllama:
    def __init__(self, dim=4, bad=None, exc=None):
        self.calls, self.dim, self.bad, self.exc = [], dim, bad, exc

    def embed(self, model, input):
        if self.exc:
            raise self.exc
        self.calls.append(list(input))
        vecs = [[0.1] * self.dim for _ in input]
        if self.bad == "count":
            vecs = vecs[:-1]
        if self.bad == "nan":
            vecs[0][0] = float("nan")
        return {"embeddings": vecs}


def test_ollama_embedder_batches_and_prefixes():
    fake = _FakeOllama()
    e = OllamaEmbedder(fake, "bge-m3", query_prefix="q: ", doc_prefix="d: ", batch_size=2)
    assert len(e.embed_documents(["a", "b", "c"])) == 3
    assert fake.calls == [["d: a", "d: b"], ["d: c"]]
    e.embed_query("x")
    assert fake.calls[-1] == ["q: x"]


@pytest.mark.parametrize("bad", ["count", "nan"])
def test_ollama_embedder_rejects_malformed(bad):
    with pytest.raises(EmbeddingError):
        OllamaEmbedder(_FakeOllama(bad=bad), "m").embed_documents(["a", "b"])


def test_ollama_embedder_error_hints():
    class NotFound(Exception):
        status_code = 404

    with pytest.raises(EmbeddingError, match="ollama pull bge-m3"):
        OllamaEmbedder(_FakeOllama(exc=NotFound("model not found")), "bge-m3").embed_query("x")
    with pytest.raises(EmbeddingError, match="ollama serve"):
        OllamaEmbedder(_FakeOllama(exc=ConnectionError("refused")), "bge-m3").embed_query("x")
