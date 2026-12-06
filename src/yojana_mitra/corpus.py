"""Load scheme guideline documents and split them into retrievable chunks.

A document is Markdown with a JSON front-matter block:

    ---
    {"id": "pm_kisan", "name": "...", "level": "central", "state": "ALL", ...}
    ---
    # Title
    ## Eligibility
    ...

Chunks follow section boundaries, so a retrieved passage is a coherent unit
("Eligibility", "Benefits") that can be cited. Long sections are split with overlap.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from .profile import STATES_AND_UTS

MAX_DOC_BYTES = 200_000
_ID_RE = re.compile(r"^[a-z0-9_]{2,40}$")


class CorpusError(ValueError):
    pass


class BenefitVariant(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    when: dict  # a rule leaf, e.g. {"field": "age", "op": "gte", "value": 80}
    annual_inr: int = Field(ge=0)


class Benefit(BaseModel):
    """Structured benefit, used by the household planner to total up value."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["cash", "one_time", "cover", "loan", "pension", "savings", "in_kind"]
    annual_inr: int | None = Field(default=None, ge=0)  # recurring cash per year
    amount_inr: int | None = Field(default=None, ge=0)  # one-time grant, cover or loan ceiling
    note: str | None = Field(default=None, max_length=200)
    variants: tuple[BenefitVariant, ...] = ()


class SchemeMeta(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str = Field(min_length=3, max_length=200)
    level: Literal["central", "state"]
    state: str
    category: str = Field(min_length=2, max_length=80)
    source_url: HttpUrl
    last_verified: date
    scope: Literal["person", "household"] = "person"  # household = at most one beneficiary per family
    benefit: Benefit | None = None
    documents: tuple[str, ...] = ()
    apply_via: str | None = None
    enrolment: Literal["open", "closed"] = "open"
    enrolment_note: str | None = Field(default=None, max_length=400)
    conflicts_with: tuple[str, ...] = ()
    deadline: str | None = Field(default=None, max_length=200)

    @field_validator("id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError("id must be 2-40 chars of a-z, 0-9, _")
        return v

    @field_validator("state")
    @classmethod
    def _state(cls, v: str) -> str:
        if v != "ALL" and v not in STATES_AND_UTS:
            raise ValueError("state must be 'ALL' or a state/UT name")
        return v


@dataclass(frozen=True)
class SchemeDoc:
    meta: SchemeMeta
    sections: tuple[tuple[str, str], ...]  # (section title, text)


@dataclass(frozen=True)
class Chunk:
    id: str
    scheme_id: str
    scheme_name: str
    section: str
    text: str
    state: str
    level: str
    source_url: str

    @property
    def embed_text(self) -> str:
        return f"{self.scheme_name}. {self.section}.\n{self.text}"

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.embed_text.encode("utf-8")).hexdigest()[:16]


def parse_document(raw: str, origin: str = "<doc>") -> SchemeDoc:
    if not raw.startswith("---\n"):
        raise CorpusError(f"{origin}: missing front matter")
    try:
        _, front, body = raw.split("---\n", 2)
        meta = SchemeMeta.model_validate(json.loads(front))
    except (ValueError, json.JSONDecodeError) as exc:
        raise CorpusError(f"{origin}: invalid front matter ({exc})") from exc
    sections: list[tuple[str, str]] = []
    current, buf = None, []
    for line in body.splitlines():
        if line.startswith("## "):
            if current and "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        elif current is not None:
            buf.append(line)
    if current and "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))
    if not sections:
        raise CorpusError(f"{origin}: no '## ' sections found")
    return SchemeDoc(meta, tuple(sections))


def load_corpus(directory: Path | None = None) -> list[SchemeDoc]:
    """Load all scheme documents. Files must live directly inside the directory (no symlinks)."""
    if directory is None:
        base = resources.files("yojana_mitra.data").joinpath("schemes")
        paths = sorted((p for p in base.iterdir() if p.name.endswith(".md")), key=lambda p: p.name)
        raws = [(p.name, p.read_text("utf-8")) for p in paths]
    else:
        root = directory.resolve()
        raws = []
        for p in sorted(root.glob("*.md")):
            if p.is_symlink() or p.resolve().parent != root:
                raise CorpusError(f"{p.name}: symlinks and files outside the corpus folder are not allowed")
            if p.stat().st_size > MAX_DOC_BYTES:
                raise CorpusError(f"{p.name}: file too large")
            raws.append((p.name, p.read_text("utf-8")))
    docs = [parse_document(raw, name) for name, raw in raws]
    ids = [d.meta.id for d in docs]
    if len(ids) != len(set(ids)):
        raise CorpusError("duplicate scheme ids in corpus")
    return docs


def chunk_document(doc: SchemeDoc, max_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for title, text in doc.sections:
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:30] or "section"
        pieces = _split(text, max_chars, overlap)
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"{doc.meta.id}:{slug}:{i}",
                    scheme_id=doc.meta.id,
                    scheme_name=doc.meta.name,
                    section=title,
                    text=piece,
                    state=doc.meta.state,
                    level=doc.meta.level,
                    source_url=str(doc.meta.source_url),
                )
            )
    return chunks


def _split(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces, cur = [], ""
    for s in sentences:
        if cur and len(cur) + 1 + len(s) > max_chars:
            pieces.append(cur)
            tail = cur[-overlap:]
            cur = tail[tail.find(" ") + 1:] + " " + s if " " in tail else s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces
