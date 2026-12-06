from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pytest

from yojana_mitra.agent import SchemeAgent
from yojana_mitra.corpus import load_corpus
from yojana_mitra.embeddings import HashingEmbedder
from yojana_mitra.llm import LLMError
from yojana_mitra.rules import load_rulebook
from yojana_mitra.services import SchemeServices
from yojana_mitra.store import SchemeStore, persistent_client


@pytest.fixture(scope="session")
def docs():
    return load_corpus()


@pytest.fixture(scope="session")
def rulebook():
    return load_rulebook()


@pytest.fixture(scope="session")
def store(tmp_path_factory, docs):
    s = SchemeStore(persistent_client(tmp_path_factory.mktemp("chroma")), HashingEmbedder())
    s.ingest(docs)
    return s


@pytest.fixture
def services(store, rulebook, docs):
    return SchemeServices(store, rulebook, docs, top_k=3, max_distance=2.0)


@dataclass
class FakeLLM:
    """Scripted model. ``forms``: what extract() returns per turn (a dict, a callable(system, user) or an
    exception). ``replies``: what stream() writes per reply (a string, a callable(system, user) or an exception)."""

    forms: list[Any] = field(default_factory=list)
    replies: list[Any] = field(default_factory=list)
    model: str = "fake"
    extract_calls: list[tuple[str, str]] = field(default_factory=list)
    stream_calls: list[tuple[str, str]] = field(default_factory=list)

    def extract(self, system, user, schema):
        self.extract_calls.append((system, user))
        step = self.forms[len(self.extract_calls) - 1]
        if isinstance(step, Exception):
            raise step
        return step(system, user) if callable(step) else step

    def stream(self, system, user):
        self.stream_calls.append((system, user))
        step = self.replies[len(self.stream_calls) - 1]
        if isinstance(step, Exception):
            raise step
        text = step(system, user) if callable(step) else step
        for i in range(0, len(text), 7):  # arrive in pieces, like a real stream
            yield text[i:i + 7]


def form(household=None, members=None, remove=None, question="", off_topic=False) -> dict:
    return {"household": household or {}, "members": members or [], "remove_members": remove or [],
            "question": question, "off_topic": off_topic}


@pytest.fixture
def make_agent(services) -> Callable[..., tuple[SchemeAgent, FakeLLM]]:
    def _make(forms=(), replies=(), max_turns=60, fast=False):
        llm = FakeLLM(list(forms), list(replies))
        return SchemeAgent(llm, services, max_turns=max_turns, fast_replies=fast), llm

    return _make


__all__ = ["FakeLLM", "LLMError", "form"]
