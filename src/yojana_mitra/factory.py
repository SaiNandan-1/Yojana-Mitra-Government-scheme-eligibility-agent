"""Wire up the production components from settings."""

from __future__ import annotations

from typing import Any

from .agent import AgentError, SchemeAgent
from .config import Settings, get_settings
from .corpus import load_corpus
from .embeddings import HashingEmbedder, OllamaEmbedder
from .llm import KEEP_ALIVE, GeminiLLM, OllamaLLM
from .rules import load_rulebook
from .services import SchemeServices
from .store import SchemeStore, persistent_client


def ollama_client(settings: Settings) -> Any:
    import ollama

    headers = {"Authorization": f"Bearer {settings.ollama_api_key}"} if settings.ollama_api_key else None
    return ollama.Client(host=settings.ollama_host, timeout=settings.llm_timeout_s, headers=headers)


def build_store(settings: Settings | None = None, client: Any = None) -> SchemeStore:
    s = settings or get_settings()
    if s.embed_backend == "hashing":
        embedder: Any = HashingEmbedder()
    else:
        embedder = OllamaEmbedder(client or ollama_client(s), s.embed_model, s.embed_query_prefix, s.embed_doc_prefix,
                                  on_cpu=s.embed_on_cpu)
    return SchemeStore(persistent_client(s.chroma_dir), embedder)


def build_agent(settings: Settings | None = None) -> SchemeAgent:
    s = settings or get_settings()
    client = ollama_client(s)
    store = build_store(s, client)
    if store.count() == 0:
        if not s.auto_ingest:
            raise AgentError("The scheme index is empty. Run: yojana-mitra ingest")
        store.ingest(load_corpus())  # cloud deployments start with an empty disk
    services = SchemeServices(store, load_rulebook(), load_corpus(), s.top_k, s.max_distance)
    if s.llm_provider == "gemini":
        llm: Any = gemini_llm(s)
    else:
        llm = OllamaLLM(client, s.chat_model, num_ctx=s.num_ctx, temperature=s.temperature,
                        structured=s.structured_output, keep_alive=None if s.ollama_api_key else KEEP_ALIVE)
    return SchemeAgent(llm, services, s.max_turns_per_session, fast_replies=s.fast_replies)


def doctor(settings: Settings | None = None) -> list[tuple[str, bool, str]]:
    """Health checks for setup problems, as (check, ok, detail)."""
    s = settings or get_settings()
    out: list[tuple[str, bool, str]] = []
    client = ollama_client(s)
    try:
        listed = client.list()
        names = {m.model for m in getattr(listed, "models", [])}
        out.append(("Ollama reachable", True, s.ollama_host))
        for role, model in (("chat", s.chat_model), ("embedding", s.embed_model)):
            have = model in names or f"{model}:latest" in names
            out.append((f"{role} model '{model}' pulled", have, "" if have else f"run: ollama pull {model}"))
    except Exception as exc:  # noqa: BLE001
        out.append(("Ollama reachable", False, f"{type(exc).__name__}: start it with 'ollama serve'"))
    try:
        n = build_store(s, client).count()
        out.append(("Scheme index", n > 0, f"{n} chunks" if n else "empty: run 'yojana-mitra ingest'"))
    except Exception as exc:  # noqa: BLE001
        out.append(("Scheme index", False, str(exc)))
    return out


def gemini_llm(settings: Settings) -> GeminiLLM:
    if not settings.gemini_api_key:
        raise AgentError("LLM_PROVIDER is gemini but GEMINI_API_KEY is not set (add it to the app's Secrets).")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key,
                          http_options=types.HttpOptions(timeout=settings.llm_timeout_s * 1000))
    return GeminiLLM(client, settings.chat_model, temperature=settings.temperature)
