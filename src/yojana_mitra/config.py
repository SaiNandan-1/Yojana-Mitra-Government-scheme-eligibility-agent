"""Settings from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

try:
    from dotenv import load_dotenv

    load_dotenv(override=False)
except ImportError:  # pragma: no cover
    pass

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class ConfigError(ValueError):
    pass


def _int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer") from exc
    if not lo <= v <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}")
    return v


def _float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if not lo <= v <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}")
    return v


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    return default if not raw else raw in {"1", "true", "yes", "on"}


def validate_ollama_host(url: str, allow_remote: bool) -> str:
    """Profile data must not leave the machine unless the user explicitly allows it, and never unencrypted."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ConfigError("OLLAMA_HOST must be an http(s) URL, e.g. http://127.0.0.1:11434")
    if parsed.username or parsed.password:
        raise ConfigError("OLLAMA_HOST must not contain credentials")
    if parsed.hostname not in LOCAL_HOSTS:
        if not allow_remote:
            raise ConfigError(
                "OLLAMA_HOST points to another machine. Citizen data would leave this computer. "
                "Set ALLOW_REMOTE_OLLAMA=1 only if you trust that server."
            )
        if parsed.scheme != "https":
            raise ConfigError("A remote OLLAMA_HOST must use https so profile data is encrypted in transit.")
    return url.rstrip("/")


@dataclass(frozen=True)
class Settings:
    ollama_host: str
    ollama_api_key: str = field(repr=False)  # only for Ollama Cloud; never logged or shown
    gemini_api_key: str = field(repr=False)  # only for the hosted demo on Gemini; never logged or shown
    chat_model: str
    embed_model: str
    embed_query_prefix: str
    embed_doc_prefix: str
    embed_on_cpu: bool
    temperature: float
    num_ctx: int
    llm_timeout_s: int
    chroma_dir: Path
    top_k: int
    max_distance: float
    fast_replies: bool
    max_user_chars: int
    max_turns_per_session: int
    llm_provider: str = "ollama"  # "ollama" (local or Ollama Cloud) or "gemini" (hosted demo)
    embed_backend: str = "ollama"  # "ollama", or "hashing" (offline, for hosts without an embedding model)
    structured_output: bool = True  # Ollama's JSON-schema mode; Ollama Cloud models don't support it
    auto_ingest: bool = False  # build the index on first start (for cloud deployments)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    allow_remote = _bool("ALLOW_REMOTE_OLLAMA")
    return Settings(
        ollama_host=validate_ollama_host(os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"), allow_remote),
        ollama_api_key=os.getenv("OLLAMA_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        chat_model=os.getenv("CHAT_MODEL", "qwen3:4b"),
        embed_model=os.getenv("EMBED_MODEL", "bge-m3"),
        embed_query_prefix=os.getenv("EMBED_QUERY_PREFIX", ""),
        embed_doc_prefix=os.getenv("EMBED_DOC_PREFIX", ""),
        embed_on_cpu=_bool("EMBED_ON_CPU", True),
        temperature=_float("TEMPERATURE", 0.3, 0.0, 1.5),
        num_ctx=_int("NUM_CTX", 4096, 2048, 131072),
        llm_timeout_s=_int("LLM_TIMEOUT_S", 300, 10, 1800),
        chroma_dir=Path(os.getenv("CHROMA_DIR", "./chroma_db")).expanduser().resolve(),
        top_k=_int("TOP_K", 3, 1, 20),
        max_distance=_float("MAX_DISTANCE", 0.65, 0.05, 2.0),
        fast_replies=_bool("FAST_REPLIES", False),
        max_user_chars=_int("MAX_USER_CHARS", 1000, 50, 5000),
        max_turns_per_session=_int("MAX_TURNS_PER_SESSION", 60, 5, 1000),
        llm_provider=_choice("LLM_PROVIDER", "ollama", ("ollama", "gemini")),
        embed_backend=_choice("EMBED_BACKEND", "ollama", ("ollama", "hashing")),
        structured_output=_bool("STRUCTURED_OUTPUT", True),
        auto_ingest=_bool("AUTO_INGEST", False),
    )


def _choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = os.getenv(name, default).strip().lower()
    if value not in allowed:
        raise ConfigError(f"{name} must be one of: {', '.join(allowed)}")
    return value
