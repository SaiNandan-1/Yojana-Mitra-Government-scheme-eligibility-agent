"""The local language model, used for exactly two narrow jobs.

1. ``extract``: fill in a JSON form (Ollama structured outputs). Ollama constrains decoding to the
   JSON schema, so the reply is always well-formed JSON with the right field names and types. A
   small model can't "forget" the format, invent a tool name or print a call as text.
2. ``stream``: write a short reply from a fact sheet, token by token, so the user sees progress.

There is no tool-calling loop. Small models such as qwen3:4b are unreliable at multi-step tool use,
and every extra step costs a full model call on a laptop GPU.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from typing import Any, Protocol

log = logging.getLogger(__name__)

KEEP_ALIVE = "30m"  # keep the model in memory between messages; reloading takes a long time
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Model failure. The message is safe to show and says how to fix it."""


class LanguageModel(Protocol):
    model: str

    def extract(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]: ...

    def stream(self, system: str, user: str) -> Iterator[str]: ...


def strip_reasoning(text: str) -> str:
    """Remove chain-of-thought that some models print inline, even with thinking disabled."""
    text = _THINK_BLOCK.sub("", text or "")
    if "</think>" in text.lower():  # an unopened closing tag: keep only what follows the last one
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    return text.strip()


class ThinkFilter:
    """Drops <think>…</think> from a token stream, even when the tags are split across tokens."""

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False

    def feed(self, piece: str) -> str:
        self._buf += piece
        out = []
        while True:
            if self._inside:
                end = self._buf.lower().find("</think>")
                if end == -1:
                    self._buf = self._buf[-8:]  # keep a tail in case the tag is split
                    return "".join(out)
                self._buf = self._buf[end + len("</think>"):]
                self._inside = False
                continue
            start = self._buf.lower().find("<think>")
            if start == -1:
                # hold back a possible partial "<think" at the end
                cut = self._buf.rfind("<")
                if cut != -1 and "<think>".startswith(self._buf[cut:].lower()):
                    out.append(self._buf[:cut])
                    self._buf = self._buf[cut:]
                else:
                    out.append(self._buf)
                    self._buf = ""
                return "".join(out)
            out.append(self._buf[:start])
            self._buf = self._buf[start + len("<think>"):]
            self._inside = True

    def flush(self) -> str:
        rest, self._buf = ("" if self._inside else self._buf), ""
        return rest


class OllamaLLM:
    def __init__(self, client: Any, model: str, num_ctx: int = 4096, temperature: float = 0.3,
                 max_reply_tokens: int = 450, max_extract_tokens: int = 1024, structured: bool = True,
                 keep_alive: str | None = KEEP_ALIVE):
        self.client = client
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.max_reply_tokens = max_reply_tokens
        self.max_extract_tokens = max_extract_tokens
        self.structured = structured  # False for Ollama Cloud, which has no JSON-schema mode
        self._extra = {"keep_alive": keep_alive} if keep_alive else {}  # only meaningful for a local Ollama

    @property
    def _is_qwen3(self) -> bool:
        return self.model.lower().startswith("qwen3")

    def _think_off(self) -> dict[str, Any]:
        # Only models with a thinking mode accept the switch; others (e.g. gemma) may reject it.
        return {"think": False} if self._is_qwen3 else {}

    def _messages(self, system: str, user: str) -> list[dict[str, str]]:
        # Qwen3 reasons at length unless told "/no_think"; on a 4 GB GPU that multiplies the wait.
        if self._is_qwen3 and "/no_think" not in system:
            system += "\n\n/no_think"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def extract(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        if self.structured:
            fmt: dict[str, Any] = {"format": schema}
        else:  # no schema mode: describe the shape and parse leniently
            system += ("\n\nReply with ONE JSON object and nothing else, with exactly these keys: household (object), "
                       "members (list of objects, each with a name), remove_members (list), question (string), "
                       "off_topic (true/false). Field names and allowed values are exactly as described above.")
            fmt = {}
        try:
            resp = self.client.chat(
                model=self.model, messages=self._messages(system, user), stream=False, **self._extra,
                options={"temperature": 0, "num_ctx": self.num_ctx, "num_predict": self.max_extract_tokens},
                **fmt, **self._think_off(),
            )
        except Exception as exc:
            raise LLMError(_hint(exc, self.model)) from exc
        text = strip_reasoning(resp.message.content or "")
        try:
            data = json.loads(text) if self.structured else first_json_object(text)
        except ValueError:
            # Output was cut off (num_predict) or the server ignored the schema. Save nothing rather
            # than guess; the user is asked to rephrase.
            log.warning("extraction returned invalid JSON (%d chars)", len(text))
            return {}
        return data if isinstance(data, dict) else {}

    def stream(self, system: str, user: str) -> Iterator[str]:
        try:
            chunks = self.client.chat(
                model=self.model, messages=self._messages(system, user), stream=True, **self._extra,
                **self._think_off(),
                options={"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": self.max_reply_tokens},
            )
            filt = ThinkFilter()
            for chunk in chunks:
                piece = filt.feed(chunk.message.content or "")
                if piece:
                    yield piece
            if tail := filt.flush():
                yield tail
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(_hint(exc, self.model)) from exc


def first_json_object(text: str) -> Any:
    """The first JSON object in a reply that may wrap it in prose or ```json fences."""
    decoder = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            return decoder.raw_decode(text, i)[0]
        except ValueError:
            i = text.find("{", i + 1)
    raise ValueError("no JSON object in reply")


def _hint(exc: Exception, model: str) -> str:
    status = getattr(exc, "status_code", None)
    text = str(exc).lower()
    name = type(exc).__name__.lower()
    if status in (401, 403) or "unauthorized" in text:
        return "Ollama rejected the API key. Check OLLAMA_API_KEY."
    if status == 429 or "rate limit" in text or "too many requests" in text:
        return "The model service is busy or the usage limit was reached. Please try again in a minute."
    if status == 404 or "not found" in text:
        return f"Model '{model}' is not installed. Run: ollama pull {model}"
    # Timeouts first: TimeoutError is a subclass of OSError, and a slow model is not an unreachable one.
    if "timeout" in name or "timed out" in text or "timeout" in text:
        return (f"The model '{model}' took too long to answer. Close other heavy apps, check `ollama ps` shows "
                "the model on the GPU, or raise LLM_TIMEOUT_S in .env (then restart the app).")
    if isinstance(exc, (ConnectionError, OSError)) or "connect" in text:
        return ("Cannot reach Ollama. If it runs on this computer, start the Ollama app (or run: ollama serve). "
                "If you use Ollama Cloud, check your internet connection and OLLAMA_HOST.")
    # The server's error text describes the request (model, options), not the user's message, so it is safe
    # to log; it is cut short in case a server ever echoes input back.
    log.error("ollama call failed: %s status=%s detail=%.300s", type(exc).__name__, status, str(exc))
    code = f" (error {status})" if status else ""
    return f"The language model failed{code}. Please try again; if it keeps failing, check the app logs."
