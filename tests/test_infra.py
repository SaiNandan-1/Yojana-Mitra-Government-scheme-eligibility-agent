from types import SimpleNamespace

import pytest

from yojana_mitra.cli import main
from yojana_mitra.config import ConfigError, get_settings, validate_ollama_host
from yojana_mitra.llm import LLMError, OllamaLLM, ThinkFilter, strip_reasoning
from yojana_mitra.security import InputError, safe_markdown, sanitize_user_message


# ---- config ---------------------------------------------------------------------------
@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434/", "http://[::1]:11434"])
def test_local_hosts_allowed(url):
    assert validate_ollama_host(url, allow_remote=False)


@pytest.mark.parametrize(
    "url,allow,msg",
    [
        ("http://10.0.0.5:11434", False, "another machine"),
        ("http://gpu.example.com:11434", True, "https"),
        ("https://user:pw@gpu.example.com", True, "credentials"),
        ("ftp://localhost", False, "http"),
    ],
)
def test_unsafe_hosts_refused(url, allow, msg):
    with pytest.raises(ConfigError, match=msg):
        validate_ollama_host(url, allow_remote=allow)


def test_remote_https_allowed_when_opted_in():
    assert validate_ollama_host("https://gpu.example.com", allow_remote=True) == "https://gpu.example.com"


def test_settings_validation(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("TOP_K", "500")
    with pytest.raises(ConfigError, match="TOP_K"):
        get_settings()
    monkeypatch.delenv("TOP_K")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.chat_model == "qwen3:4b" and settings.num_ctx == 4096 and settings.embed_on_cpu
    get_settings.cache_clear()


# ---- security --------------------------------------------------------------------------
def test_sanitize_user_message():
    assert sanitize_user_message("  नमस्ते​ ‮world ", 100) == "नमस्ते world"
    for bad in [None, "   ", "x" * 101]:
        with pytest.raises(InputError):
            sanitize_user_message(bad, 100)


def test_safe_markdown_neutralises_links_and_html():
    out = safe_markdown("Apply [here](http://evil.example) ![x](http://t.example/p.png) <script>alert(1)</script> javascript:alert(1)")
    assert "](" not in out and "<script>" not in out and "javascript:" not in out
    assert "**bold**" in safe_markdown("**bold**")


# ---- Ollama chat wrapper -------------------------------------------------------------------
class _Client:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.kwargs = resp, exc, None

    def chat(self, **kwargs):
        self.kwargs = kwargs
        if self.exc:
            raise self.exc
        return self.resp


def _ok_client(content="ok"):
    return _Client(SimpleNamespace(message=SimpleNamespace(content=content)))


def test_extract_uses_structured_output_and_no_think():
    client = _ok_client('{"household": {"state": "Tamil Nadu"}, "members": []}')
    schema = {"type": "object"}
    data = OllamaLLM(client, "qwen3:4b", num_ctx=4096).extract("rules", "We live in Chennai", schema)
    assert data == {"household": {"state": "Tamil Nadu"}, "members": []}
    kw = client.kwargs
    assert kw["format"] is schema and kw["think"] is False and kw["stream"] is False and kw["keep_alive"] == "30m"
    assert kw["options"]["temperature"] == 0 and kw["options"]["num_ctx"] == 4096
    assert kw["messages"][0]["content"].endswith("/no_think") and kw["messages"][1]["content"] == "We live in Chennai"


@pytest.mark.parametrize("content", ['{"household": {"state": "Tam', "not json", "[1, 2]", "<think>x</think>"])
def test_extract_returns_empty_form_on_bad_output(content):
    assert OllamaLLM(_ok_client(content), "qwen3:4b").extract("s", "u", {}) == {}


def test_no_think_only_for_qwen3():
    client = _ok_client("{}")
    OllamaLLM(client, "llama3.2:3b").extract("rules", "u", {})
    assert client.kwargs["messages"][0]["content"] == "rules"


class _StreamClient:
    def __init__(self, pieces):
        self.pieces, self.kwargs = pieces, None

    def chat(self, **kwargs):
        self.kwargs = kwargs
        return iter(SimpleNamespace(message=SimpleNamespace(content=p)) for p in self.pieces)


def test_stream_yields_text_without_reasoning():
    client = _StreamClient(["<thi", "nk>let me", " think</th", "ink>", "Vanakkam", "! Hi"])
    out = "".join(OllamaLLM(client, "qwen3:4b").stream("rules", "hi"))
    assert out == "Vanakkam! Hi" and client.kwargs["stream"] is True and client.kwargs["think"] is False


@pytest.mark.parametrize("pieces,expected", [
    (["a<b", " c"], "a<b c"),  # a lone "<" is kept
    (["x <think>", "y</think> z"], "x  z"),
    (["<think>never closed"], ""),
])
def test_think_filter(pieces, expected):
    f = ThinkFilter()
    assert "".join(f.feed(p) for p in pieces) + f.flush() == expected


@pytest.mark.parametrize("raw,clean", [
    ("<think>plan</think>Answer", "Answer"),
    ("<THINK>a\nb</THINK>\n Answer ", "Answer"),
    ("stray reasoning</think>Answer", "Answer"),
    ("No reasoning here", "No reasoning here"),
])
def test_strip_reasoning(raw, clean):
    assert strip_reasoning(raw) == clean


@pytest.mark.parametrize(
    "exc,msg",
    [
        (type("E", (Exception,), {"status_code": 404})("model not found"), "ollama pull qwen3:4b"),
        (ConnectionError("Connection refused"), "ollama serve"),
        (type("ReadTimeout", (Exception,), {})("timed out"), "took too long"),
        (TimeoutError("timed out"), "took too long"),
        (RuntimeError("weird"), "failed"),
    ],
)
def test_ollama_error_hints(exc, msg):
    with pytest.raises(LLMError, match=msg):
        OllamaLLM(_Client(exc=exc), "qwen3:4b").extract("s", "u", {})
    with pytest.raises(LLMError, match=msg):
        list(OllamaLLM(_Client(exc=exc), "qwen3:4b").stream("s", "u"))


# ---- CLI ---------------------------------------------------------------------------------
def test_cli_eval_rule_engine_and_planner(capsys):
    assert main(["eval", "--skip-retrieval"]) == 0
    out = capsys.readouterr().out
    assert "Eligibility engine" in out and "Household planner" in out and "FAIL" not in out


def test_cli_plan_from_json(tmp_path, capsys):
    import json

    f = tmp_path / "family.json"
    f.write_text(json.dumps({"household": {"state": "Tamil Nadu", "annual_family_income": 90000},
                             "members": [{"name": "Paati", "age": 81, "gender": "female"}]}))
    out_md = tmp_path / "plan.md"
    assert main(["plan", str(f), "--out", str(out_md)]) == 0
    md = out_md.read_text()
    assert "Chief Minister's Elderly Health Insurance Scheme" in md and "Step 1." in md


def test_cli_plan_rejects_bad_data(tmp_path, capsys):
    f = tmp_path / "bad.json"
    f.write_text('{"household": {"state": "Atlantis"}, "members": []}')
    assert main(["plan", str(f)]) == 2
    assert "invalid household" in capsys.readouterr().err


def test_cli_ingest_uses_store(monkeypatch, tmp_path, capsys):
    from yojana_mitra import factory
    from yojana_mitra.embeddings import HashingEmbedder
    from yojana_mitra.store import SchemeStore, persistent_client

    monkeypatch.setattr(factory, "build_store", lambda *a, **k: SchemeStore(persistent_client(tmp_path), HashingEmbedder()))
    assert main(["ingest"]) == 0
    assert "Indexed 23 schemes" in capsys.readouterr().out


def test_cli_reports_errors_without_traceback(monkeypatch, capsys):
    from yojana_mitra import factory

    def boom(*a, **k):
        raise RuntimeError("Cannot reach Ollama")

    monkeypatch.setattr(factory, "build_store", boom)
    assert main(["ingest"]) == 2
    err = capsys.readouterr().err
    assert "Cannot reach Ollama" in err and "Traceback" not in err


def test_embedder_can_be_pinned_to_cpu():
    from yojana_mitra.embeddings import OllamaEmbedder

    class Client:
        def __init__(self):
            self.calls = []

        def embed(self, **kw):
            self.calls.append(kw)
            return {"embeddings": [[0.1, 0.2]] * len(kw["input"])}

    c = Client()
    OllamaEmbedder(c, "bge-m3", on_cpu=True).embed_query("hello")
    assert c.calls[-1]["options"] == {"num_gpu": 0}
    OllamaEmbedder(c, "bge-m3").embed_query("hello")
    assert "options" not in c.calls[-1]


# ---------------------------------------------------------------- cloud mode (Ollama Cloud + Streamlit Cloud)
def test_extract_without_schema_mode_parses_wrapped_json():
    reply = 'Here you go:\n```json\n{"household": {"state": "Tamil Nadu"}, "members": []}\n```'
    client = _ok_client(reply)
    data = OllamaLLM(client, "gemma4:31b", structured=False).extract("rules", "We live in Chennai", {"type": "object"})
    assert data == {"household": {"state": "Tamil Nadu"}, "members": []}
    kw = client.kwargs
    assert "format" not in kw and "think" not in kw  # gemma has no thinking switch; cloud has no schema mode
    assert "ONE JSON object" in kw["messages"][0]["content"] and "/no_think" not in kw["messages"][0]["content"]


def test_stream_omits_think_for_models_without_it():
    client = _StreamClient(["Hi"])
    assert "".join(OllamaLLM(client, "gemma4:31b").stream("s", "u")) == "Hi" and "think" not in client.kwargs


@pytest.mark.parametrize("exc,msg", [
    (type("E", (Exception,), {"status_code": 401})("unauthorized"), "API key"),
    (type("E", (Exception,), {"status_code": 429})("too many requests"), "usage limit"),
])
def test_cloud_error_hints(exc, msg):
    with pytest.raises(LLMError, match=msg):
        OllamaLLM(_Client(exc=exc), "gemma4:31b").extract("s", "u", {})


def test_cloud_settings_and_client(monkeypatch, tmp_path):
    from yojana_mitra.config import get_settings
    from yojana_mitra.factory import build_store, ollama_client

    for k, v in {"OLLAMA_HOST": "https://ollama.com", "ALLOW_REMOTE_OLLAMA": "1", "OLLAMA_API_KEY": "secret-key",
                 "EMBED_BACKEND": "hashing", "STRUCTURED_OUTPUT": "0", "AUTO_INGEST": "1",
                 "CHROMA_DIR": str(tmp_path / "db")}.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    try:
        s = get_settings()
        assert s.embed_backend == "hashing" and not s.structured_output and s.auto_ingest
        assert "secret-key" not in repr(s)  # the key never shows up in logs or error pages
        client = ollama_client(s)
        assert client._client.headers["authorization"] == "Bearer secret-key"
        assert type(build_store(s, client).embedder).__name__ == "HashingEmbedder"
    finally:
        get_settings.cache_clear()


def test_bad_embed_backend_is_rejected(monkeypatch):
    from yojana_mitra.config import ConfigError, get_settings

    monkeypatch.setenv("EMBED_BACKEND", "openai")
    get_settings.cache_clear()
    try:
        with pytest.raises(ConfigError, match="EMBED_BACKEND"):
            get_settings()
    finally:
        get_settings.cache_clear()


def test_auto_ingest_builds_the_index(monkeypatch, tmp_path):
    from yojana_mitra.config import get_settings
    from yojana_mitra.factory import build_agent

    monkeypatch.setenv("EMBED_BACKEND", "hashing")
    monkeypatch.setenv("AUTO_INGEST", "1")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "db"))
    get_settings.cache_clear()
    try:
        agent = build_agent()
        assert agent.services.store.count() > 100
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------- Gemini (hosted demo)
class _GeminiModels:
    def __init__(self, replies=(), stream=(), fail=None):
        self.replies, self.stream_pieces, self.fail, self.calls = list(replies), list(stream), fail, []

    def generate_content(self, *, model, contents, config):
        self.calls.append(config)
        if self.fail:
            exc, self.fail = self.fail, None
            raise exc
        return SimpleNamespace(text=self.replies.pop(0))

    def generate_content_stream(self, *, model, contents, config):
        self.calls.append(config)
        return iter(SimpleNamespace(text=p) for p in self.stream_pieces)


def _gemini(models):
    from yojana_mitra.llm import GeminiLLM

    return GeminiLLM(SimpleNamespace(models=models), "gemini-3.5-flash-lite")


def test_gemini_extract_uses_json_schema():
    models = _GeminiModels(['{"household": {"state": "Tamil Nadu"}, "members": []}'])
    schema = {"type": "object", "properties": {"household": {"type": "object"}}}
    assert _gemini(models).extract("rules", "We live in Chennai", schema) == {"household": {"state": "Tamil Nadu"}, "members": []}
    cfg = models.calls[0]
    assert cfg.response_json_schema == schema and cfg.response_mime_type == "application/json"
    assert cfg.temperature == 0 and cfg.system_instruction == "rules"


def test_gemini_falls_back_when_the_schema_is_rejected():
    bad = type("APIError", (Exception,), {"code": 400})("schema not supported")
    models = _GeminiModels(['```json\n{"household": {}, "members": []}\n```'], fail=bad)
    llm = _gemini(models)
    assert llm.extract("rules", "hi", {"type": "object"}) == {"household": {}, "members": []}
    assert models.calls[-1].response_json_schema is None and not llm._schema_ok


def test_gemini_stream():
    models = _GeminiModels(stream=["Vanakkam", "! Kamala", " gets ₹6,000."])
    assert "".join(_gemini(models).stream("rules", "hi")) == "Vanakkam! Kamala gets ₹6,000."


@pytest.mark.parametrize("code,msg", [(403, "API key"), (429, "free Gemini limit"), (404, "isn't available"),
                                      (500, r"error 500")])
def test_gemini_error_hints(code, msg):
    exc = type("APIError", (Exception,), {"code": code})("boom")
    with pytest.raises(LLMError, match=msg):
        _gemini(_GeminiModels(fail=exc)).extract("s", "u", {})


def test_gemini_needs_a_key(monkeypatch, tmp_path):
    from yojana_mitra.agent import AgentError
    from yojana_mitra.config import get_settings
    from yojana_mitra.factory import build_agent

    for k, v in {"LLM_PROVIDER": "gemini", "EMBED_BACKEND": "hashing", "AUTO_INGEST": "1",
                 "CHROMA_DIR": str(tmp_path / "db"), "GEMINI_API_KEY": ""}.items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    try:
        with pytest.raises(AgentError, match="GEMINI_API_KEY"):
            build_agent()
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setenv("CHAT_MODEL", "gemini-3.5-flash-lite")
        get_settings.cache_clear()
        agent = build_agent()
        assert type(agent.llm).__name__ == "GeminiLLM" and "test-key" not in repr(get_settings())
    finally:
        get_settings.cache_clear()
