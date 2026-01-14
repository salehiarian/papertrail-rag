from __future__ import annotations

import builtins

import pytest

from lit_assistant.llm import OpenAIResponsesClient, OllamaClient, create_llm_client, LLMConfig, ENV_OPENAI_API_KEY


def test_llm_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv(ENV_OPENAI_API_KEY, raising=False)
    monkeypatch.delenv("AI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenAIResponsesClient()


def test_llm_missing_openai_package_raises(monkeypatch):
    # provide a fake API key but ensure import fails
    monkeypatch.setenv(ENV_OPENAI_API_KEY, "fake-key")

    # Make the import fail even if `openai` happens to be installed.
    orig_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "openai" or name.startswith("openai."):
            raise ImportError("blocked by test")
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(RuntimeError):
        OpenAIResponsesClient()


def test_ollama_client_generate(monkeypatch):
    import io

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_urlopen(req, timeout=None):
        body = b'{"response":"hello from ollama","done":true}'
        return _FakeResp(body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = OllamaClient(model="llama3.2", host="http://localhost:11434")
    out = client.generate("hi", system="be brief")
    assert "hello from ollama" in out


def test_create_llm_client_ollama(monkeypatch):
    class _FakeOllama:
        def generate(self, prompt: str, *, system=None):
            return "ok"

    monkeypatch.setattr("lit_assistant.llm.OllamaClient", lambda **_kw: _FakeOllama())
    cfg = LLMConfig()
    llm = create_llm_client(cfg, backend="ollama")
    assert llm.generate("x") == "ok"
