from __future__ import annotations

import os
import json
import urllib.request
import urllib.error
import socket
from dataclasses import dataclass
from typing import Optional

from .config import (
    ENV_OPENAI_API_KEY,
    ENV_AI_API_KEY,
    ENV_LLM_BACKEND,
    ENV_OLLAMA_HOST,
    ENV_OLLAMA_MODEL,
    ENV_OLLAMA_TIMEOUT_S,
    DEFAULT_LLM_BACKEND,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    DEFAULT_OPENAI_TIMEOUT_S,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_TIMEOUT_S,
)

@dataclass
class LLMConfig:
    model: str = DEFAULT_OPENAI_MODEL
    temperature: float = DEFAULT_LLM_TEMPERATURE
    max_output_tokens: int = DEFAULT_LLM_MAX_OUTPUT_TOKENS
    timeout_s: float = DEFAULT_OPENAI_TIMEOUT_S

class LLMClient:
    """Small interface your app depends on."""
    def generate(self, prompt: str, *, system: Optional[str] = None) -> str:
        raise NotImplementedError

class OpenAIResponsesClient(LLMClient):
    """OpenAI API client using the Responses API."""
    def __init__(self, cfg: Optional[LLMConfig] = None, api_key: Optional[str] = None) -> None:
        self.cfg = cfg or LLMConfig()
        key = api_key or os.getenv(ENV_OPENAI_API_KEY) or os.getenv(ENV_AI_API_KEY)
        if not key:
            raise RuntimeError(
                f"Missing {ENV_OPENAI_API_KEY} env var.\n"
                f"Fix (zsh): export {ENV_OPENAI_API_KEY}='YOUR_KEY'\n"
                f"Verify: python -c \"import os; print(bool(os.getenv('{ENV_OPENAI_API_KEY}')))\""
            )
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:  # pragma: no cover - helpful runtime error
            raise RuntimeError("Missing openai package. Install with `pip install openai` to use the LLM client.") from e

        self.client = OpenAI(api_key=key, timeout=self.cfg.timeout_s)

    def generate(self, prompt: str, *, system: Optional[str] = None) -> str:
        resp = self.client.responses.create(
            model=self.cfg.model,
            instructions=system or "",
            input=prompt,
            temperature=self.cfg.temperature,
            max_output_tokens=self.cfg.max_output_tokens,
        )
        return resp.output_text or ""


class OllamaClient(LLMClient):
    """Local LLM client via Ollama.

    Uses Ollama's /api/generate endpoint with stream disabled.
    """

    def __init__(
        self,
        *,
        model: str,
        host: str = DEFAULT_OLLAMA_HOST,
        temperature: float = 0.2,
        max_output_tokens: int = 600,
        timeout_s: float = DEFAULT_OLLAMA_TIMEOUT_S,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout_s = timeout_s

    def generate(self, prompt: str, *, system: Optional[str] = None) -> str:
        url = f"{self.host}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": int(self.max_output_tokens),
            },
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8")
        except (TimeoutError, socket.timeout) as e:
            raise RuntimeError(
                "Ollama request timed out. Local models can take longer on first run.\n"
                "Fix options:\n"
                "- Increase timeout: set LIT_OLLAMA_TIMEOUT_S=300 (or pass --llm-timeout 300)\n"
                "- Ensure Ollama is running: ollama serve\n"
                f"Host: {self.host}"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                "Failed to reach Ollama. Is it running?\n"
                "Fix: ollama serve\n"
                f"Host: {self.host}\n"
                f"Error: {e}"
            ) from e

        try:
            data = json.loads(body)
        except Exception as e:
            raise RuntimeError(f"Invalid JSON from Ollama: {body[:200]}") from e

        text = data.get("response")
        if not isinstance(text, str):
            raise RuntimeError(f"Unexpected Ollama response shape: {data}")
        return text


def create_llm_client(
    cfg: Optional[LLMConfig] = None,
    *,
    backend: Optional[str] = None,
    api_key: Optional[str] = None,
) -> LLMClient:
    """Create an LLM client.

    Backends:
    - openai (default): requires OPENAI_API_KEY
    - ollama: uses local Ollama server, no API key required
    """
    cfg = cfg or LLMConfig()
    selected = (backend or os.getenv(ENV_LLM_BACKEND) or DEFAULT_LLM_BACKEND).strip().lower()

    if selected == "ollama":
        host = os.getenv(ENV_OLLAMA_HOST) or DEFAULT_OLLAMA_HOST
        default_model = os.getenv(ENV_OLLAMA_MODEL) or DEFAULT_OLLAMA_MODEL
        model = cfg.model if cfg.model and cfg.model != DEFAULT_OPENAI_MODEL else default_model

        timeout_s = DEFAULT_OLLAMA_TIMEOUT_S
        raw_timeout = os.getenv(ENV_OLLAMA_TIMEOUT_S)
        if raw_timeout:
            try:
                timeout_s = float(raw_timeout)
            except ValueError:
                pass
        return OllamaClient(
            model=model,
            host=host,
            temperature=cfg.temperature,
            max_output_tokens=cfg.max_output_tokens,
            timeout_s=timeout_s,
        )

    if selected == "openai":
        return OpenAIResponsesClient(cfg, api_key=api_key)

    raise ValueError(f"Unknown LLM backend: {selected!r} (expected 'openai' or 'ollama')")
