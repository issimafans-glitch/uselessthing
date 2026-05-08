"""Multi-provider LLM client supporting Grok (xAI) and NVIDIA NIM."""

from __future__ import annotations

import json
import logging
from typing import Any, Generator

import requests

logger = logging.getLogger(__name__)


class GrokClient:
    """OpenAI-compatible client for xAI Grok models."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        url = f"{self.base_url}/chat/completions"
        try:
            resp = self._session.post(url, json=payload, timeout=60, stream=stream)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error("Grok API error: %s", exc)
            raise RuntimeError(f"Grok API error: {exc}") from exc

        if stream:
            return self._stream_chunks(resp)
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _stream_chunks(self, resp: requests.Response) -> Generator[str, None, None]:
        for line in resp.iter_lines():
            if not line:
                continue
            text = line.decode("utf-8") if isinstance(line, bytes) else line
            if text.startswith("data: "):
                text = text[6:]
            if text.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(text)
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    yield content
            except (json.JSONDecodeError, KeyError):
                continue

    def ping(self) -> bool:
        """Quick connectivity check."""
        try:
            self.chat([{"role": "user", "content": "hi"}], max_tokens=5)
            return True
        except Exception:
            return False


class NvidiaClient:
    """OpenAI-compatible client for NVIDIA NIM / create.nvidia.com."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        url = f"{self.base_url}/chat/completions"
        try:
            resp = self._session.post(url, json=payload, timeout=120, stream=stream)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error("NVIDIA NIM API error: %s", exc)
            raise RuntimeError(f"NVIDIA NIM error: {exc}") from exc

        if stream:
            return self._stream_chunks(resp)
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _stream_chunks(self, resp: requests.Response) -> Generator[str, None, None]:
        for line in resp.iter_lines():
            if not line:
                continue
            text = line.decode("utf-8") if isinstance(line, bytes) else line
            if text.startswith("data: "):
                text = text[6:]
            if text.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(text)
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    yield content
            except (json.JSONDecodeError, KeyError):
                continue

    def ping(self) -> bool:
        try:
            self.chat([{"role": "user", "content": "hi"}], max_tokens=5)
            return True
        except Exception:
            return False


def build_grok_client() -> GrokClient | None:
    from config.settings import GROK_API_KEY, GROK_BASE_URL, GROK_MODEL, GROK_ENABLED
    if not GROK_ENABLED:
        return None
    return GrokClient(api_key=GROK_API_KEY, base_url=GROK_BASE_URL, model=GROK_MODEL)


def build_nvidia_client() -> NvidiaClient | None:
    from config.settings import NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL, NVIDIA_ENABLED
    if not NVIDIA_ENABLED:
        return None
    return NvidiaClient(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL, model=NVIDIA_MODEL)


class OllamaClient:
    """Client for local Ollama inference (OpenAI-compatible /api/chat endpoint)."""

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": {"temperature": temperature, "num_predict": max_tokens},
            "stream": stream,
        }
        url = f"{self.base_url}/api/chat"
        try:
            resp = self._session.post(url, json=payload, timeout=120, stream=stream)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.error("Ollama error: %s", exc)
            raise RuntimeError(f"Ollama error: {exc}") from exc

        if stream:
            return self._stream_chunks(resp)
        data = resp.json()
        return data.get("message", {}).get("content", "")

    def _stream_chunks(self, resp: requests.Response) -> Generator[str, None, None]:
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line)
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
                if chunk.get("done"):
                    break
            except (json.JSONDecodeError, KeyError):
                continue

    def ping(self) -> bool:
        try:
            self.chat([{"role": "user", "content": "hi"}], max_tokens=5)
            return True
        except Exception:
            return False


def build_ollama_client() -> OllamaClient | None:
    from config.settings import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_ENABLED
    if not OLLAMA_ENABLED:
        return None
    return OllamaClient(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL)
