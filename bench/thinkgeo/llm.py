"""Chat client for a local language model, for the ThinkGeo harness.

Any OpenAI-compatible endpoint on this machine or the local network: ollama
(default, http://localhost:11434/v1) or llama.cpp's llama-server. Nothing
leaves the local network. Vision models get images through the same API
(base64 data URLs).

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path

import httpx

DEFAULT_URL = os.environ.get("THINKGEO_LLM_URL", "http://localhost:11434/v1")


class LLM:
    """One model behind an OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(self, model: str, url: str = DEFAULT_URL, timeout: float = 600, max_tokens: int = 1024):
        self.model, self.url, self.max_tokens = model, url.rstrip("/"), max_tokens
        self.client = httpx.Client(timeout=timeout)
        self.calls, self.seconds = 0, 0.0

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None, json_mode: bool = False) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        t0 = time.monotonic()
        # A dropped link (tunnel, server restart) is waited out for about 10
        # minutes, then raised: the run stops and resumes later, rather than
        # recording the outage as model errors.
        for attempt in range(20):
            try:
                r = self.client.post(f"{self.url}/chat/completions", json=body)
                r.raise_for_status()
                break
            except httpx.TransportError:
                if attempt == 19:
                    raise
                time.sleep(30)
        self.calls += 1
        self.seconds += time.monotonic() - t0
        return r.json()["choices"][0]["message"].get("content") or ""

    def ask_images(self, text: str, images: list[Path], max_tokens: int = 300) -> str:
        """One question about one or more images (vision models only)."""
        parts: list[dict] = [{"type": "text", "text": text}]
        for p in images:
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(p.read_bytes()).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        return self.chat([{"role": "user", "content": parts}], max_tokens=max_tokens)
