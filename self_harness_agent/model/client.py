"""Model client: a thin OpenAI-compatible chat client.

Targets the local Qwen3.5-9B vLLM endpoint (OpenAI-compatible, e.g.
`http://localhost:18887/v1`) or any compatible gateway (`apihy`, OpenRouter, ...).
Configuration comes from explicit args or these env vars:

    SHA_MODEL_NAME      served model name (e.g. "tb2-qwen35-9b-lora-sft" or a base id)
    SHA_MODEL_BASE_URL  OpenAI-compatible base url INCLUDING /v1
    SHA_MODEL_API_KEY   api key (use any non-empty string for a keyless vLLM server)

Implemented with the stdlib (urllib) so importing this module never requires a
third-party HTTP dependency.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class ModelClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        timeout: float = 120.0,
        retries: int = 3,
    ) -> None:
        self.model = model or os.environ.get("SHA_MODEL_NAME", "")
        self.base_url = (base_url or os.environ.get("SHA_MODEL_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("SHA_MODEL_API_KEY", "EMPTY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        if not self.model or not self.base_url:
            raise ValueError(
                "ModelClient needs model and base_url (set SHA_MODEL_NAME / "
                "SHA_MODEL_BASE_URL or pass them explicitly)."
            )

    def describe(self) -> str:
        return self.model

    def generate(self, messages: list[dict], **overrides) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": overrides.get("temperature", self.temperature),
            "max_tokens": overrides.get("max_tokens", self.max_tokens),
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        last_err = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"] or ""
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"model request failed after {self.retries} retries: {last_err}")
