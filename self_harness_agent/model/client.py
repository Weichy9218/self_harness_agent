"""Model client: a thin OpenAI-compatible chat client for the local vLLM endpoint.

Configuration from explicit args or env vars:
    SHA_MODEL_NAME      served model name (e.g. "qwen36-35b-a3b")
    SHA_MODEL_BASE_URL  OpenAI-compatible base url INCLUDING /v1
    SHA_MODEL_API_KEY   api key (any non-empty string for a keyless vLLM server)

Deterministic sampling (measurement fix, iter9). With temperature>0 and no seed, two
identical-config runs disagree on ~30% of episodes (h1 flipped 18/60 outcomes run-to-run),
so run-to-run sampling noise dwarfs any harness effect (~5/60) — the h1/h3/h3r/h2 comparison
is then uninterpretable at n=10/level. Passing a per-call `seed` to vLLM makes each request
reproducible: give every arm the SAME base seed for a given episode and, until a harness
intervention changes the prompt, h1 and h3 produce the IDENTICAL trajectory — so a difference
between arms is the harness, not the sampler. `seed` is derived as base + a monotonic call
index so successive calls within an episode still differ.

stdlib-only (urllib) so importing never needs a third-party HTTP dep.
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
        seed: int | None = None,
    ) -> None:
        self.model = model or os.environ.get("SHA_MODEL_NAME", "")
        self.base_url = (base_url or os.environ.get("SHA_MODEL_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("SHA_MODEL_API_KEY", "EMPTY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        # Base sampling seed for this episode (None = nondeterministic). Each generate() call
        # uses seed + _call_index so calls within an episode differ but are reproducible.
        self.seed = seed
        self._call_index = 0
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
        if self.seed is not None:
            payload["seed"] = self.seed + self._call_index
            self._call_index += 1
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
